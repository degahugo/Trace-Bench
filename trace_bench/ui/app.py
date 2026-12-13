from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple
import inspect
import json
import os
import subprocess
import sys
import shlex
import math

from trace_bench.llm import DEFAULT_OPENROUTER_MODEL
from trace_bench.config import RunConfig, load_config, default_timeout, parse_config_text
from trace_bench.artifacts import reject_inline_credentials
from trace_bench.matrix import expand_matrix
from trace_bench.results import LEADERBOARD_COLUMNS, RESULT_COLUMNS
from trace_bench.runner import BenchRunner
from trace_bench.ui.discovery import (
    discover_runs,
    filter_results_rows,
    load_job_details,
    load_run_summary,
    run_choices,
)

if TYPE_CHECKING:
    from trace_bench.student_lab import StudentLab


# ---------------------------------------------------------------------------
# Extension point: extra top-level tabs
# ---------------------------------------------------------------------------
#
# Third-party code (a course notebook, a human-in-the-loop optimiser, a
# project-specific dashboard) can add its own tab next to "Launch Run",
# "Browse Runs" and "Job Inspector" without patching this file:
#
#     from trace_bench.ui import register_ui_tab, launch_ui
#
#     @register_ui_tab("Optimise my agent")
#     def build(gr, ctx):            # ctx.runs_dir, ctx.tasks_root
#         gr.Markdown("...")
#
#     launch_ui("runs")
#
# Packages can also expose builders through the ``trace_bench.ui_tabs``
# entry-point group (``name = "pkg.module:build_fn"``). A builder that raises
# is isolated: its tab shows the error and the rest of the UI still loads.

TabBuilder = Callable[..., Any]


@dataclass(frozen=True)
class UIContext:
    """Read-only context handed to extra-tab builders."""

    runs_dir: str
    tasks_root: str


_EXTRA_TABS: "OrderedDict[str, TabBuilder]" = OrderedDict()
UI_TABS_ENTRY_POINT_GROUP = "trace_bench.ui_tabs"


def register_ui_tab(title: str, builder: Optional[TabBuilder] = None):
    """Register an extra top-level tab; usable directly or as a decorator.

    Registering the same title twice replaces the previous builder, so a
    notebook cell can be re-run safely.
    """
    if not isinstance(title, str) or not title.strip():
        raise ValueError("register_ui_tab: title must be a non-empty string")

    def _register(fn: TabBuilder) -> TabBuilder:
        if not callable(fn):
            raise TypeError("register_ui_tab: builder must be callable")
        _EXTRA_TABS[title] = fn
        return fn

    if builder is None:
        return _register
    return _register(builder)


def unregister_ui_tab(title: str) -> bool:
    """Remove a registered tab. Returns True if it existed."""
    return _EXTRA_TABS.pop(title, None) is not None


def registered_ui_tabs() -> List[Tuple[str, TabBuilder]]:
    """Return registered tabs in registration order (entry points excluded)."""
    return list(_EXTRA_TABS.items())


def _entry_point_tabs() -> List[Tuple[str, TabBuilder]]:
    try:
        from importlib.metadata import entry_points
    except Exception:  # pragma: no cover - python < 3.8
        return []
    try:
        eps = entry_points()
        group = eps.select(group=UI_TABS_ENTRY_POINT_GROUP) if hasattr(eps, "select") else eps.get(UI_TABS_ENTRY_POINT_GROUP, [])
    except Exception:
        return []
    out: List[Tuple[str, TabBuilder]] = []
    for ep in group:
        try:
            out.append((ep.name, ep.load()))
        except Exception as exc:  # keep the UI alive, show the error in the tab
            def _broken(gr, ctx, _exc=exc, _name=ep.name):
                raise RuntimeError(f"entry point {_name!r} failed to load: {_exc}")
            out.append((ep.name, _broken))
    return out


def _call_tab_builder(builder: TabBuilder, gr: Any, ctx: UIContext) -> None:
    """Call ``builder(gr, ctx)``; one-argument builders get ``builder(gr)``."""
    try:
        params = [
            p for p in inspect.signature(builder).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
        ]
        wants_ctx = len(params) >= 2 or any(p.kind == p.VAR_POSITIONAL for p in params)
    except (TypeError, ValueError):
        wants_ctx = True
    if wants_ctx:
        builder(gr, ctx)
    else:
        builder(gr)


def _resolve_extra_tabs(
    extra_tabs: Optional[Sequence[Tuple[str, TabBuilder]]],
    include_registered: bool = True,
) -> List[Tuple[str, TabBuilder]]:
    merged: "OrderedDict[str, TabBuilder]" = OrderedDict()
    if include_registered:
        for title, fn in _entry_point_tabs():
            merged[title] = fn
        for title, fn in _EXTRA_TABS.items():
            merged[title] = fn
    for title, fn in extra_tabs or []:
        merged[title] = fn
    return list(merged.items())


def _build_extra_tabs(gr: Any, tabs: List[Tuple[str, TabBuilder]], ctx: UIContext) -> List[str]:
    """Build each extra tab in isolation. Returns the titles that failed."""
    failed: List[str] = []
    for title, builder in tabs:
        with gr.Tab(title):
            try:
                _call_tab_builder(builder, gr, ctx)
            except Exception as exc:
                failed.append(title)
                gr.Markdown(
                    f"**This tab failed to build.** `{type(exc).__name__}: {exc}`\n\n"
                    "The other tabs are unaffected."
                )
    return failed


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _import_gradio():
    try:
        import gradio as gr  # type: ignore
        return gr
    except Exception:
        return None


def _list_configs(configs_dir: str) -> List[str]:
    """List YAML/JSON configs in *configs_dir*."""
    root = Path(configs_dir)
    if not root.exists():
        return []
    out: List[str] = []
    for pat in ("*.yaml", "*.yml", "*.json"):
        out.extend([str(p) for p in sorted(root.glob(pat))])
    return out


def _default_configs_dir() -> str:
    """Best-effort default: repo configs/ directory."""
    from trace_bench._paths import REPO_ROOT
    repo_configs = REPO_ROOT / "configs"
    return str(repo_configs) if repo_configs.exists() else "configs"


def _default_tasks_root() -> str:
    """Best-effort default: LLM4AD/benchmark_tasks if it exists, else '.'."""
    from trace_bench._paths import REPO_ROOT
    candidates = [
        REPO_ROOT / "benchmarks" / "LLM4AD" / "benchmark_tasks",
        Path("benchmarks/LLM4AD/benchmark_tasks"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return "benchmarks/LLM4AD/benchmark_tasks"


def _colab_secret(name: str) -> str:
    if "google.colab" not in sys.modules:
        return ""
    try:
        from google.colab import userdata  # type: ignore
        value = userdata.get(name)
        return value or ""
    except Exception:
        return ""


def _provider_defaults(provider: str, current_base: str = "", current_model: str = "") -> Tuple[str, str, str]:
    provider = (provider or "custom").lower()
    model = os.environ.get("TRACE_LITELLM_MODEL", "")
    route, _, _ = model.partition("/")
    if route == "ollama_chat":
        route = "ollama"
    if provider != "custom" and route in {"openai", "openrouter", "ollama"} and route != provider:
        model = ""
    if provider == "ollama":
        return "http://127.0.0.1:11434", "", model if model.startswith(("ollama/", "ollama_chat/")) else ""
    if provider == "openai":
        base = "https://api.openai.com/v1"
        key = os.environ.get("OPENAI_API_KEY", "") or _colab_secret("OPENAI_API_KEY")
        return base, key, model or "gpt-4o-mini"
    if provider == "openrouter":
        base = "https://openrouter.ai/api/v1"
        key = os.environ.get("OPENROUTER_API_KEY", "") or _colab_secret("OPENROUTER_API_KEY")
        return base, key, model or DEFAULT_OPENROUTER_MODEL
    return (
        current_base or os.environ.get("OPENAI_BASE_URL", ""),
        "",
        current_model or model,
    )


def _provider_model_hint(provider: str) -> Tuple[str, str]:
    provider = (provider or "custom").lower()
    if provider == "ollama":
        return "ollama_chat/model:tag", "Use an installed model with the `ollama_chat/` prefix. No key required."
    if provider == "openai":
        return "gpt-4o-mini", "Examples: `gpt-4o-mini`, `gpt-4.1`"
    if provider == "openrouter":
        return DEFAULT_OPENROUTER_MODEL, f"Examples: `{DEFAULT_OPENROUTER_MODEL}`, `openrouter/x-ai/grok-4`"
    return "provider/model-name", "Custom provider: enter your model id (example: `my-provider/my-model`)."


def _provider_ui_state(provider: str, current_base: str, current_model: str):
    gr = _import_gradio()
    # Password textboxes still send their values to the browser. Only accept
    # explicit overrides here and resolve environment/Colab keys server-side.
    base, _, model = _provider_defaults(provider, current_base, current_model)
    placeholder, hint = _provider_model_hint(provider)
    if gr is None:
        return base, "", model, hint
    return (
        base,
        "",
        gr.Textbox(value=model, placeholder=placeholder),
        hint,
    )


def _logger_choices() -> List[str]:
    base = ["default", "none"]
    try:
        import importlib

        mod = importlib.import_module("opto.trainer.loggers")
        base_cls = getattr(mod, "BaseLogger", None)
        if base_cls is None:
            return base + ["ConsoleLogger"]
        names: List[str] = []
        for key, value in vars(mod).items():
            if isinstance(value, type) and issubclass(value, base_cls) and value is not base_cls:
                if key == "NullLogger":
                    continue
                names.append(key)
        return base + sorted(set(names))
    except Exception:
        return base + ["ConsoleLogger", "TensorboardLogger", "WandbLogger"]


def _normalize_logger_override(raw: str | None) -> Optional[str]:
    if raw is None:
        return None
    name = str(raw).strip()
    if not name or name.lower() in {"default", "config"}:
        return None
    if name.lower() in {"none", "null", "off", "disable", "disabled"}:
        return "none"
    try:
        import importlib

        mod = importlib.import_module("opto.trainer.loggers")
        if hasattr(mod, name):
            return name
    except Exception:
        pass
    print(f"[WARN] Unknown logger override '{name}'. Keeping config/default logger.")
    return None


def _config_file_text(file: Any) -> str:
    """Read either a picker path or a Gradio file object."""
    return Path(file if isinstance(file, (str, Path)) else file.name).read_text(encoding="utf-8")


def _load_uploaded_config_to_editor(uploaded: Any) -> str:
    """Check configuration files before returning their contents to a browser."""
    if uploaded is None:
        return ""
    try:
        text = _config_file_text(uploaded)
        reject_inline_credentials(parse_config_text(text))
        return text
    except (ValueError, OSError, TypeError):
        return "# Check file access and YAML syntax. Use environment references for credentials."


def _apply_overrides(
    cfg: RunConfig,
    mode: str,
    max_workers: int,
    resume: str,
    job_timeout: Optional[float | str],
    force: bool,
    logger_override: str | None = None,
) -> Tuple[RunConfig, bool]:
    rerun_all = bool(force)
    validated_workers = _validate_non_negative("max_workers", max_workers)
    if validated_workers is not None and not float(validated_workers).is_integer():
        raise ValueError("max_workers must be an integer >= 0")
    validated_timeout = _validate_non_negative("job_timeout", job_timeout)
    if mode:
        cfg.mode = mode
    if validated_workers and int(validated_workers) > 0:
        cfg.max_workers = int(validated_workers)
    if resume:
        cfg.resume = resume
    if validated_timeout is not None:
        cfg.job_timeout = float(validated_timeout)
    elif cfg.job_timeout is None:
        cfg.job_timeout = default_timeout(cfg.mode)
    override = _normalize_logger_override(logger_override)
    if override is not None:
        for trainer in cfg.trainers:
            trainer.logger = override
    return cfg, rerun_all


def _tb_args(run_dir: str) -> List[str]:
    """Bind the local viewer to loopback and preserve spaces in paths."""
    return ["tensorboard", "--logdir", str(Path(run_dir) / "jobs"), "--host", "127.0.0.1"]


def _tb_command(run_dir: str) -> str:
    return shlex.join(_tb_args(run_dir))


def _try_launch_tensorboard(run_dir: str) -> str:
    try:
        subprocess.Popen(_tb_args(run_dir))
        return "TensorBoard started. Open http://localhost:6006"
    except OSError:
        return f"TensorBoard could not start. Try {_tb_command(run_dir)}"


def _save_config(editor_text: str, save_path: str) -> str:
    """Create a new YAML or JSON file inside the local configuration directory."""
    if not editor_text.strip() or not save_path.strip():
        return "Enter a configuration and file name."
    root = Path(_default_configs_dir()).resolve()
    p = Path(save_path.strip())
    if not p.is_absolute() and p.parent == Path("."):
        p = root / p
    if p.parent.resolve() != root or p.suffix.lower() not in {".yaml", ".yml", ".json"}:
        return "Choose a YAML or JSON file directly in the configs directory."
    try:
        import yaml
        reject_inline_credentials(yaml.safe_load(editor_text))
        root.mkdir(parents=True, exist_ok=True)
        with p.open("x", encoding="utf-8") as dest:
            dest.write(editor_text)
        return f"Saved {p.name}"
    except FileExistsError:
        return "Choose a new file name. This configuration already exists."
    except (OSError, ValueError, yaml.YAMLError):
        return "Could not save. Check the format, permissions and credential references."


def _validate_non_negative(name: str, value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(f"{name} must be >= 0")
    return numeric


def _cell_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except Exception:
        return str(value)


def _rows_to_table(
    rows: List[Dict[str, Any]],
    fallback_headers: Optional[List[str]] = None,
) -> Tuple[List[str], List[List[str]]]:
    headers: List[str] = []
    seen = set()
    for row in rows or []:
        for key in row.keys():
            if key not in seen:
                headers.append(str(key))
                seen.add(key)
    if not headers and fallback_headers:
        headers = [str(h) for h in fallback_headers]
    data: List[List[str]] = []
    for row in rows or []:
        data.append([_cell_to_text(row.get(h, "")) for h in headers])
    return headers, data


def _dropdown_choices(rows: List[Dict[str, Any]], column: str) -> List[str]:
    values = {
        _cell_to_text(r.get(column, "")).strip()
        for r in (rows or [])
        if _cell_to_text(r.get(column, "")).strip()
    }
    return [""] + sorted(values)


def _discover_tasks_safe(tasks_root: str, bench: str) -> str:
    """Discover tasks and return a newline-separated list."""
    try:
        from trace_bench.registry import discover_tasks
        specs = discover_tasks(tasks_root, bench or None)
        return "\n".join(f"{s.id}  ({s.suite})" for s in specs)
    except Exception as exc:
        return f"Error discovering tasks: {exc}"


def _discover_trainers_safe() -> str:
    """Discover trainers and return a newline-separated list."""
    try:
        from trace_bench.registry import discover_trainers
        specs = discover_trainers()
        lines = []
        for s in specs:
            tag = "available" if s.available else "unavailable"
            lines.append(f"{s.id}  ({tag})")
        return "\n".join(lines)
    except Exception as exc:
        return f"Error discovering trainers: {exc}"


def _discover_tasks_for_ui(
    tasks_root: str, bench: str, selected: Optional[List[str]] = None,
) -> Tuple[str, Any]:
    """Filter the catalog without dropping tasks already chosen from other suites."""
    gr = _import_gradio()
    if gr is None:
        return "Gradio unavailable", None
    from trace_bench.registry import discover_tasks

    selected = selected or []
    try:
        ids = [s.id for s in discover_tasks(tasks_root, bench or None)]
        log = f"{len(ids)} tasks in this filter. Prior selections stay available."
    except Exception as exc:
        ids, log = [], f"Task discovery failed ({type(exc).__name__}). Check the task root and dependencies."
    return log, gr.Dropdown(choices=list(dict.fromkeys(selected + ids)), value=selected, multiselect=True)


def _discover_trainers_for_ui(selected: Optional[List[str]] = None) -> Tuple[str, Any]:
    """Offer installed trainers and explain unavailable backends."""
    gr = _import_gradio()
    if gr is None:
        return "Gradio unavailable", None
    try:
        from trace_bench.registry import discover_trainers

        specs = discover_trainers()
        ids = [s.id for s in specs if s.available]
        lines = [f"{s.id}  ({'available' if s.available else 'stub only' if s.stub_only else 'unavailable'})"
                 for s in specs]
        return "\n".join(lines), gr.CheckboxGroup(choices=ids, value=[s for s in selected or [] if s in ids])
    except Exception as exc:
        return f"Trainer discovery failed ({type(exc).__name__})", gr.CheckboxGroup(choices=[], value=[])


def _architecture_names() -> List[str]:
    from trace_bench.architectures import architecture_names

    return architecture_names()


def _architecture_table(
    selected_tasks: List[str], tasks_root: str = "", num_train: str = "", num_validate: str = "", num_test: str = "",
) -> str:
    """Which generic architectures apply to the selected tasks, and why not (trace_bench.architectures)."""
    if not selected_tasks:
        return "Select tasks first."
    import trace_bench.architectures as arch

    root = tasks_root or _default_tasks_root()
    try:
        counts = _sample_counts(selected_tasks, num_train, num_validate, num_test)
    except ValueError as exc:
        return str(exc)
    return arch.applicability_markdown({
        t: arch.task_applicability(t, root, counts if t.startswith(("hf:", "dea:")) else {}) for t in selected_tasks
    })


def _model_options(provider: str, api_base: str, model_name: str) -> Dict[str, str]:
    """Serialize endpoint and model choices without credentials."""
    base, _, default_model = _provider_defaults(provider, api_base, model_name)
    model = (model_name or "").strip() or default_model
    if provider == "ollama" and not model.startswith(("ollama_chat/", "ollama/")):
        raise ValueError("Choose an installed Ollama model with the ollama_chat/ prefix.")
    options = {"provider": provider, "base_url": (api_base or "").strip() or base, "model": model}
    if provider != "ollama":
        options["api_key_env"] = "OPENROUTER_API_KEY" if provider == "openrouter" else "OPENAI_API_KEY"
    return options


def _sample_counts(
    tasks: List[str], num_train: str, num_validate: str, num_test: str,
) -> Dict[str, int]:
    """Blank fields inherit dataset defaults. An explicit test count of zero disables testing."""
    counts = {}
    for key, raw in (("num_train", num_train), ("num_validate", num_validate), ("num_test", num_test)):
        if raw is None or not str(raw).strip():
            continue
        minimum = int(key == "num_train" or (key == "num_validate" and any(t.startswith("dea:") for t in tasks)))
        if not str(raw).strip().isdecimal() or int(raw) < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
        counts[key] = int(raw)
    if counts and not any(t.startswith(("hf:", "dea:")) for t in tasks):
        raise ValueError("Split sizes apply to HF and DEA tasks only.")
    return counts


def _compose_editor_config(
    mode: str, selected_tasks: List[str], selected_trainers: List[str], provider: str, api_base: str,
    model_name: str, verbose: bool, architectures: Optional[List[str]] = None, tasks_root: str = "",
    seeds: str = "123", steps: int = 1, candidates: int = 2, proposals: int = 2,
    batch_size: str = "", num_train: str = "", num_validate: str = "", num_test: str = "",
) -> str:
    """Build a reproducible draft, preserving native task defaults and trainer-specific budgets."""
    from trace_bench.ui.setup_tab import search_parameters

    if not selected_tasks or not selected_trainers:
        raise ValueError("Select at least one task and trainer.")
    settings = {"trainers": selected_trainers, "steps": steps, "candidates": candidates, "proposals": proposals}
    try:
        settings["seeds"] = [int(s) for s in seeds.split(",")]
        if batch_size is not None and str(batch_size).strip():
            settings["batch_size"] = int(str(batch_size))
    except (AttributeError, ValueError) as exc:
        raise ValueError("Enter comma-separated integer seeds and an optional integer batch size.") from exc
    params = search_parameters(settings)
    counts = _sample_counts(selected_tasks, num_train, num_validate, num_test)
    tasks = [{"id": t, **({"eval_kwargs": counts.copy()} if counts and t.startswith(("hf:", "dea:")) else {})}
             for t in selected_tasks]
    header = ""
    if architectures and list(architectures) != ["native"]:
        import trace_bench.architectures as arch

        tasks, skipped = arch.expand_task_entries(tasks, architectures, tasks_root=tasks_root or _default_tasks_root())
        if not tasks:
            raise ValueError("No applicable architecture. Check applicability or add native.")
        header = "".join(f"# not applicable: {t} / {a}: {why.splitlines()[0] if why else 'unknown'}\n"
                         for t, a, why in skipped)
    payload = {
        "mode": mode or "stub",
        "seeds": settings["seeds"],
        "max_workers": 1,
        "resume": "auto",
        "llm": _model_options(provider, api_base, model_name),
        "tags": ["ui-generated"],
        "trainer_kwargs": {"verbose": bool(verbose)},
        "tasks": tasks,
        "trainers": [{"id": tid, "params_variants": [params[tid]]} for tid in selected_trainers],
    }
    expand_matrix(RunConfig.from_dict(payload))
    try:
        import yaml
    except ImportError:
        return header + json.dumps(payload, indent=2)
    return header + yaml.safe_dump(payload, sort_keys=False)


_RUN_LOCK = RLock()


@contextmanager
def _run_environment(cfg: RunConfig, api_key: str = "") -> Iterator[None]:
    """Serialize UI launches and restore exactly the environment entries the runner can change."""
    keys = ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE",
            "TRACE_LITELLM_MODEL", "OLLAMA_API_BASE", "TRACE_BENCH_MODE")
    with _RUN_LOCK:
        previous = {k: os.environ.get(k) for k in keys}
        try:
            provider = cfg.llm.get("provider")
            base = cfg.llm.get("base_url") or cfg.llm.get("api_base")
            if cfg.mode == "real":
                if provider == "ollama" and base:
                    os.environ["OLLAMA_API_BASE"] = base
                if provider in ("openrouter", "openai", "custom"):
                    name = "OPENROUTER_API_KEY" if provider == "openrouter" else "OPENAI_API_KEY"
                    if api_key.strip():
                        os.environ[name] = api_key.strip()
                    elif provider != "custom" and not os.getenv(name) and cfg.llm.get("api_key_env", name) == name:
                        default, key, _ = _provider_defaults(provider)
                        if key and base in (None, default):
                            os.environ[name] = key
            yield
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def _normalize_config_source(raw: str) -> str:
    src = (raw or "").strip().lower()
    if src.startswith("picker"):
        return "picker"
    if src.startswith("upload"):
        return "upload"
    if src.startswith("editor"):
        return "editor"
    if src in {"", "auto"}:
        return ""
    return src


# ---------------------------------------------------------------------------
# Unified run handler
# ---------------------------------------------------------------------------


def _run_config(
    cfg: RunConfig,
    runs_dir_text: str,
    tasks_root: str,
    mode: str,
    max_workers: int,
    resume: str,
    job_timeout: Optional[float],
    force: bool,
    logger_override: str | None = None,
) -> Tuple[str, str]:
    """Run a config and return (log_message, run_id)."""
    if runs_dir_text:
        cfg.runs_dir = runs_dir_text
    cfg, rerun_all = _apply_overrides(cfg, mode, max_workers, resume, job_timeout, force, logger_override)
    runner = BenchRunner(cfg, tasks_root=tasks_root, job_timeout=cfg.job_timeout)
    summary = runner.run(force=rerun_all)
    counts, code = summary.outcome()
    status = "complete" if code == 0 else "incomplete"
    return f"Run {status} · {summary.run_id} · {counts} · {cfg.mode}", summary.run_id


def _prepare_launch(
    runs_dir_text: str, tasks_root: str, editor_text: str, uploaded: Any, config_path: str,
    config_source: str = "", mode: str = "", max_workers: int = 0, resume: str = "",
    job_timeout: Optional[float | str] = None, force: bool = False, logger_override: str | None = None,
    provider: str = "custom", api_base: str = "", api_key: str = "", model_name: str = "",
    override_llm: bool = False,
) -> Tuple[RunConfig, str, bool, str]:
    """Resolve exactly one input and all run controls before dispatching any work."""
    source = _normalize_config_source(config_source)
    if not source:
        source = "editor" if (editor_text or "").strip() else "upload" if uploaded is not None else "picker"
    if source == "editor" and (editor_text or "").strip():
        data = parse_config_text(editor_text)
    elif source == "upload" and uploaded is not None:
        data = parse_config_text(_config_file_text(uploaded))
    elif source == "picker" and config_path:
        data = parse_config_text(_config_file_text(config_path))
    else:
        raise ValueError(f"No config provided for {source or 'the selected source'}.")
    reject_inline_credentials(data)
    cfg = RunConfig.from_dict(data)
    if not cfg.tasks:
        raise ValueError("Select at least one task.")
    cfg.runs_dir = runs_dir_text or cfg.runs_dir
    cfg, rerun = _apply_overrides(cfg, mode, max_workers, resume, job_timeout, force, logger_override)
    if override_llm:
        cfg.llm.pop("api_base", None)
        cfg.llm.pop("api_key_env", None)
        cfg.llm.update(_model_options(provider, api_base, model_name))
    if api_key and (not override_llm or provider == "ollama"):
        raise ValueError("To use a manual key, enable the provider override and choose a keyed provider.")
    cfg.validate()
    from trace_bench.registry import expand_special_tasks

    cfg.tasks = expand_special_tasks(cfg.tasks, tasks_root)
    return cfg, tasks_root, rerun, api_key or ""


def _preview_run(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """Show the effective job matrix without loading datasets, constructing a runner or exposing keys."""
    try:
        cfg, _, force, _ = _prepare_launch(*args, **kwargs)
        jobs = expand_matrix(cfg)
        budgets = ("num_steps", "num_iters", "num_search_iterations", "max_steps", "num_epochs",
                   "num_batches", "num_candidates", "num_proposals", "batch_size", "train_batch_size",
                   "reflection_minibatch_size")
        splits = ("num_train", "num_validate", "num_test", "architecture", "objective_mode", "generation_backend",
                  "target_model_id", "harbor_model", "harbor_env")
        warnings = []
        if cfg.mode == "real":
            warnings.append("Live run. Jobs can make multiple billable calls, including evaluation.")
        if cfg.max_workers > 1:
            warnings.append("Concurrent jobs can share process state. Use one worker for reproducible comparisons.")
        if any(t.id.startswith("dea:") for t in cfg.tasks):
            warnings.append("DEA generation and embedding backends are separate from the optimizer model.")
        if any(t.id.startswith("terminal_bench:") for t in cfg.tasks):
            warnings.append("Real Terminal-Bench requires Harbor, an environment and a separate Harbor model.")
        return {
            "mode": cfg.mode, "jobs": len(jobs), "seeds": sorted({j.seed for j in jobs}),
            "model": cfg.llm.get("model") or os.getenv("TRACE_LITELLM_MODEL") or "environment default",
            "provider": cfg.llm.get("provider", "environment default"), "warnings": warnings,
            **({"dspy_model": cfg.llm["dspy_model"]} if cfg.llm.get("dspy_model") else {}),
            "timeout_seconds": cfg.job_timeout, "workers": cfg.max_workers,
            "destination": str(Path(cfg.runs_dir) / (cfg.run_id or "<new run>")),
            "resume": "force rerun" if force else cfg.resume,
            "tasks": [{"task": t.id, **{k: t.eval_kwargs[k] for k in splits if k in t.eval_kwargs},
                       **({"trainable_params": t.trainable_params} if t.trainable_params else {})} for t in cfg.tasks],
            "trainers": [
                {"trainer": j.trainer_id, "seeds": j.trainer.seeds or cfg.seeds,
                 "optimizer": j.trainer.optimizer or "default", "logger": j.trainer.logger or "default",
                 **{k: v for k, v in j.resolved_kwargs["trainer_kwargs"].items() if k in budgets}}
                for j in jobs if j.task is cfg.tasks[0] and j.seed == (j.trainer.seeds or cfg.seeds)[0]
            ],
        }
    except ValueError as exc:
        return {"error": str(exc)}
    except (OSError, TypeError):
        return {"error": "Check the selected configuration and field types."}


def _unified_run(*args: Any, **kwargs: Any) -> Tuple[str, str]:
    """Dispatch only a valid launch and keep provider settings local to this run."""
    key = ""
    try:
        cfg, tasks_root, force, key = _prepare_launch(*args, **kwargs)
        expand_matrix(cfg)
        with _run_environment(cfg, key):
            return _run_config(cfg, cfg.runs_dir, tasks_root, "", 0, "", None, force)
    except ValueError as exc:
        if key.strip() and key.strip() in str(exc):
            return "Run failed. Check the provider and override key.", ""
        return f"Invalid input: {exc}", ""
    except Exception as exc:
        return f"Run failed ({type(exc).__name__}). Check the local run log.", ""


# ---------------------------------------------------------------------------
# Resume handler
# ---------------------------------------------------------------------------


def _resume_run(
    runs_dir_text: str,
    tasks_root: str,
    selected_run: str = "",
    new_run_id: bool = False,
    run_id: str | None = None,
) -> Tuple[str, str]:
    """Resume a previous run using its config snapshot."""
    # Backward compatibility for older callers/tests that pass `run_id=...`.
    if not selected_run and run_id:
        selected_run = run_id
    if not selected_run:
        return "No run selected to resume.", ""
    try:
        run_path = Path(selected_run)
        if not run_path.exists():
            run_path = Path(runs_dir_text) / selected_run
        run_id = run_path.name
        config_path = run_path / "meta" / "config.snapshot.yaml"
        if not config_path.exists():
            config_path = run_path / "config.snapshot.yaml"
        if not config_path.exists():
            return f"No config snapshot found in {run_path}", ""

        cfg = load_config(str(config_path))
        cfg.runs_dir = runs_dir_text if new_run_id else str(run_path.parent)
        cfg.resume = "auto"
        if not new_run_id:
            cfg.run_id = run_id  # preserve original run directory
        else:
            cfg.run_id = None  # generate fresh run_id

        if cfg.job_timeout is None:
            cfg.job_timeout = default_timeout(cfg.mode)
        runner = BenchRunner(cfg, tasks_root=tasks_root, job_timeout=cfg.job_timeout)
        with _run_environment(cfg):
            summary = runner.run(force=False)
        if summary.results:
            counts, code = summary.outcome()
            return f"Resume {'incomplete' if code else 'complete'} · {summary.run_id} · {counts}", summary.run_id
        return f"Resume incomplete · {summary.run_id} · no results", summary.run_id
    except Exception as exc:
        return f"Resume failed ({type(exc).__name__}). Check the run identity and configuration.", ""


# ---------------------------------------------------------------------------
# Main UI builder
# ---------------------------------------------------------------------------


def build_ui(
    runs_dir: str = "runs",
    tasks_root: Optional[str] = None,
    extra_tabs: Optional[Sequence[Tuple[str, TabBuilder]]] = None,
    include_registered_tabs: bool = True,
    *,
    session_setup: Optional[Dict[str, Any]] = None,
    review_gate: Any = None,
    poll_seconds: float = 2.0,
    workshop: StudentLab | None = None,
) -> Any:
    """Build the Gradio Blocks app without launching it.

    Returns ``None`` when Gradio is not installed. ``extra_tabs`` is a list of
    ``(title, builder)`` added after the built-in tabs, on top of the tabs
    registered with :func:`register_ui_tab` and the ``trace_bench.ui_tabs``
    entry points (set ``include_registered_tabs=False`` to ignore those).
    Pass ``session_setup`` and ``review_gate`` together for a notebook-owned session.
    Pass ``workshop`` alone to expose only a pair's metered trials, review and history.
    """
    if workshop is not None:
        if extra_tabs or session_setup is not None or review_gate is not None:
            raise ValueError("A workshop owns its tabs, session and review gate.")
        if "matplotlib.pyplot" not in sys.modules:
            import matplotlib

            matplotlib.use("Agg")  # Avoid initializing a GUI backend on a polling thread.
    gr = _import_gradio()
    if gr is None:
        return None

    ui_css = """
    .tb-gain {width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums;}
    .gradio-container .tb-gain :is(td, th) {text-align: left; padding: 10px; border: 0;
        border-bottom: 1px solid var(--border-color-primary);}
    .tb-gain td strong {font-variant-numeric: tabular-nums;}
    .tb-gain th {position: sticky; top: 0; background: var(--block-background); z-index: 1;}
    .tb-gain td {font-size: .9rem; overflow-wrap: anywhere; min-width: 90px;}
    .tb-gain td:first-child, .tb-gain td:nth-child(2) {min-width: 145px; max-width: 260px;}
    .tb-gain summary {cursor: pointer;}
    .tb-axis {width: 120px; background: linear-gradient(90deg, transparent 49.5%, currentColor 50%, transparent 50.5%);
              background-color: var(--background-fill-secondary); margin-top: 5px;}
    @media (max-width: 760px) {
        .gradio-container .tb-gain, .tb-gain tbody {display:block;}
        .tb-gain thead {position:absolute; width:1px; height:1px; overflow:hidden;}
        .tb-gain tr {display:grid; grid-template-columns: repeat(2, minmax(0, 1fr));
            border-bottom:1px solid var(--border-color-primary); padding: 8px 0;}
        .gradio-container .tb-gain tr td {display:block; min-width:0; max-width:none; border:none; padding:4px;}
        .tb-gain tr td:is(:nth-child(-n+2), :last-child) {grid-column:span 2;}
        .tb-gain td[data-label]::before {content:attr(data-label); display:block; font-size: .75rem; opacity:.8;}
    }
    """

    title = "Trace-Bench UI"
    if workshop is not None:
        title = "Trace-Bench student workshop"
        ui_css += "#pair-budget {position:sticky;top:0;z-index:5;background:var(--background-fill-primary);padding:8px}"
    else:
        ui_css += '.gradio-container [role="tablist"] {position:sticky;top:0;z-index:20;background:var(--body-background-fill)}'
    demo = gr.Blocks(title=title, css=ui_css)
    if workshop is not None:
        from trace_bench.ui.student_tab import build_workshop_tabs

        build_workshop_tabs(gr, workshop, demo)
        return demo

    initial_runs_dir = runs_dir or "runs"
    initial_tasks_root = tasks_root or _default_tasks_root()
    initial_configs_dir = _default_configs_dir()
    initial_configs = _list_configs(initial_configs_dir)
    tabs_to_add = _resolve_extra_tabs(extra_tabs, include_registered_tabs)
    tab_ctx = UIContext(runs_dir=initial_runs_dir, tasks_root=initial_tasks_root)

    # --- Internal callbacks ---

    from trace_bench.registry import _ALLOWED_BENCHES
    from trace_bench.ui.compare import build_compare_tab, gain_chart, initial_vs_final, job_choices, load_job_rows

    initial_config = next((p for p in initial_configs if Path(p).name == "smoke.yaml"), None)
    if initial_config:
        try:
            if load_config(initial_config).mode != "stub":
                initial_config = None
        except (OSError, ValueError, TypeError):
            initial_config = None

    def _refresh_configs(folder: str, current: str) -> Any:
        """Refresh choices without selecting a new live configuration."""
        choices = _list_configs(folder)
        return gr.Dropdown(choices=choices, value=current if current in choices else None)

    def _build_draft(*args: Any) -> Tuple[str, str]:
        """Switch sources only after the new draft validates."""
        try:
            return _compose_editor_config(*args), "editor"
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

    def _refresh_runs(folder: str, selected: str = "") -> Any:
        """Keep the exact selected path, even when sibling folders have the same run ID."""
        choices = run_choices(folder)
        value = selected if selected in {p for _, p in choices} else choices[0][1] if choices else None
        return gr.Dropdown(choices=choices, value=value)

    def _after_run(folder: str, run_id: str, selected: str, new_id: bool = True) -> Tuple[Any, str]:
        """Link the completed run and never display an unrelated last-modified run on error."""
        if not run_id:
            return gr.skip(), ""
        path = Path(folder) / run_id if new_id else Path(selected)
        if not path.is_dir():
            return gr.skip(), "Refresh the run directory to see these results."
        rows = load_job_rows(path)
        return _refresh_runs(folder, str(path)), gain_chart(rows[:8])

    def _load_selected_run(runs_dir_text: str, selected_run: str):
        if not selected_run:
            return "", [], "", "{}", "{}", "", [], "{}"
        run_path = Path(selected_run)
        if not run_path.exists():
            run_path = Path(runs_dir_text) / selected_run
        d = load_run_summary(run_path)
        return (
            d["config_text"],
            d["results_rows"],
            d["env_text"],
            json.dumps(d["summary"], indent=2, ensure_ascii=False),
            json.dumps(d["manifest"], indent=2, ensure_ascii=False),
            _tb_command(str(run_path)),
            d.get("leaderboard_rows", []),
            d.get("files_index_text", "{}"),
        )

    def _filter_rows(
        rows: List[Dict[str, Any]],
        suite: str,
        status: str,
        trainer_id: str,
        task_id: str,
    ):
        filtered = filter_results_rows(rows, suite=suite, status=status, trainer_id=trainer_id, task_substring="")
        if not task_id:
            return filtered
        return [row for row in filtered if _cell_to_text(row.get("task_id", "")) == task_id]

    def _load_job(runs_dir_text: str, selected_run: str, job_id: str) -> tuple:
        """Show evaluation and proposal evidence alongside the saved state snapshots."""
        if not selected_run or not job_id:
            return "", "{}", "{}", "", "", "", "", "", "", "", "", {}, {}, ""
        run_path = Path(selected_run)
        if not run_path.exists():
            run_path = Path(runs_dir_text) / selected_run
        d = load_job_details(run_path, job_id)
        record = d["evaluation"]
        summary = {k: d["job_results"].get(k) for k in (
            "status", "evaluation_split", "score_val_initial", "score_val_final", "score_val",
            "score_test", "total_tokens", "token_scope", "time_seconds",
        )}
        summary["selection"] = record.get("selection")
        summary["examples"] = {k: record[k].get("n") for k in ("val_initial", "val_final", "test")
                               if isinstance(record.get(k), dict)}
        summary["warnings"] = d["job_meta"].get("warnings", [])
        summary["candidate_validation"] = [s for s in d["stdout_tail"].splitlines()
                                            if s.startswith("Validating newly proposed candidates:")][-5:]
        return (
            d["job_dir"],
            json.dumps(d["job_meta"], indent=2, ensure_ascii=False),
            json.dumps(d["job_results"], indent=2, ensure_ascii=False),
            d["events_head"],
            d["tb_dir"],
            d.get("stdout_tail", ""),
            d.get("initial_state_yaml", json.dumps(d.get("initial_state", {}), indent=2, ensure_ascii=False)),
            d.get("best_state_yaml", json.dumps(d.get("best_state", {}), indent=2, ensure_ascii=False)),
            d.get("final_state_yaml", json.dumps(d.get("final_state", {}), indent=2, ensure_ascii=False)),
            d.get("state_history_tail", ""),
            json.dumps(d.get("initial_state", {}), indent=2, ensure_ascii=False),
            summary, record, initial_vs_final(d["job_meta"], record),
        )

    def _load_and_filter(
        runs_dir_text: str, selected_run: str, suite: str = "", status: str = "", trainer_id: str = "", task_sub: str = "",
    ) -> tuple:
        """Refresh filters from the active run, resetting them on a run change."""
        cfg_text, rows, env_text, summary, manifest, tb, leaderboard, files_index = _load_selected_run(runs_dir_text, selected_run)

        suite_choices = _dropdown_choices(rows, "suite")
        status_choices = _dropdown_choices(rows, "status")
        trainer_choices = _dropdown_choices(rows, "trainer_id")
        task_choices = _dropdown_choices(rows, "task_id")

        suite_selected = suite if suite in suite_choices else ""
        status_selected = status if status in status_choices else ""
        trainer_selected = trainer_id if trainer_id in trainer_choices else ""
        task_selected = task_sub if task_sub in task_choices else ""

        filtered = _filter_rows(rows, suite_selected, status_selected, trainer_selected, task_selected)
        all_headers, _ = _rows_to_table(rows, fallback_headers=list(RESULT_COLUMNS))
        headers, data = _rows_to_table(filtered, fallback_headers=all_headers)
        leader_headers, leader_data = _rows_to_table(leaderboard, fallback_headers=LEADERBOARD_COLUMNS)
        return (
            cfg_text,
            gr.Dataframe(headers=headers, value=data, interactive=False),
            env_text,
            summary,
            manifest,
            tb,
            gr.Dataframe(headers=leader_headers, value=leader_data, interactive=False),
            files_index,
            gr.Dropdown(choices=suite_choices, value=suite_selected),
            gr.Dropdown(choices=status_choices, value=status_selected),
            gr.Dropdown(choices=trainer_choices, value=trainer_selected),
            gr.Dropdown(choices=task_choices, value=task_selected),
        )

    def _load_jobs(folder: str, selected: str) -> tuple:
        """Change the job list and its details together, including when a run is empty."""
        choices = job_choices(load_run_summary(selected)["results_rows"]) if selected else []
        first = choices[0][1] if choices else None
        return gr.Dropdown(choices=choices, value=first), *_load_job(folder, selected, first)

    # --- Build UI ---

    with demo:
        gr.Markdown("# Trace-Bench")
        runs = run_choices(initial_runs_dir)
        with gr.Row(equal_height=True):
            runs_dir_text = gr.Textbox(value=initial_runs_dir, label="runs_dir", scale=2)
            run_selector = gr.Dropdown(choices=runs, value=runs[0][1] if runs else None, scale=3,
                                       label="Run for Browse, Inspector and Compare")
            refresh_btn = gr.Button("Refresh runs", scale=1, min_width=120)
        refresh_btn.click(_refresh_runs, inputs=[runs_dir_text, run_selector], outputs=[run_selector])
        runs_dir_text.blur(_refresh_runs, inputs=[runs_dir_text, run_selector], outputs=[run_selector])

        with gr.Tabs():
            with gr.Tab("Launch Run"):
                with gr.Row():
                    with gr.Column(scale=6):
                        gr.Markdown("### Configuration")
                        config_source = gr.Radio(choices=["picker", "upload", "editor"],
                                                 info="Picker and upload run their files. Building or typing activates the editor.",
                                                 value="picker" if initial_config else "editor", label="config source")
                        config_picker = gr.Dropdown(choices=initial_configs, value=initial_config,
                                                    label="config picker (select from list)")
                        with gr.Accordion("Upload or change config directory", open=False):
                            config_upload = gr.File(label="Upload YAML or JSON", file_types=[".yaml", ".yml", ".json"])
                            with gr.Row():
                                configs_dir_box = gr.Textbox(value=initial_configs_dir, label="Config directory")
                                refresh_configs_btn = gr.Button("Refresh configs")
                        with gr.Accordion("Build from tasks and trainers", open=False):
                            gr.Markdown("Building replaces the editor draft. Choose a suite for DEA or Terminal-Bench. "
                                        "Use HF for BBEH and QA. Other task options belong in `eval_kwargs`.")
                            with gr.Row():
                                bench_selector = gr.Dropdown(
                                    choices=[("Default suites", ""), *sorted(_ALLOWED_BENCHES)],
                                    value="", label="bench filter",
                                )
                                selected_tasks = gr.Dropdown(choices=[], multiselect=True, label="Tasks", scale=3)
                            selected_trainers = gr.CheckboxGroup(choices=[], label="Trainers")
                            with gr.Row():
                                seeds = gr.Textbox(value="123", label="Seeds · comma-separated")
                                steps = gr.Number(value=1, label="Steps", precision=0, minimum=1)
                                batch = gr.Textbox(label="Batch size", placeholder="Trainer default")
                            with gr.Row():
                                candidates = gr.Number(value=2, label="PrioritySearch candidates", precision=0, minimum=1)
                                proposals = gr.Number(value=2, label="PrioritySearch proposals", precision=0, minimum=1)
                            gr.Markdown("Steps and batch size apply to PrioritySearch, GEPA and OptimizeAnything. "
                                        "Use YAML for other trainers. Blank split sizes use task defaults.")
                            with gr.Row():
                                train_n = gr.Textbox(label="HF / DEA train")
                                val_n = gr.Textbox(label="HF / DEA validation")
                                test_n = gr.Textbox(label="HF / DEA test", placeholder="0 disables")
                            with gr.Accordion("Architectures and discovery", open=False):
                                architectures = gr.CheckboxGroup(choices=_architecture_names(), value=["native"],
                                                                 label="Architectures")
                                check_arch_btn = gr.Button("Check applicability")
                                arch_table = gr.Markdown()
                                with gr.Row():
                                    discover_tasks_btn = gr.Button("Discover Tasks")
                                    discover_trainers_btn = gr.Button("Discover Trainers")
                                discovery_output = gr.Textbox(label="Discovery results", lines=4, interactive=False)
                                verbose_trainer = gr.Checkbox(value=False, label="Verbose trainer output")
                            build_editor_btn = gr.Button("Build configuration")
                        config_editor = gr.Code(value=_load_uploaded_config_to_editor(initial_config),
                                                label="Config editor", language="yaml", lines=12, interactive=True)
                        with gr.Accordion("Save draft as a new configuration", open=False):
                            save_path_box = gr.Textbox(label="Filename in configs", placeholder="my_experiment.yaml")
                            save_btn = gr.Button("Save config")
                            save_log = gr.Textbox(label="Save status", interactive=False)

                    with gr.Column(scale=5):
                        gr.Markdown("### Run controls")
                        with gr.Row():
                            mode = gr.Dropdown(choices=[("From config", ""), "stub", "real"], value="", label="Mode")
                            max_workers = gr.Number(value=0, label="Workers · 0 keeps config", minimum=0, precision=0)
                        with gr.Accordion("Model for builder or explicit override", open=False):
                            gr.Markdown("The builder uses these settings. Existing YAML and environment settings take "
                                        "precedence at launch unless you enable the override.")
                            provider = gr.Dropdown(choices=["custom", "openai", "openrouter", "ollama"],
                                                   value="openrouter", label="Provider")
                            api_base = gr.Textbox(value="https://openrouter.ai/api/v1", label="Base URL")
                            model_name = gr.Textbox(value=DEFAULT_OPENROUTER_MODEL, label="Model")
                            model_hint = gr.Markdown(_provider_model_hint("openrouter")[1])
                            override_llm = gr.Checkbox(label="Override provider, base URL and model for this run")
                            api_key = gr.Textbox(value="", label="Optional key for this override", type="password",
                                                 placeholder="Use server environment")
                        with gr.Accordion("Execution, logging and task root", open=False):
                            tasks_root_box = gr.Textbox(value=initial_tasks_root, label="tasks_root for launch and resume")
                            job_timeout = gr.Textbox(value="", label="Timeout in seconds · 0 disables",
                                                    placeholder="From config, otherwise 600 real / 0 stub")
                            with gr.Row():
                                resume = gr.Dropdown(choices=[("From config", ""), "auto", "failed", "none"],
                                                     value="", label="Resume policy")
                                logger_override = gr.Dropdown(choices=_logger_choices(), value="default",
                                                              label="Logger override")
                            force = gr.Checkbox(value=False, label="Force rerun of all jobs, ignoring resume")
                        gr.Markdown("Choose trainable prompts, functions and other targets in **Optimisation setup**.")
                        gr.Markdown("Preview checks the matrix without running models. **Real runs can incur charges.** "
                                    "Interrupt the host terminal or notebook to stop a run.")
                        with gr.Row():
                            preview_btn = gr.Button("Preview plan")
                            run_btn = gr.Button("Run", variant="primary")
                        plan = gr.JSON(label="Effective configuration", open=True)
                        run_log = gr.Textbox(label="Run log", lines=2, interactive=False)
                        last_run_id = gr.Textbox(label="Last run_id", interactive=False)
                latest = gr.HTML(label="Last launch · first eight jobs")

                discover_inputs = [tasks_root_box, bench_selector, selected_tasks]
                for event in (discover_tasks_btn.click, bench_selector.input):
                    event(_discover_tasks_for_ui, inputs=discover_inputs, outputs=[discovery_output, selected_tasks])
                discover_trainers_btn.click(_discover_trainers_for_ui, inputs=[selected_trainers],
                                            outputs=[discovery_output, selected_trainers])
                demo.load(_discover_tasks_for_ui, inputs=discover_inputs, outputs=[discovery_output, selected_tasks])
                demo.load(_discover_trainers_for_ui, inputs=[selected_trainers],
                          outputs=[discovery_output, selected_trainers])
                draft_inputs = [mode, selected_tasks, selected_trainers, provider, api_base, model_name,
                                verbose_trainer, architectures, tasks_root_box, seeds, steps, candidates,
                                proposals, batch, train_n, val_n, test_n]
                build_editor_btn.click(_build_draft, inputs=draft_inputs, outputs=[config_editor, config_source])
                check_arch_btn.click(_architecture_table, inputs=[selected_tasks, tasks_root_box, train_n, val_n, test_n],
                                     outputs=[arch_table])
                refresh_configs_btn.click(_refresh_configs, inputs=[configs_dir_box, config_picker], outputs=[config_picker])
                config_picker.input(lambda p: (_load_uploaded_config_to_editor(p), "picker"),
                                    inputs=[config_picker], outputs=[config_editor, config_source])
                config_upload.upload(lambda p: (_load_uploaded_config_to_editor(p), "upload"),
                                     inputs=[config_upload], outputs=[config_editor, config_source])
                config_editor.input(lambda: "editor", outputs=[config_source], queue=False)
                save_btn.click(_save_config, inputs=[config_editor, save_path_box], outputs=[save_log])
                provider.input(_provider_ui_state, inputs=[provider, api_base, model_name],
                               outputs=[api_base, api_key, model_name, model_hint])
                launch_inputs = [runs_dir_text, tasks_root_box, config_editor, config_upload, config_picker,
                                 config_source, mode, max_workers, resume, job_timeout, force, logger_override,
                                 provider, api_base, api_key, model_name, override_llm]
                # Keep server state inside a tab. Gradio duplicates labels for non-tab siblings.
                from trace_bench.ui.interactive import session_tabs

                tabs = session_tabs(gr, demo, launch_inputs, [config_editor, config_source], api_key, session_setup,
                                    review_gate, poll_seconds, "Human review" in dict(tabs_to_add))
                gr.on(triggers=[widget.change for widget in launch_inputs], fn=lambda: None, outputs=[plan], queue=False)
                preview_btn.click(_preview_run, inputs=launch_inputs, outputs=[plan])
                run_evt = run_btn.click(_unified_run, inputs=launch_inputs, outputs=[run_log, last_run_id])
                run_evt.then(lambda: "", outputs=[api_key])
                run_evt.then(_after_run, inputs=[runs_dir_text, last_run_id, run_selector],
                             outputs=[run_selector, latest])

            with gr.Tab("Browse Runs"):
                with gr.Accordion("Config & metadata", open=False):
                    config_box = gr.Code(label="config.snapshot.yaml", language="yaml")
                    env_box = gr.Code(label="env.json", language="json")
                    summary_box = gr.Code(label="summary.json", language="json")
                    manifest_box = gr.Code(label="meta/manifest.json", language="json")
                    files_index_box = gr.Code(label="meta/files_index.json", language="json")

                gr.Markdown("#### Filters")
                with gr.Row():
                    suite_filter = gr.Dropdown(choices=[""], value="", label="suite (exact)")
                    status_filter = gr.Dropdown(choices=[""], value="", label="status (exact)")
                    trainer_filter = gr.Dropdown(choices=[""], value="", label="trainer_id (exact)")
                    task_filter = gr.Dropdown(choices=[""], value="", label="task_id (exact)")

                results_df = gr.Dataframe(label="All jobs · filtered", interactive=False)
                leaderboard_df = gr.Dataframe(label="Leaderboard · full run, best seed per configuration", interactive=False)

                with gr.Accordion("TensorBoard", open=False):
                    tb_cmd = gr.Textbox(label="TensorBoard command", lines=2, interactive=False)
                    tb_launch_btn = gr.Button("Start TensorBoard + show URL/command")
                    tb_launch_log = gr.Textbox(label="TensorBoard status", lines=2, interactive=False)

                with gr.Accordion("Resume the selected configuration", open=False):
                    gr.Markdown("Uses the saved mode, model and settings. Real runs can incur charges. "
                                "The shared task root is set under Launch Run.")
                    resume_new_id = gr.Checkbox(value=False, label="Create a new run instead of resuming in place")
                    resume_btn = gr.Button("Resume selected run")
                    resume_log = gr.Textbox(label="Resume log", lines=2, interactive=False)
                    resume_run_id = gr.Textbox(label="Resumed run_id", interactive=False)
                    resumed = gr.HTML()

                shared = [runs_dir_text, run_selector]
                filters = [suite_filter, status_filter, trainer_filter, task_filter]
                browse = [config_box, results_df, env_box, summary_box, manifest_box, tb_cmd, leaderboard_df,
                          files_index_box, *filters]
                for event in (run_selector.change, demo.load):
                    event(_load_and_filter, inputs=shared, outputs=browse)
                for widget in filters:
                    widget.input(_load_and_filter, inputs=shared + filters, outputs=browse)

                tb_launch_btn.click(
                    lambda selected: _try_launch_tensorboard(selected) if selected else "Select a run first.",
                    inputs=[run_selector], outputs=[tb_launch_log],
                )
                resume_btn.click(
                    _resume_run, inputs=[runs_dir_text, tasks_root_box, run_selector, resume_new_id],
                    outputs=[resume_log, resume_run_id],
                ).then(_after_run, inputs=[runs_dir_text, resume_run_id, run_selector, resume_new_id],
                       outputs=[run_selector, resumed])

            with gr.Tab("Job Inspector"):
                job_selector = gr.Dropdown(choices=[], label="Job · task, trainer, seed and ID")
                case_gains = gr.HTML()
                evidence = gr.JSON(label="Evaluation and selection")
                with gr.Accordion("Per-example scores, paired statistics and checks", open=False):
                    evaluation = gr.JSON(label="evaluation.json")
                with gr.Accordion("Initial, best and final states", open=False):
                    initial_state = gr.Code(label="initial_state.yaml", language="yaml")
                    best_state = gr.Code(label="best_state.yaml", language="yaml")
                    final_state = gr.Code(label="final_state.yaml", language="yaml")
                    state_history = gr.Code(label="state_history.jsonl (tail)", language="json")
                    initial_state_json = gr.Code(label="initial_state.json (raw)", language="json")
                with gr.Accordion("Raw results and diagnostics", open=False):
                    job_dir = gr.Textbox(label="job_dir", interactive=False)
                    tb_dir = gr.Textbox(label="tb_dir", interactive=False)
                    job_meta = gr.Code(label="job_meta.json", language="json")
                    job_results = gr.Code(label="results.json", language="json")
                    events_head = gr.Code(label="events.jsonl (head)", language="json")
                    stdout_tail = gr.Textbox(label="stdout.log (tail)", lines=14, max_lines=30, interactive=False)

                job_outputs = [job_dir, job_meta, job_results, events_head, tb_dir, stdout_tail, initial_state,
                               best_state, final_state, state_history, initial_state_json, evidence, evaluation, case_gains]
                for event in (run_selector.change, demo.load):
                    event(_load_jobs, inputs=shared, outputs=[job_selector, *job_outputs])
                job_selector.input(_load_job, inputs=[*shared, job_selector], outputs=job_outputs)

            with gr.Tab("Compare"):
                build_compare_tab(gr, tab_ctx, run_selector, demo, runs_dir_text)

            # ========== Extra tabs (register_ui_tab / entry points) ==========
            if session_setup is not None:
                # An embedded runner and its gate must never be split by an old notebook registration.
                tabs_to_add = [(title, fn) for title, fn in tabs_to_add if title not in tabs]
            tabs.update(tabs_to_add)
            demo.trace_bench_failed_tabs = _build_extra_tabs(gr, list(tabs.items()), tab_ctx)
            demo.trace_bench_extra_tabs = [title for title, _ in tabs_to_add]

        # MLflow status
        try:
            import mlflow  # noqa: F401
            mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI", "")
            if mlflow_uri:
                gr.Markdown("**MLflow** mirroring enabled.")
            else:
                gr.Markdown("**MLflow** installed but `MLFLOW_TRACKING_URI` not set. Mirroring disabled.")
        except Exception:
            gr.Markdown("MLflow not installed. UI works without it.")

    return demo


def launch_ui(
    runs_dir: str,
    tasks_root: Optional[str] = None,
    share: Optional[bool] = None,
    port: Optional[int] = None,
    extra_tabs: Optional[Sequence[Tuple[str, TabBuilder]]] = None,
) -> int:
    launch_kwargs: Dict[str, Any] = {"share": bool(share)}
    if share:
        password = os.getenv("TRACE_BENCH_UI_PASSWORD")
        if not password:
            raise ValueError("Set TRACE_BENCH_UI_PASSWORD to share read-only run counts.")
        gr = _import_gradio()
        if gr is None:
            return 1
        with gr.Blocks() as demo:
            gr.Markdown("## Trace-Bench run counts")
            gr.Dataframe(headers=["Run", "OK", "Failed", "Skipped"], interactive=False,
                         value=[[r.run_id, *(r.counts.get(k, 0) for k in ("ok", "failed", "skipped"))]
                                for r in discover_runs(runs_dir)])
        launch_kwargs["auth"] = ("reviewer", password)
    else:
        demo = build_ui(runs_dir, tasks_root=tasks_root, extra_tabs=extra_tabs)
        if demo is None:
            print("Gradio is not installed. Install with: pip install gradio")
            return 1
        launch_kwargs["server_name"] = "127.0.0.1"

    if port is not None:
        launch_kwargs["server_port"] = port
    demo.launch(**launch_kwargs)
    return 0


__all__ = [
    "UIContext",
    "build_ui",
    "launch_ui",
    "register_ui_tab",
    "registered_ui_tabs",
    "unregister_ui_tab",
]
