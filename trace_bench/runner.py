from __future__ import annotations

import contextlib
from copy import deepcopy

from concurrent.futures import ThreadPoolExecutor, as_completed, Future
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import hashlib
import uuid
import importlib
import inspect
import json
import logging
import multiprocessing
import os
import random
import tempfile
import threading
import time
import traceback
from contextlib import redirect_stdout, redirect_stderr

from trace_bench._paths import DEFAULT_TASKS_ROOT
from trace_bench.artifacts import (
    JobArtifacts,
    RunArtifacts,
    append_event,
    append_state_event,
    _git_info,
    reject_inline_credentials,
    append_results_csv,
    write_csv,
    init_job_dir,
    init_run_dir,
    write_config_snapshot,
    write_env_json,
    write_git_json,
    write_manifest,
    write_job_meta,
    write_job_results,
    write_summary,
    write_json,
    write_yaml,
    write_files_index,
)
from trace_bench.config import RunConfig, TaskConfig, TrainerConfig
from trace_bench.matrix import JobSpec, compute_run_id, expand_matrix, _stable_hash
from trace_bench.registry import (
    expand_special_tasks,
    load_task_bundle,
    priority_search_example_trainers_supported,
)
from trace_bench.resolve import merge_kwargs, resolve_trainer_kwargs
from trace_bench.results import (
    AGGREGATE_COLUMNS,
    LEADERBOARD_COLUMNS,
    _num,
    aggregate_results,
    variant_label,
    RESULT_COLUMNS,
    build_leaderboard_rows,
    build_results_csv_row,
    build_results_row,
    summarize_results,
)

from trace_bench.integrations.mlflow_client import MLflowRunContext, log_job_result, log_run_end, log_run_start
from trace_bench.null_logger import NullLogger
from trace_bench.usage import MeteredLLM, UsageLedger, token_counts


logger = logging.getLogger(__name__)

try:
    from opto.trace.nodes import ParameterNode
except Exception:  # pragma: no cover - only when opto is not available
    ParameterNode = object  # type: ignore


_NONE_LOGGER_ALIASES = {"none", "null", "off", "disable", "disabled"}
_BROKEN_PRIORITY_SEARCH_EXAMPLE_TRAINERS = {
    "SequentialUpdate",
    "SequentialSearch",
    "BeamSearch",
}


# ---------------------------------------------------------------------------
# Trainer / algorithm resolution
# ---------------------------------------------------------------------------

# Static map for well-known aliases. For anything not listed here,
# _resolve_algorithm falls back to dynamic import from the registry.
_ALGORITHM_MAP: Dict[str, Tuple[str, str]] = {
    "GEPA-Base": ("opto.features.gepa.gepa_algorithms", "GEPAAlgorithmBase"),
    "GEPA-UCB": ("opto.features.gepa.gepa_algorithms", "GEPAUCBSearch"),
    "GEPA-Beam": ("opto.features.gepa.gepa_algorithms", "GEPABeamPareto"),
}
_GEPA_COMPAT_FALLBACK: Tuple[str, str] = (
    "opto.trainer.algorithms.classical_algorithms",
    "ParetobasedPS",
)

# Reverse alias: class name -> trainer_id used in configs
_TRAINER_ALIASES_REV: Dict[str, str] = {
    "GEPAAlgorithmBase": "GEPA-Base",
    "GEPAUCBSearch": "GEPA-UCB",
    "GEPABeamPareto": "GEPA-Beam",
}


def _trainer_resolution(name: str) -> Dict[str, Any]:
    """Record the requested trainer and available implementation in job_meta.

    ``GEPA-*`` aliases target ``opto.features.gepa``, which only some OpenTrace
    branches ship. Running the ParetobasedPS fallback requires explicit opt-in.
    """
    algo = _resolve_algorithm(name)
    if isinstance(algo, type):
        resolved = f"{algo.__module__}.{algo.__qualname__}"
    else:
        resolved = str(algo)
    fallback = (
        name in _ALGORITHM_MAP
        and isinstance(algo, type)
        and (algo.__module__, algo.__name__) == _GEPA_COMPAT_FALLBACK
    )
    out: Dict[str, Any] = {"requested": name, "resolved": resolved, "compat_fallback": bool(fallback)}
    if fallback:
        out["note"] = (
            f"{name} requested but {_ALGORITHM_MAP[name][0]} is not installed; "
            f"the optional fallback is {_GEPA_COMPAT_FALLBACK[1]}. For portable GEPA use "
            "OptimizeAnythingTrainer (OpenTrace experimental optimize_anything or the gepa package)."
        )
    return out


def _resolve_algorithm(name: str):
    """Resolve a trainer name to an algorithm class or string.

    Resolution order:
    1. "PrioritySearch" -> returned as string (opto handles it natively)
    2. Static _ALGORITHM_MAP entries (GEPA-*)
    3. Dynamic import: try to find the class in opto.trainer.algorithms
       and opto.features modules
    4. Fallback: return name as-is (let opto raise if unknown)
    """
    if name == "PrioritySearch":
        return "PrioritySearch"

    # Static map
    if name in _ALGORITHM_MAP:
        import importlib
        candidates = [_ALGORITHM_MAP[name]]
        if name in {"GEPA-Base", "GEPA-UCB", "GEPA-Beam"}:
            candidates.append(_GEPA_COMPAT_FALLBACK)
        for module_path, class_name in candidates:
            try:
                mod = importlib.import_module(module_path)
                cls = getattr(mod, class_name, None)
                if isinstance(cls, type):
                    return cls
            except Exception:
                continue
        return name

    # Dynamic resolution: try common locations
    import importlib

    # Check if name is a class name (not an alias)
    real_name = name
    for alias, tid in _TRAINER_ALIASES_REV.items():
        if tid == name:
            real_name = alias
            break

    # Search opto modules and local trace_bench.trainers together
    from trace_bench.registry import _iter_module_names as _iter
    search_modules = [
        "opto.trainer.algorithms",
        "opto.trainer.algorithms.basic_algorithms",
        "opto.trainer.algorithms.beamsearch_algorithm",
        "opto.trainer.algorithms.UCBsearch",
        "opto.trainer.algorithms.aggregator",
        "opto.features.gepa.gepa_algorithms",
        "opto.features.priority_search.priority_search",
        "opto.features.priority_search.examples",
        *_iter("trace_bench.trainers"),
    ]

    for module_path in search_modules:
        try:
            mod = importlib.import_module(module_path)
            cls = getattr(mod, real_name, None) or getattr(mod, name, None)
            if cls is not None and isinstance(cls, type):
                return cls
        except Exception:
            continue

    return name


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class RunSummary:
    run_id: str
    results: List[Dict[str, Any]]

    def outcome(self) -> Tuple[str, int]:
        """Report empty, failed, skipped and successful runs consistently."""
        counts = summarize_results(self.results)["counts"]
        failed = any(n for status, n in counts.items() if status not in {"ok", "skipped"})
        return ", ".join(f"{n} {key}" for key, n in counts.items()), 1 if failed else (0 if counts["ok"] else 2)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _apply_llm_config(llm_cfg: dict[str, Any], *, mode: str = "real", configure_dspy: bool = True) -> None:
    llm_cfg = dict(llm_cfg or {})
    provider = str(llm_cfg.get("provider") or "").lower()
    base_url = str(llm_cfg.get("base_url") or llm_cfg.get("api_base") or "")
    model = str(llm_cfg.get("model") or "")
    api_key_env = str(llm_cfg.get("api_key_env") or "")
    if base_url:
        os.environ["OPENAI_BASE_URL"] = base_url
        os.environ["OPENAI_API_BASE"] = base_url
    if model:
        os.environ["TRACE_LITELLM_MODEL"] = model
    if api_key_env and os.environ.get(api_key_env):
        key = os.environ[api_key_env]
        if provider == "openrouter":
            os.environ["OPENROUTER_API_KEY"] = key
            os.environ.setdefault("OPENAI_API_KEY", key)
        elif provider == "openai":
            os.environ["OPENAI_API_KEY"] = key

    # --- Bridge to DSPy's global LM (separate from Trace/LiteLLM stack) ----
    # DSPy uses its own LM registry; TRACE_LITELLM_MODEL has no effect on it.
    # When a model is specified, also configure dspy.settings.lm so that
    # DSPyTrainer runs can work without needing an explicit dspy_lm param.
    #
    # Override via `llm.dspy_model` in the run YAML if you need a different
    # model string for DSPy (e.g. "gemini/gemini-3-flash-preview") vs Trace.
    # If omitted, `llm.model` is used with an auto-added provider prefix.
    if configure_dspy and model and mode == "real":
        try:
            import dspy as _dspy  # optional dependency

            dspy_model = str(llm_cfg.get("dspy_model") or "")
            if not dspy_model:
                # Auto-prefix bare model names so LiteLLM (used by dspy.LM)
                # knows which provider to call.
                dspy_model = model
                if "/" not in dspy_model:
                    name_lower = dspy_model.lower()
                    if "gemini" in name_lower:
                        dspy_model = f"gemini/{dspy_model}"
                    elif "gpt" in name_lower or "o1" in name_lower or "o3" in name_lower:
                        dspy_model = f"openai/{dspy_model}"
                    elif "claude" in name_lower:
                        dspy_model = f"anthropic/{dspy_model}"

            lm_kwargs: Dict[str, Any] = {"cache": False}
            # Pass API key when we know it (Gemini uses GEMINI_API_KEY)
            if "gemini" in dspy_model.lower():
                gemini_key = os.environ.get("GEMINI_API_KEY", "")
                if gemini_key:
                    lm_kwargs["api_key"] = gemini_key
            elif base_url:
                lm_kwargs["api_base"] = base_url

            _dspy.configure(lm=_dspy.LM(model=dspy_model, **lm_kwargs))
        except Exception:
            pass  # DSPy not installed or config failed — not fatal


def _current_llm_meta(llm: dict[str, Any] | None = None) -> dict[str, str]:
    """Use explicit run settings before falling back to environment defaults."""
    llm = llm or {}
    base = str(llm.get("base_url") or llm.get("api_base") or os.getenv("OPENAI_BASE_URL")
               or os.getenv("OPENAI_API_BASE") or "")
    provider = "openrouter" if "openrouter.ai" in base else ("openai" if base else "")
    return {
        "llm_provider": str(llm.get("provider") or provider).lower(),
        "llm_model": str(llm.get("model") or os.getenv("TRACE_LITELLM_MODEL", "")),
        "llm_base_url": base,
    }

_MAX_COMPLETION_TOKEN_MODEL_PREFIXES = ("gpt-5", "o1", "o3", "o4")


def _uses_max_completion_tokens(model: str) -> bool:
    """Return True when an OpenAI model rejects the legacy max_tokens field."""
    normalized = model.split("/", 1)[1] if model.startswith("openai/") else model
    normalized = normalized.lower()
    return normalized.startswith(_MAX_COMPLETION_TOKEN_MODEL_PREFIXES)


class _MaxCompletionTokensLLM:
    """Adapter that maps max_tokens to max_completion_tokens for newer OpenAI models."""

    def __init__(self, llm: Any) -> None:
        self._llm = llm

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Forward calls after translating the token budget keyword."""
        if "max_tokens" in kwargs and "max_completion_tokens" not in kwargs:
            kwargs = dict(kwargs)
            kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
        return self._llm(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        """Delegate metadata and usage attributes to the wrapped LLM."""
        if name.startswith("__"):
            raise AttributeError(name)
        try:
            llm = object.__getattribute__(self, "_llm")
        except AttributeError as exc:
            raise AttributeError(name) from exc
        return getattr(llm, name)


def _make_optimizer_litellm(litellm_cls: Any, model: str) -> Any:
    """Build the LiteLLM object passed into OpenTrace optimizers."""
    try:
        llm = litellm_cls(model=model, mm_beta=False)
    except TypeError as exc:
        if "mm_beta" not in str(exc):
            raise
        llm = litellm_cls(model=model)
    from trace_bench.llm import DEFAULT_OPENROUTER_MODEL, with_openrouter_reasoning

    if model == DEFAULT_OPENROUTER_MODEL:
        return with_openrouter_reasoning(llm, model, "high")
    if _uses_max_completion_tokens(model):
        return _MaxCompletionTokensLLM(llm)
    return llm


def _state_value(value: Any) -> Any:
    """Detach container values without copying opaque client or model objects."""
    return deepcopy(value) if isinstance(value, (dict, list, tuple, set, bytearray)) else value


def _snapshot_model_state(model: Any) -> Dict[str, Any]:
    def _node_state(node: Any, idx: int | None = None) -> Dict[str, Any]:
        """Distinguish a legitimate null parameter from a program without data."""
        entry = {
            "index": idx,
            "name": getattr(node, "name", None),
            "trainable": getattr(node, "trainable", None),
        }
        if hasattr(node, "data"):
            try:
                entry["value"] = _state_value(node.data)
            except Exception as exc:
                logger.warning("Cannot snapshot parameter %s (%s)", idx, type(exc).__name__)
                entry["restorable"] = False
        return entry

    if isinstance(model, ParameterNode):
        return {"kind": "ParameterNode", "parameter": _node_state(model)}
    if hasattr(model, "parameters"):
        try:
            params = list(model.parameters())
        except Exception:
            params = []
        return {
            "kind": type(model).__name__,
            "parameters": [_node_state(p, i) for i, p in enumerate(params)],
        }
    return {"kind": type(model).__name__, "repr": str(model)}


def _set_param_value(param: Any, value: Any) -> bool:
    """Set a parameter's value; True on success.

    Trace nodes expose ``data`` as a read-only property (no setter in any
    OpenTrace release), so ``node.data = v`` raises and used to be swallowed:
    the best state was silently never restored. Use the node's own ``_set``
    (what optimisers use), then ``_data``, then a plain ``data`` attribute.
    """
    setter = getattr(param, "_set", None)
    if callable(setter):
        try:
            setter(value)
            return True
        except Exception:
            pass
    if hasattr(param, "_data"):
        try:
            param._data = value
            return True
        except Exception:
            pass
    try:
        param.data = value
        return True
    except Exception:
        return False


def _apply_model_state(model: Any, state: Dict[str, Any]) -> int:
    """Restore matching data-bearing parameters, rejecting changed layouts."""
    if isinstance(model, ParameterNode):
        params, entries = [model], [state.get("parameter") or {}]
    else:
        entries = state.get("parameters") or []
        if not entries:
            return 0
        params = list(model.parameters())
        by_index = {entry.get("index"): entry for entry in entries}
        if len(by_index) != len(entries) or set(by_index) != set(range(len(params))):
            raise ValueError("Cannot restore selected state with missing or duplicate parameter indices")
        entries = [by_index[i] for i in range(len(params))]
    if any(entry.get("restorable") is False for entry in entries):
        raise ValueError("Cannot restore selected state with a noncopyable parameter")
    if len(params) != len(entries) or any(
        "name" in entry and entry["name"] != getattr(param, "name", None)
        for param, entry in zip(params, entries)
    ):
        raise ValueError("Cannot restore selected state after a parameter layout change")
    return sum(
        _set_param_value(param, _state_value(entry["value"]))
        for param, entry in zip(params, entries) if "value" in entry
    )


def _select_best_state(initial_state: Dict[str, Any], final_state: Dict[str, Any], score_initial: Any, score_final: Any) -> Dict[str, Any]:
    """Return the best finite candidate, preferring the final state on a tie."""
    a, b = _num(score_initial), _num(score_final)
    if a is None and b is None:
        raise ValueError("No valid validation score")
    return final_state if b is not None and (a is None or b >= a) else initial_state


def _choose_best(
    bundle: Dict[str, Any],
    initial: Dict[str, Any],
    final: Dict[str, Any],
    initial_state: Dict[str, Any],
    final_state: Dict[str, Any],
) -> Tuple[Dict[str, Any], Any, Dict[str, Any]]:
    """Pick initial or final state; returns ``(best_state, score_val, selection)``.

    Without a multi-objective config this is the historical rule (keep the
    final state unless its scalar validation score is lower). When the bundle
    carries an ``ObjectiveConfig`` in ``weighted`` or ``pareto`` mode and both
    evaluations produced per-metric means, the same rule the trainer optimised
    is used (``opto.trainer.objectives.select_best``; ties keep the final
    state), so the reported best state matches the stated objective.
    """
    si, sf = _num(initial.get("score")), _num(final.get("score"))
    cfg = bundle.get("objective_config")
    mi, mf = initial.get("metrics"), final.get("metrics")
    mode = getattr(cfg, "mode", None)
    fallback_note = ""
    if si is not None and sf is not None and mode in ("weighted", "pareto") and isinstance(mi, dict) and isinstance(mf, dict) and mi and mf:
        try:
            from opto.trainer.objectives import select_best

            idx = select_best([(dict(mf), "final"), (dict(mi), "initial")], cfg)
            chosen = "final" if idx == 0 else "initial"
            return (
                final_state if chosen == "final" else initial_state,
                sf if chosen == "final" else si,
                {"rule": f"objective_config:{mode}", "chosen": chosen,
                 "metrics_initial": mi, "metrics_final": mf},
            )
        except Exception as exc:
            fallback_note = f"objective selection failed ({type(exc).__name__}: {exc}); scalar rule used"
    best = _select_best_state(initial_state, final_state, si, sf)
    score_val = sf if best is final_state else si
    selection = {"rule": "scalar_max", "chosen": "final" if best is final_state else "initial"}
    if fallback_note:
        selection["note"] = fallback_note
    return best, score_val, selection


def _evaluation_record(
    initial: Dict[str, Any], final: Dict[str, Any], test: Optional[Dict[str, Any]], selection: Dict[str, Any],
) -> Dict[str, Any]:
    """Per-example and per-metric evaluation details persisted per job."""
    keep = ("dataset", "n", "score", "example_ids", "per_example", "metrics", "metrics_error", "per_example_metrics")
    rec: Dict[str, Any] = {
        "val_initial": {k: initial.get(k) for k in keep if k in initial},
        "val_final": {k: final.get(k) for k in keep if k in final},
        "selection": selection,
    }
    if test is not None:
        rec["test"] = {k: test.get(k) for k in keep if k in test}
    a, b = initial.get("per_example"), final.get("per_example")
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and a:
        try:
            from trace_bench.stats import paired_evaluations

            rec["val_final_vs_initial"] = paired_evaluations(initial, final, n_boot=2000, seed=0)
        except (ValueError, ArithmeticError) as exc:
            rec["comparison_error"] = str(exc)
    return rec


def _job_checks(bundle: Dict[str, Any], initial_state: Dict[str, Any], best_state: Dict[str, Any]) -> Dict[str, Any]:
    """Cheap, read-only checks stored with each job (see trace_bench.checks)."""
    out: Dict[str, Any] = {}
    try:
        from trace_bench.checks import check_split_overlap, validate_candidate

        ov = check_split_overlap(bundle)
        out["split_overlap"] = ov
        out["candidate_warnings"] = validate_candidate(bundle, initial_state or {}, best_state or {})
    except Exception as exc:  # checks must never fail a job
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _token_scope_note() -> str:
    return "trace_optimization_only"


def _state_rel_paths(job_id: str) -> Dict[str, str]:
    base = Path("jobs") / job_id / "artifacts"
    return {
        "initial_state_path": (base / "initial_state.yaml").as_posix(),
        "best_state_path": (base / "best_state.yaml").as_posix(),
        "final_state_path": (base / "final_state.yaml").as_posix(),
        "state_history_path": (base / "state_history.jsonl").as_posix(),
    }


def _extract_token_usage(value: Any) -> Dict[str, int]:
    """Sum independent optimizer clients once, including shared ledger roles."""
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    seen: set[tuple[int, str | None]] = set()

    def collect(item: Any) -> None:
        """Traverse only optimizer configs, avoiding arbitrary provider internals."""
        key = (id(item.ledger), item.role) if isinstance(item, MeteredLLM) else (id(item), None)
        if key in seen:
            return
        seen.add(key)
        if isinstance(item, (list, tuple)):
            for child in item:
                collect(child)
            return
        if isinstance(item, MeteredLLM):
            item = item.ledger.summary().get(item.role, {})
        for attr in (None, "usage", "token_usage", "stats", "last_usage"):
            try:
                data = item if attr is None else (item.get(attr) if isinstance(item, dict) else getattr(item, attr, None))
                prompt, completion, total = token_counts(data)
            except Exception as exc:
                logger.warning("Optimizer usage unavailable (%s)", type(exc).__name__)
                continue
            if total:
                totals["prompt_tokens"] += prompt
                totals["completion_tokens"] += completion
                totals["total_tokens"] += total
                return
        if isinstance(item, dict) and "llm" in item:
            collect(item["llm"])

    collect(value)
    return totals


def _extract_response(model: Any, input_value: Any) -> Any:
    if isinstance(model, ParameterNode):
        return getattr(model, "data", model)
    if callable(model):
        output = model(input_value)
        return getattr(output, "data", output)
    return getattr(model, "data", model)


def _stub_llm(bundle: dict[str, Any], key: str) -> Any:
    """Prefer the task's offline client, falling back to a deterministic response."""
    if bundle.get(key) is not None:
        return bundle[key]
    from opto.utils.llm import DummyLLM

    return DummyLLM(lambda *args, **kwargs: '{"suggestion": {}}')


def _stub_bundle(bundle: Dict[str, Any], mode: str) -> None:
    """Replace the agent client before baseline evaluation in stub mode."""
    param = bundle.get("param")
    if mode == "stub" and hasattr(param, "llm"):
        dummy = _stub_llm(bundle, "stub_llm")
        try:
            object.__setattr__(param, "llm", dummy)
        except (AttributeError, TypeError):
            param.llm = dummy


def _guide_eval_context(guide: Any):
    """Context in which a guide is used for *evaluation*, not training.

    Guides that behave differently during evaluation (e.g. a human-feedback
    wrapper that must not ask a human, an LLM judge that caches) expose
    ``evaluation_context()``; other guides get a no-op context.
    """
    fn = getattr(guide, "evaluation_context", None)
    if callable(fn):
        try:
            return fn()
        except Exception:
            pass
    return contextlib.nullcontext()


def _score_dataset(bundle: Dict[str, Any], dataset: Dict[str, Any], dataset_name: str) -> Dict[str, Any]:
    with _guide_eval_context(bundle["guide"]):
        return _score_dataset_impl(bundle, dataset, dataset_name)


def _score_dataset_impl(bundle: Dict[str, Any], dataset: Dict[str, Any], dataset_name: str) -> Dict[str, Any]:
    guide = bundle["guide"]
    inputs = dataset.get("inputs") or []
    infos = dataset.get("infos") or dataset.get("info") or []
    n = len(inputs)
    if n == 0 or n != len(infos):
        raise ValueError(f"{dataset_name}: expected non-empty matching inputs and infos, got {n} and {len(infos)}")

    from trace_bench.checks import example_ids

    ids = example_ids(inputs, infos)
    scores: List[float] = []
    feedbacks: List[str] = []
    want_metrics = _guide_has_score_dict(guide)
    objective = bundle.get("objective_config")
    required = set(getattr(objective, "required_metrics", ()))
    if getattr(objective, "mode", None) in ("weighted", "pareto"):
        required.update(getattr(objective, "weights", {}) or {})
        required.update(getattr(objective, "pareto_metrics", ()) or ())
        if not want_metrics:
            raise ValueError(f"{dataset_name}: objective requires metric output")
    score_dicts: List[Dict[str, float]] = []
    metrics_error: Optional[str] = None
    for i in range(n):
        task_input = inputs[i]
        task_info = infos[i]
        response = _extract_response(bundle["param"], task_input)
        combined = getattr(guide, "evaluate_with_metrics", None)
        if combined is not None:
            score, feedback, sd = combined(task_input, response, task_info)
        else:
            score, feedback = guide(task_input, response, task_info)
        value = _num(score)
        if value is None:
            raise ValueError(f"{dataset_name}: expected finite numeric score at example {i}")
        scores.append(value)
        feedbacks.append(str(feedback))
        if want_metrics and metrics_error is None:
            try:
                if combined is None:
                    sd = guide.get_score_dict(task_input, response, task_info)
                if required - sd.keys():
                    raise ValueError(f"{dataset_name}: missing objective metrics {sorted(required - sd.keys())}")
                if any(_num(v) is None for v in sd.values()):
                    raise ValueError(f"{dataset_name}: non-finite metric at example {i}")
                score_dicts.append({str(k): float(v) for k, v in dict(sd).items()})
            except Exception as exc:
                if required or getattr(objective, "mode", None) in ("weighted", "pareto"):
                    raise
                metrics_error = f"{type(exc).__name__}: {exc}"

    out: Dict[str, Any] = {
        "score": sum(scores) / len(scores),
        "feedback": f"{dataset_name}: mean over {len(scores)} examples. " + " | ".join(feedbacks[:3]),
        "dataset": dataset_name,
        "n": len(scores),
        "per_example": scores,
        "example_ids": ids,
    }
    if want_metrics:
        if metrics_error is None and score_dicts:
            out["metrics"] = _mean_score_dicts(score_dicts)
            out["per_example_metrics"] = score_dicts
        else:
            out["metrics"] = None
            out["metrics_error"] = metrics_error
    return out


def _guide_has_score_dict(guide: Any) -> bool:
    """True when the guide reports several metrics (overrides get_score_dict)."""
    fn = getattr(type(guide), "get_score_dict", None)
    if fn is None:
        return False
    try:
        from opto.trainer.guide import Guide as _OptoGuide
    except Exception:
        return True
    return fn is not getattr(_OptoGuide, "get_score_dict", None)


def _mean_score_dicts(score_dicts: List[Dict[str, float]]) -> Dict[str, float]:
    keys = sorted({k for sd in score_dicts for k in sd})
    out: Dict[str, float] = {}
    for k in keys:
        vals = [sd[k] for sd in score_dicts if k in sd]
        if vals:
            out[k] = sum(vals) / len(vals)
    return out


def _evaluation_dataset(bundle: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    for name in ("validate_dataset", "validation_dataset", "train_dataset"):
        dataset = bundle.get(name)
        if not isinstance(dataset, dict):
            continue
        return name, dataset
    return "train_dataset", bundle.get("train_dataset", {})


def _evaluate_bundle(bundle: Dict[str, Any]) -> Dict[str, Any]:
    dataset_name, dataset = _evaluation_dataset(bundle)
    return _score_dataset(bundle, dataset, dataset_name)


def _train_bundle(
    bundle: Dict[str, Any],
    trainer_spec: TrainerConfig,
    params: Dict[str, Any],
    mode: str,
) -> Dict[str, Any]:
    """Train a bundle synchronously. Timeout is handled at the job level."""
    from opto import trainer as opto_trainer

    algo_name = trainer_spec.id
    algo = _resolve_algorithm(algo_name)
    runtime = _resolve_runtime_from_bundle(bundle, trainer_spec, params)
    kwargs = runtime["resolved_trainer_kwargs"]
    optimizer_kwargs = runtime["resolved_optimizer_kwargs"]
    guide_kwargs = runtime["resolved_guide_kwargs"]
    logger_kwargs = runtime["resolved_logger_kwargs"]
    optimizer = trainer_spec.optimizer
    guide = runtime["guide_obj"]
    log = runtime["logger_obj"]
    # Strip dataset payloads before saving to manifest/CSV — they are large
    # non-serializable objects that bloat the results and aren't useful there.
    # Keep this as a helper because kwargs is mutated below.
    _DATASET_KEYS = {"validate_dataset", "test_dataset", "train_dataset"}

    def _serializable_kwargs() -> Dict[str, Any]:
        return {k: v for k, v in kwargs.items() if k not in _DATASET_KEYS}

    if (
        trainer_spec.id in _BROKEN_PRIORITY_SEARCH_EXAMPLE_TRAINERS
        and not priority_search_example_trainers_supported()
    ):
        error = _priority_search_example_error(trainer_spec.id)
        return {
            "status": "failed",
            "error": error,
            "traceback": error,
            "resolved_optimizer": runtime["resolved_optimizer"],
            "resolved_guide": runtime["resolved_guide"],
            "resolved_logger": runtime["resolved_logger"],
            "resolved_trainer_kwargs": _serializable_kwargs(),
            "resolved_optimizer_kwargs": optimizer_kwargs,
            "resolved_guide_kwargs": guide_kwargs,
            "resolved_logger_kwargs": logger_kwargs,
            "trainer_kwargs": kwargs,
            "optimizer_kwargs": optimizer_kwargs,
        }

    if mode == "stub":
        dummy = _stub_llm(bundle, "stub_optimizer_llm")
        if isinstance(optimizer_kwargs, list):
            for item in optimizer_kwargs:
                item.setdefault("llm", dummy)
        elif isinstance(optimizer_kwargs, dict):
            optimizer_kwargs.setdefault("llm", dummy)

    # Note: param.llm is already stubbed before _evaluate_bundle by
    # _stub_bundle() — no additional agent patching needed here.

    # In real mode, inject a LiteLLM-backed LLM (mm_beta=False) into
    # optimizer_kwargs so Trace optimizers receive the legacy OpenAI-format
    # response (response.choices[0].message.content) they expect.
    #
    # Trace optimizers (OptoPrimeV2, PrioritySearch, etc.) use the Responses
    # API interface (mm_beta=True).  LiteLLM normalises all provider responses
    # to that format regardless of which backend the agent uses.
    if mode == "real":
        try:
            from opto.utils.llm import LiteLLM
            litellm_model = os.environ.get("TRACE_LITELLM_MODEL", "gpt-4o")
            # LiteLLM needs "gemini/<model>" prefix to call Gemini via its SDK
            if litellm_model and "/" not in litellm_model and "gemini" in litellm_model.lower():
                litellm_model = f"gemini/{litellm_model}"
            opt_llm = MeteredLLM(_make_optimizer_litellm(LiteLLM, litellm_model), UsageLedger(), "optimizer")
            if isinstance(optimizer_kwargs, list):
                for item in optimizer_kwargs:
                    item.setdefault("llm", opt_llm)
            elif isinstance(optimizer_kwargs, dict):
                optimizer_kwargs.setdefault("llm", opt_llm)
        except Exception:
            pass

    uses_trace_optimizer = getattr(algo, "USES_TRACE_OPTIMIZER", True)

    if not uses_trace_optimizer and (mode == "stub" or "mode" not in kwargs):
        # A real run may opt down to an offline trainer, never the reverse.
        kwargs["mode"] = mode

    # Keep backward-compatible DSPy stub support, but do not leak DSPy-only
    # kwargs into unrelated external trainers.
    if mode == "stub" and not uses_trace_optimizer:
        if getattr(algo, "FRAMEWORK", None) == "dspy":
            kwargs.setdefault("dspy_lm", "stub")
        # Task-provided offline proposer for reflective trainers (GEPA / optimize_anything).
        if bundle.get("stub_proposer") is not None and _accepts_kwarg(getattr(algo, "train", None), "proposer"):
            kwargs.setdefault("proposer", bundle["stub_proposer"])

    # Pass through multi-objective config from bundle if present
    objective_config = bundle.get("objective_config")
    if objective_config is not None:
        kwargs["objective_config"] = objective_config

    # Forward validate_dataset to the trainer for use as a held-out val split
    # during optimisation (e.g. MIPROv2/GEPA valset).  test_dataset is
    # intentionally NOT forwarded — it must never be seen by the optimiser.
    if bundle.get("validate_dataset") is not None:
        kwargs.setdefault("validate_dataset", bundle["validate_dataset"])

    def _call_train() -> Dict[str, Any]:
        if not uses_trace_optimizer:
            # DSPy-style trainers manage their own optimisation loop; they must
            # NOT be wrapped by opto_trainer.train() because that function tries
            # to instantiate a Trace optimizer (e.g. OptoPrimeV2) with DSPy
            # Predict objects as parameters, which fails (no .is_image attr).
            trainer_instance = algo(bundle["param"], logger=log)
            result = trainer_instance.train(
                guide=guide,
                train_dataset=bundle["train_dataset"],
                **kwargs,
            )
            # External trainers such as DSPy may keep the optimized program on
            # the trainer instance rather than mutating the original bundle param.
            bundle["param"] = getattr(trainer_instance, "param", bundle["param"])
            return result if isinstance(result, dict) else {}
        else:
            result = opto_trainer.train(
                model=bundle["param"],
                train_dataset=bundle["train_dataset"],
                algorithm=algo,
                guide=guide,
                optimizer=optimizer,
                logger=log,
                optimizer_kwargs=optimizer_kwargs,
                guide_kwargs=guide_kwargs,
                logger_kwargs=logger_kwargs,
                **kwargs,
            )
            return result if isinstance(result, dict) else {}

    serializable_kwargs = _serializable_kwargs()

    try:
        trainer_overrides = _call_train()
        status = trainer_overrides.get("status", "ok")
        if status not in ("ok", "failed", "skipped", "timeout", "budget_exceeded"):
            raise ValueError("Unknown trainer status")
        return {
            "status": status,
            "error": trainer_overrides.get("error") or trainer_overrides.get("feedback") or status,
            "resolved_optimizer": trainer_overrides.get("resolved_optimizer") or runtime["resolved_optimizer"],
            "resolved_guide": runtime["resolved_guide"],
            "resolved_logger": runtime["resolved_logger"],
            "resolved_trainer_kwargs": serializable_kwargs,
            "resolved_optimizer_kwargs": optimizer_kwargs,
            "resolved_guide_kwargs": guide_kwargs,
            "resolved_logger_kwargs": logger_kwargs,
            # Backward-compatible keys used by older tests/consumers.
            "trainer_kwargs": serializable_kwargs,
            "optimizer_kwargs": optimizer_kwargs,
        }
    except TypeError as exc:
        msg = str(exc).lower()
        if "logger" in msg and "unexpected keyword" in msg:
            try:
                logger.warning("Trainer rejected logger kwarg; retrying with Trace-Bench fallback.")
                _train_with_local_logger_fallback(
                    bundle,
                    algo,
                    optimizer,
                    guide,
                    log,
                    optimizer_kwargs,
                    guide_kwargs,
                    kwargs,
                )
                return {
                    "status": "ok",
                    "resolved_optimizer": runtime["resolved_optimizer"],
                    "resolved_guide": runtime["resolved_guide"],
                    "resolved_logger": runtime["resolved_logger"],
                    "resolved_trainer_kwargs": serializable_kwargs,
                    "resolved_optimizer_kwargs": optimizer_kwargs,
                    "resolved_guide_kwargs": guide_kwargs,
                    "resolved_logger_kwargs": logger_kwargs,
                    "trainer_kwargs": serializable_kwargs,
                    "optimizer_kwargs": optimizer_kwargs,
                }
            except Exception:
                pass
        return {
            "status": "failed",
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "resolved_optimizer": runtime["resolved_optimizer"],
            "resolved_guide": runtime["resolved_guide"],
            "resolved_logger": runtime["resolved_logger"],
            "resolved_trainer_kwargs": serializable_kwargs,
            "resolved_optimizer_kwargs": optimizer_kwargs,
            "resolved_guide_kwargs": guide_kwargs,
            "resolved_logger_kwargs": logger_kwargs,
            "trainer_kwargs": serializable_kwargs,
            "optimizer_kwargs": optimizer_kwargs,
        }
    except Exception as exc:
        return {
            "status": "failed",
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "resolved_optimizer": runtime["resolved_optimizer"],
            "resolved_guide": runtime["resolved_guide"],
            "resolved_logger": runtime["resolved_logger"],
            "resolved_trainer_kwargs": serializable_kwargs,
            "resolved_optimizer_kwargs": optimizer_kwargs,
            "resolved_guide_kwargs": guide_kwargs,
            "resolved_logger_kwargs": logger_kwargs,
            "trainer_kwargs": kwargs,
            "optimizer_kwargs": optimizer_kwargs,
        }


def _select_trainables(
    model: Any,
    include: Optional[List[str]] = None,
    exclude: Optional[List[str]] = None,
    *,
    preview: bool = False,
) -> Dict[str, Any]:
    """Freeze every trainable parameter not selected; returns what was chosen.

    Names match a node's full name (``meta_instructions:0``) or its base
    (``meta_instructions``; node names carry a global counter). ``include``
    keeps only the matching parameters trainable; ``exclude`` freezes the
    matching ones. Unknown names, or a selection leaving nothing trainable,
    raise ``ValueError`` so a typo cannot silently run the full search.
    Parameters that were already frozen stay frozen. A preview returns the
    stable labels for setup without mutating the model.
    """
    include = [str(x) for x in (include or [])]
    exclude = [str(x) for x in (exclude or [])]
    if not include and not exclude:
        return {}
    if isinstance(model, ParameterNode):
        params = [model]
    elif hasattr(model, "parameters") and callable(model.parameters):
        params = list(model.parameters())
    else:
        raise ValueError(f"trainable_params/frozen_params not supported for {type(model).__name__}")
    trainable = [p for p in params if getattr(p, "trainable", False)]
    from trace_bench.hitl_loop import _GENERATED_CODE, parameter_names

    names = {id(p): str(getattr(p, "name", "") or "") for p in trainable}
    labels = dict(zip(map(id, trainable), parameter_names(trainable)))

    def match(p: Any, wanted: List[str]) -> bool:
        """Accept explicit Trace names and stable session labels."""
        name = names[id(p)]
        base = name.split(":", 1)[0]
        return (name in wanted or labels[id(p)] in wanted
                or (_GENERATED_CODE.fullmatch(base) is not None and base in wanted
                    and sum(n.split(":", 1)[0] == base for n in names.values()) == 1))

    for label, wanted in (("trainable_params", include), ("frozen_params", exclude)):
        unknown = [w for w in wanted if not any(match(p, [w]) for p in trainable)]
        if unknown:
            raise ValueError(f"{label}: unknown parameter(s) {unknown}; trainable: {sorted(names.values())}")
    keep = [p for p in trainable if (not include or match(p, include)) and not match(p, exclude)]
    if not keep:
        raise ValueError("trainable_params/frozen_params leave no trainable parameter")
    # Identity, not ``in``: Trace nodes overload ``==`` (two nodes holding 0.0
    # compare equal), so list membership would freeze nothing.
    keep_ids = {id(p) for p in keep}
    if preview:
        return {"trainable": [labels[id(p)] for p in keep]}
    for p in trainable:
        if id(p) not in keep_ids:
            p.trainable = False
    return {
        "trainable": sorted(names[id(p)] for p in keep),
        "frozen": sorted(names[id(p)] for p in trainable if id(p) not in keep_ids),
    }


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())


def _apply_guide_wrappers(bundle: Dict[str, Any], params: Dict[str, Any], job_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Wrap ``bundle["guide"]`` as the job's params ask; returns what was applied.

    * ``feedback_template``: a preset name or a template string, rendered by
      :class:`trace_bench.feedback.FeedbackTemplateGuide` (score untouched);
    * ``human_feedback``: ``{policy, k, patience, threshold, merge, replay,
      match, reuse}``. Human feedback is replayed from a recorded decision log
      (``replay``: JSONL path), so a human-assisted session can be re-run
      over seeds and trainers like any automatic job. Requests and answers
      are logged in ``<job>/artifacts/decisions.jsonl``.
    """
    applied: Dict[str, Any] = {}
    template = (params or {}).get("feedback_template")
    if template:
        from trace_bench.feedback import FeedbackTemplateGuide

        bundle["guide"] = FeedbackTemplateGuide(bundle["guide"], str(template))
        applied["feedback_template"] = str(template)
    hf = (params or {}).get("human_feedback")
    if hf:
        from trace_bench.hitl import DecisionLog, HumanFeedbackGuide, HumanGate, ReplayResponder, replay_policy

        policy = replay_policy(hf)
        replay = hf["replay"]
        responder = ReplayResponder(DecisionLog.read(replay), kind="feedback", match=hf.get("match"),
                                    reuse=bool(hf.get("reuse", False)))
        log_path = (Path(job_dir) / "artifacts" / "decisions.jsonl") if job_dir else None
        gate = HumanGate(responder=responder, log=DecisionLog(log_path))
        bundle["guide"] = HumanFeedbackGuide(bundle["guide"], gate, policy,
                                             calls_per_step=int(hf.get("calls_per_step", 1)),
                                             merge=str(hf.get("merge", "append")))
        applied["human_feedback"] = {"policy": policy.mode, "k": policy.k, "replay": str(replay),
                                     "match": hf.get("match"), "reuse": bool(hf.get("reuse", False))}
    return applied


def _apply_trainable_selection(bundle: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    return _select_trainables(
        bundle["param"],
        include=(params or {}).get("trainable_params"),
        exclude=(params or {}).get("frozen_params"),
    )


def _has_trainables(model: Any) -> bool:
    if isinstance(model, ParameterNode):
        return bool(getattr(model, "trainable", True))
    # DSPy modules use named_predictors() instead of ParameterNode.trainable.
    # They are always considered trainable if they have at least one predictor.
    if hasattr(model, "named_predictors") and callable(model.named_predictors):
        try:
            return len(list(model.named_predictors())) > 0
        except Exception:
            return True
    if hasattr(model, "parameters"):
        try:
            params = model.parameters()
            return any(getattr(p, "trainable", False) for p in params)
        except Exception:
            return True
    return True


def _component_identity(component: Any) -> Any:
    if component is None:
        return None
    if isinstance(component, str):
        return component
    if isinstance(component, type):
        return f"{component.__module__}.{component.__name__}"
    return f"{component.__class__.__module__}.{component.__class__.__name__}"


def _default_optimizer_name(model: Any) -> str:
    return "OPROv2" if isinstance(model, ParameterNode) else "OptoPrimeV2"


def _priority_search_example_error(trainer_id: str) -> str:
    return (
        f"Trainer '{trainer_id}' requires the OpenTrace positional-args fix in "
        "opto/features/priority_search/search_template.py. "
        "Update OpenTrace or use a different trainer."
    )


def _build_logger(logger_obj: Any, logger_kwargs: Dict[str, Any]) -> Tuple[Any, Any]:
    normalized = str(logger_obj or "").strip()
    if not normalized:
        normalized = "ConsoleLogger"
        logger_obj = normalized

    if normalized.lower() in _NONE_LOGGER_ALIASES:
        return NullLogger(**logger_kwargs), "trace_bench.null_logger.NullLogger"

    if not isinstance(logger_obj, str):
        return logger_obj, _component_identity(logger_obj)

    try:
        loggers_module = importlib.import_module("opto.trainer.loggers")
        logger_class = getattr(loggers_module, logger_obj)
    except Exception as exc:
        logger.warning("Unknown logger '%s'; falling back to ConsoleLogger. (%s)", logger_obj, exc)
        try:
            loggers_module = importlib.import_module("opto.trainer.loggers")
            logger_class = getattr(loggers_module, "ConsoleLogger")
        except Exception:
            return NullLogger(), "trace_bench.null_logger.NullLogger"
        logger_obj = "ConsoleLogger"

    try:
        return logger_class(**logger_kwargs), _component_identity(logger_class)
    except Exception as exc:
        logger.warning(
            "Failed to initialize logger '%s'; falling back to ConsoleLogger. (%s)",
            logger_obj,
            exc,
        )
        try:
            console_class = getattr(importlib.import_module("opto.trainer.loggers"), "ConsoleLogger")
            return console_class(**logger_kwargs), _component_identity(console_class)
        except Exception:
            return NullLogger(), "trace_bench.null_logger.NullLogger"


def _train_with_local_logger_fallback(
    bundle: Dict[str, Any],
    algorithm: Any,
    optimizer: Any,
    guide: Any,
    logger_obj: Any,
    optimizer_kwargs: Dict[str, Any] | List[Dict[str, Any]],
    guide_kwargs: Dict[str, Any],
    trainer_kwargs: Dict[str, Any],
) -> Any:
    train_mod = importlib.import_module("opto.trainer.train")
    trainer_class = train_mod.load_trainer_class(algorithm)

    model = bundle["param"]
    if optimizer is None:
        optimizer = _default_optimizer_name(model)

    if isinstance(optimizer_kwargs, list):
        optimizer_obj = [train_mod.load_optimizer(optimizer, model, **item) for item in optimizer_kwargs]
    else:
        optimizer_obj = train_mod.load_optimizer(optimizer, model, **optimizer_kwargs)
    guide_obj = train_mod.load_guide(guide, **guide_kwargs)

    algo = trainer_class(model, optimizer_obj)
    try:
        setattr(algo, "logger", logger_obj)
    except Exception:
        pass
    return algo.train(
        guide=guide_obj,
        train_dataset=bundle["train_dataset"],
        **trainer_kwargs,
    )


def _resolve_runtime_from_bundle(
    bundle: Dict[str, Any],
    trainer_spec: TrainerConfig,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    resolved_trainer_kwargs = resolve_trainer_kwargs(params, trainer_spec.id)
    resolved_optimizer_kwargs = merge_kwargs(bundle.get("optimizer_kwargs", {}), trainer_spec.optimizer_kwargs or {})
    resolved_guide_kwargs = merge_kwargs(bundle.get("guide_kwargs"), trainer_spec.guide_kwargs or {})
    resolved_logger_kwargs = merge_kwargs(bundle.get("logger_kwargs"), trainer_spec.logger_kwargs or {})

    guide_obj = trainer_spec.guide or bundle["guide"]
    raw_logger_obj = trainer_spec.logger or "ConsoleLogger"
    logger_obj, resolved_logger = _build_logger(raw_logger_obj, resolved_logger_kwargs)
    optimizer_name = trainer_spec.optimizer or _default_optimizer_name(bundle["param"])

    return {
        "resolved_optimizer": _component_identity(optimizer_name),
        "resolved_guide": _component_identity(guide_obj),
        "resolved_logger": resolved_logger,
        "resolved_trainer_kwargs": resolved_trainer_kwargs,
        "resolved_optimizer_kwargs": resolved_optimizer_kwargs,
        "resolved_guide_kwargs": resolved_guide_kwargs,
        "resolved_logger_kwargs": resolved_logger_kwargs,
        "guide_obj": guide_obj,
        "logger_obj": logger_obj,
    }


def _resolve_runtime_without_bundle(job: JobSpec) -> Dict[str, Any]:
    raw_logger = job.trainer.logger or "ConsoleLogger"
    resolved_logger = (
        "trace_bench.null_logger.NullLogger"
        if isinstance(raw_logger, str) and raw_logger.strip().lower() in _NONE_LOGGER_ALIASES
        else _component_identity(raw_logger)
    )
    return {
        "resolved_optimizer": _component_identity(job.trainer.optimizer),
        "resolved_guide": _component_identity(job.trainer.guide),
        "resolved_logger": resolved_logger,
        "resolved_trainer_kwargs": resolve_trainer_kwargs(job.params, job.trainer_id),
        "resolved_optimizer_kwargs": dict(job.trainer.optimizer_kwargs or {}),
        "resolved_guide_kwargs": merge_kwargs({}, job.trainer.guide_kwargs),
        "resolved_logger_kwargs": merge_kwargs({}, job.trainer.logger_kwargs),
    }


# ---------------------------------------------------------------------------
# Subprocess-based job execution (for hard timeout)
# ---------------------------------------------------------------------------

def _trainer_config_to_dict(tc: TrainerConfig) -> Dict[str, Any]:
    """Serialize TrainerConfig to a pickle/JSON-safe dict."""
    return {
        "id": tc.id,
        **({"seeds": tc.seeds} if tc.seeds is not None else {}),
        "params_variants": [dict(p) for p in tc.params_variants],
        "optimizer": tc.optimizer,
        "optimizer_kwargs": dict(tc.optimizer_kwargs or {}),
        "guide": tc.guide,
        "guide_kwargs": dict(tc.guide_kwargs or {}),
        "logger": tc.logger,
        "logger_kwargs": dict(tc.logger_kwargs or {}),
    }


def _trainer_config_from_dict(d: Dict[str, Any]) -> TrainerConfig:
    """Reconstruct TrainerConfig from dict in subprocess."""
    return TrainerConfig(
        id=d["id"],
        params_variants=d.get("params_variants", [{}]),
        seeds=d.get("seeds"),
        optimizer=d.get("optimizer"),
        optimizer_kwargs=d.get("optimizer_kwargs", {}),
        guide=d.get("guide"),
        guide_kwargs=d.get("guide_kwargs", {}),
        logger=d.get("logger"),
        logger_kwargs=d.get("logger_kwargs", {}),
    )


def _train_and_evaluate(
    bundle: Dict[str, Any], trainer: TrainerConfig, params: Dict[str, Any], mode: str,
) -> Dict[str, Any]:
    """Keep the DSPy offline client active across all scoring and compilation."""
    if mode == "stub" and trainer.id == "DSPyTrainer":
        from trace_bench.trainers.dspy_trainer import _make_stub_lm

        lm = params.get("dspy_lm")
        if lm is None or (isinstance(lm, str) and lm.lower() == "stub"):
            lm = _make_stub_lm()
        import dspy

        with dspy.settings.context(lm=lm):
            return _train_and_evaluate_impl(bundle, trainer, {**params, "dspy_lm": lm}, mode)
    return _train_and_evaluate_impl(bundle, trainer, params, mode)


def _train_and_evaluate_impl(
    bundle: dict[str, Any], trainer: TrainerConfig, params: dict[str, Any], mode: str,
) -> dict[str, Any]:
    """Run the same selection and held-out evaluation in either execution path."""
    initial_model = bundle["param"]
    initial_state = _snapshot_model_state(initial_model)
    initial = _evaluate_bundle(bundle)
    trained = _train_bundle(bundle, trainer, params, mode)
    result = {k: v for k, v in trained.items() if k.startswith("resolved_")}
    result.update(status=trained.get("status", "ok"), initial_state=initial_state,
                  score_val_initial=initial["score"], evaluation_split=initial["dataset"])
    result["evaluator"] = bundle.get("metadata", {}).get("evaluator")
    result.update(_extract_token_usage(result.get("resolved_optimizer_kwargs")))
    if result["status"] != "ok":
        result["feedback"] = f"training_error: {trained.get('error', result['status'])}"
        return result

    final = _evaluate_bundle(bundle)
    final_state = _snapshot_model_state(bundle["param"])
    best, score, selection = _choose_best(bundle, initial, final, initial_state, final_state)
    test = None
    if bundle.get("test_dataset") is not None:
        if best is initial_state:
            bundle["param"] = initial_model
            entries = [best["parameter"]] if "parameter" in best else best.get("parameters", [])
            expected = sum("value" in entry for entry in entries)
            if _apply_model_state(initial_model, best) != expected:
                raise ValueError("Could not restore all parameters of the selected state")
        test = _score_dataset(bundle, bundle["test_dataset"], "test_dataset")
    evaluation = _evaluation_record(initial, final, test, selection)
    evaluation["checks"] = _job_checks(bundle, initial_state, best)
    result.update(final_state=final_state, best_state=best, score_val=score,
                  score_val_final=final["score"], score_test=test["score"] if test else None,
                  feedback=final.get("feedback"), evaluation=evaluation)
    return result


def _subprocess_job_target(
    task_id: str,
    tasks_root: str,
    trainer_dict: Dict[str, Any],
    params: Dict[str, Any],
    mode: str,
    eval_kwargs: Dict[str, Any],
    result_file: str,
    stdout_log: Optional[str] = None,
    llm_cfg: Optional[Dict[str, Any]] = None,
) -> None:
    """Run a full job in a child process: load bundle -> eval -> train -> eval.

    Writes a JSON payload to result_file atomically and appends process output
    to stdout_log so the UI can inspect progress after the fact.
    """
    import time as _time

    def _write_atomic(path: str, payload_value: Dict[str, Any]) -> None:
        from trace_bench.artifacts import sanitize_for_json

        target = Path(path)
        tmp = target.with_suffix(target.suffix + ".tmp")
        data = json.dumps(sanitize_for_json(payload_value), ensure_ascii=False)
        with tmp.open("w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)

    start = _time.time()
    os.environ["TRACE_BENCH_MODE"] = str(mode)

    # Re-apply LLM config in the spawned subprocess (spawn context does not
    # inherit in-memory dspy.settings state from the parent process).
    if llm_cfg:
        _apply_llm_config(llm_cfg, mode=mode)

    payload: Dict[str, Any] = {
        "status": "failed",
        "score_val_initial": None,
        "score_val_final": None,
        "score_val": None,
        "score_test": None,
        "feedback": None,
        "resolved_optimizer": None,
        "resolved_guide": None,
        "resolved_logger": None,
        "resolved_trainer_kwargs": {},
        "resolved_optimizer_kwargs": {},
        "resolved_guide_kwargs": {},
        "resolved_logger_kwargs": {},
        "initial_state": {},
        "final_state": {},
        "best_state": {},
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "elapsed": 0.0,
    }

    if stdout_log is None:
        stdout_log = str(Path(result_file).with_name("stdout.log"))

    Path(stdout_log).parent.mkdir(parents=True, exist_ok=True)
    with open(stdout_log, "a", encoding="utf-8", errors="ignore") as logf, redirect_stdout(logf), redirect_stderr(logf):
        try:
            trainer_spec = _trainer_config_from_dict(trainer_dict)
            bundle = load_task_bundle(task_id, tasks_root, eval_kwargs=eval_kwargs)
            # Provide job-scoped paths to context-aware guides.
            job_dir = Path(stdout_log).parent
            try:
                guide_obj = bundle.get("guide")
                if guide_obj is not None and hasattr(guide_obj, "set_trace_bench_context"):
                    guide_obj.set_trace_bench_context(
                        run_id="",
                        job_id=str(job_dir.name),
                        task_id=str(task_id),
                        suite=str(task_id.split(":", 1)[0] if ":" in task_id else ""),
                        mode=str(mode),
                        job_dir=str(job_dir),
                        artifacts_dir=str(job_dir / "artifacts"),
                        tb_dir=str(job_dir / "tb"),
                        runs_dir=str(job_dir.parent.parent if job_dir.parent.name == "jobs" else job_dir.parent),
                    )
            except Exception:
                pass

            _stub_bundle(bundle, mode)
            wrapper_error, guide_wrappers = None, {}
            try:
                guide_wrappers = _apply_guide_wrappers(bundle, params, job_dir)
            except (ValueError, TypeError, OSError) as exc:
                wrapper_error = f"guide_wrapper_error: {exc}"
            runtime = _resolve_runtime_from_bundle(bundle, trainer_spec, params)
            payload.update(
                {
                    "resolved_optimizer": runtime["resolved_optimizer"],
                    "resolved_guide": runtime["resolved_guide"],
                    "resolved_logger": runtime["resolved_logger"],
                    "resolved_trainer_kwargs": runtime["resolved_trainer_kwargs"],
                    "resolved_optimizer_kwargs": runtime["resolved_optimizer_kwargs"],
                    "resolved_guide_kwargs": runtime["resolved_guide_kwargs"],
                    "resolved_logger_kwargs": runtime["resolved_logger_kwargs"],
                }
            )

            try:
                payload["trainable_selection"] = _apply_trainable_selection(bundle, params)
                if guide_wrappers:
                    payload["trainable_selection"] = {**payload["trainable_selection"], "guide_wrappers": guide_wrappers}
                selection_error = None
            except ValueError as exc:
                selection_error = str(exc)
            if selection_error or wrapper_error:
                payload["status"] = "failed"
                payload["feedback"] = wrapper_error or f"trainable_selection_error: {selection_error}"
            elif not _has_trainables(bundle["param"]):
                payload["status"] = "failed"
                payload["feedback"] = "no_trainable_parameters"
            else:
                payload.update(_train_and_evaluate(bundle, trainer_spec, params, mode))

        except NotImplementedError as exc:
            payload["status"] = "skipped"
            payload["feedback"] = str(exc)
        except Exception as exc:
            payload["status"] = "failed"
            payload["feedback"] = f"subprocess_error: {exc}\n{traceback.format_exc()}"

        payload["elapsed"] = _time.time() - start
        _write_atomic(result_file, payload)


def _build_files_index(run_artifacts: RunArtifacts, manifest_jobs: List[Dict[str, Any]]) -> Dict[str, Any]:
    jobs_index: List[Dict[str, Any]] = []
    for job in manifest_jobs:
        job_id = str(job.get("job_id") or "")
        if not job_id:
            continue
        job_dir = run_artifacts.jobs_dir / job_id
        jobs_index.append({
            "job_id": job_id,
            "task_id": job.get("task_id"),
            "suite": job.get("suite"),
            "trainer_id": job.get("trainer_id"),
            "files": {
                "job_meta": str(job_dir / "job_meta.json"),
                "results_json": str(job_dir / "results.json"),
                "events_jsonl": str(job_dir / "events.jsonl"),
                "stdout_log": str(job_dir / "stdout.log"),
                "tb_dir": str(job_dir / "tb"),
                "initial_state_yaml": str(job_dir / "artifacts" / "initial_state.yaml"),
                "best_state_yaml": str(job_dir / "artifacts" / "best_state.yaml"),
                "final_state_yaml": str(job_dir / "artifacts" / "final_state.yaml"),
                "initial_state_json": str(job_dir / "artifacts" / "initial_state.json"),
                "best_state_json": str(job_dir / "artifacts" / "best_state.json"),
                "final_state_json": str(job_dir / "artifacts" / "final_state.json"),
                "state_history_jsonl": str(job_dir / "artifacts" / "state_history.jsonl"),
            },
        })
    return {
        "run_dir": str(run_artifacts.run_dir),
        "canonical_files": {
            "config_snapshot": str(run_artifacts.config_snapshot),
            "env_json": str(run_artifacts.env_json),
            "git_json": str(run_artifacts.git_json),
            "manifest_json": str(run_artifacts.manifest_json),
            "results_csv": str(run_artifacts.results_csv),
            "summary_json": str(run_artifacts.summary_json),
            "leaderboard_csv": str(run_artifacts.leaderboard_csv),
        },
        "notes": {
            "token_scope": _token_scope_note(),
            "execution_agent_tokens": "not captured unless the optimized code/agent explicitly logs them",
            "state_history_scope": "initial/best/final snapshots are persisted; full per-iteration state requires trainer/optimizer callbacks",
        },
        "jobs": jobs_index,
    }


# ---------------------------------------------------------------------------
# BenchRunner
# ---------------------------------------------------------------------------

def effective_task(task: TaskConfig, trainer_id: str) -> TaskConfig:
    """Apply the trainer framework consistently in validation and execution."""
    framework = getattr(_resolve_algorithm(trainer_id), "FRAMEWORK", None)
    if framework and "framework" not in task.eval_kwargs:
        return replace(task, eval_kwargs={**task.eval_kwargs, "framework": framework})
    return task


def _digest(path: Path) -> str:
    """Fingerprint a local input or completed output without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_record(path: Path) -> Dict[str, Any]:
    """A missing or partial write cannot certify a completed attempt."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def _result_files(job_dir: Path) -> List[Path]:
    """List mandatory outputs of a completed benchmark job."""
    return [job_dir / "results.json", job_dir / "artifacts/evaluation.json",
            *(job_dir / "artifacts" / f"{stage}_state.{fmt}"
              for stage in ("initial", "best", "final") for fmt in ("json", "yaml"))]


def _output_digest(job_dir: Path) -> str:
    """Bind the completion marker to one coherent set of files."""
    return _stable_hash({p.name: _digest(p) for p in _result_files(job_dir)}, 64)


class BenchRunner:
    def __init__(
        self,
        config: RunConfig,
        tasks_root: str | Path = DEFAULT_TASKS_ROOT,
        job_timeout: Optional[float] = None,
    ):
        self.config = config
        self.tasks_root = Path(tasks_root)
        self.config.tasks = expand_special_tasks(self.config.tasks, self.tasks_root)
        self.job_timeout = job_timeout
        random.seed(self.config.seeds[0] if self.config.seeds else 123)
        self.artifacts: Optional[RunArtifacts] = None
        self._bundle_cache: Dict[str, Dict[str, Any]] = {}
        self._bundle_claim_lock = threading.Lock()
        self._csv_lock = threading.Lock()
        self._identities: Dict[str, str] = {}
        self._reusable: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
        self._excluded: Dict[str, str] = {}

    def _bundle_cache_key(self, task: TaskConfig) -> str:
        eval_sig = json.dumps(task.eval_kwargs or {}, sort_keys=True)
        return f"{task.id}|{eval_sig}"

    def _get_bundle(self, task: TaskConfig) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
        key = self._bundle_cache_key(task)
        if key in self._bundle_cache:
            cached = self._bundle_cache[key]
            return cached["status"], cached.get("bundle"), cached.get("error")
        try:
            bundle = load_task_bundle(task.id, self.tasks_root, eval_kwargs=task.eval_kwargs)
            entry = {"status": "ok", "bundle": bundle, "error": None}
        except NotImplementedError as exc:
            entry = {"status": "skipped", "bundle": None, "error": str(exc)}
        except Exception as exc:
            entry = {"status": "failed", "bundle": None, "error": f"task_load_error: {exc}"}
        # Some tasks carry job-local state (parameters, mode and output paths).
        if entry["bundle"] is None or entry["bundle"].get("cache_bundle", True):
            self._bundle_cache[key] = entry
        return entry["status"], entry.get("bundle"), entry.get("error")

    def _get_job_bundle(self, task: TaskConfig) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
        """Bundle for *executing* one job: never shared with another job.

        Training mutates the bundle (parameters, DSPy programs replacing
        ``bundle["param"]``, stateful guides/environments). The cached bundle is
        handed to the first job only; later jobs on the same task get a fresh
        load, so every job starts from the task's initial state and parallel
        workers never share mutable objects.
        """
        status, bundle, error = self._get_bundle(task)
        if status != "ok" or bundle is None or not bundle.get("cache_bundle", True):
            return status, bundle, error
        key = self._bundle_cache_key(task)
        with self._bundle_claim_lock:
            entry = self._bundle_cache[key]
            if not entry.get("claimed"):
                entry["claimed"] = True
                return status, bundle, error
        try:
            return "ok", load_task_bundle(task.id, self.tasks_root, eval_kwargs=task.eval_kwargs), None
        except NotImplementedError as exc:
            return "skipped", None, str(exc)
        except Exception as exc:
            return "failed", None, f"task_load_error: {exc}"

    # ------------------------------------------------------------------
    # Resume: check existing job status and decide whether to skip
    # ------------------------------------------------------------------

    def _prepare_resume(self, jobs: List[JobSpec], mode: str) -> None:
        """Check job identity and completion before replacing run-level provenance."""
        assert self.artifacts is not None
        self._reusable.clear()
        self._excluded.clear()
        llm = self.config.llm
        inputs: Dict[Path, str] = {}
        context = {
            "version": 1, "mode": self.config.mode, "llm": llm, "git": _git_info().get("commit"),
            "source": _stable_hash({str(p.relative_to(Path(__file__).parent)): _digest(p)
                                    for p in Path(__file__).parent.rglob("*.py")}, 64),
            "tasks_root": str(self.tasks_root.resolve()),
            "model": llm.get("model") or os.getenv("TRACE_LITELLM_MODEL", ""),
            "base": llm.get("base_url") or llm.get("api_base") or _current_llm_meta()["llm_base_url"],
        }
        for job in jobs:
            files = {}
            feedback = job.params.get("human_feedback") or {}
            paths = [job.task.eval_kwargs.get(k) for k in ("input_csv", "promptfoo_config")]
            if isinstance(feedback, dict):
                paths.append(feedback.get("replay"))
            if job.suite == "hf":
                paths.extend((Path(__file__).resolve().parents[1] / "benchmarks/hf_qa").glob("*.py"))
            if job.suite == "llm4ad":
                paths.append(self.tasks_root / job.task_id.split(":")[-1] / "__init__.py")
            for item in paths:
                if isinstance(item, (str, Path)) and item:
                    path = Path(item).resolve()
                    if path not in inputs:
                        inputs[path] = _digest(path) if path.is_file() else "missing"
                    files[str(path)] = inputs[path]
            identity = _stable_hash({**context, "job": job.job_id, "files": files,
                                     "trainer": _trainer_resolution(job.trainer_id)["resolved"]}, 64)
            self._identities[job.job_id] = identity
            if mode == "none":
                continue
            folder = self.artifacts.jobs_dir / job.job_id
            if folder.is_symlink():
                raise ValueError("Invalid job artifact path")
            meta = _read_record(folder / "job_meta.json")
            if meta.get("identity") not in (None, identity):
                raise ValueError(f"incompatible job identity for {job.job_id}. Use a new run ID or --force.")
            row = _read_record(folder / "results.json")
            status = meta.get("status", row.get("status"))
            if status == "ok" and meta.get("identity") == identity and row.get("status") == "ok":
                try:
                    valid = (row.get("job_id") == meta.get("job_id") == job.job_id
                             and _num(row.get("score_val")) is not None
                             and meta.get("output_digest") == _output_digest(folder))
                except OSError:
                    valid = False
                if valid:
                    self._reusable[job.job_id] = row, {**meta, "status": "reused"}
                    continue
            if mode == "failed" and status not in ("failed", "timeout"):
                self._excluded[job.job_id] = "incomplete_result" if status == "ok" else "not_previously_failed"

    # ------------------------------------------------------------------
    # Main run loop (supports parallel via max_workers)
    # ------------------------------------------------------------------

    def run(self, force: bool = False) -> RunSummary:
        if self.config.mode not in {"stub", "real"}:
            raise ValueError("Run mode must be stub or real")
        llm = self.config.llm or {}
        if (self.config.mode == "real" and any(t.id.startswith("dea:") for t in self.config.tasks)
                and str(llm.get("provider", "")).lower() == "openrouter"
                and os.getenv("OPENAI_API_KEY")
                and os.getenv("OPENAI_API_KEY") != os.getenv(llm.get("api_key_env") or "OPENROUTER_API_KEY")):
            raise ValueError("Unset OPENAI_API_KEY in the OpenRouter process to avoid mixing credentials.")
        if self.job_timeout is not None:
            self.config.job_timeout = self.job_timeout
        jobs = expand_matrix(self.config)
        snapshot = self.config.snapshot()
        reject_inline_credentials(snapshot)
        config_hash = _stable_hash({k: v for k, v in snapshot.items() if k != "run_id"}, 64)
        run_id = self.config.run_id if self.config.run_id is not None else compute_run_id(snapshot)
        self.artifacts = init_run_dir(self.config.runs_dir, run_id, exclusive=self.config.run_id is None)
        run_id = self.artifacts.run_dir.name
        self._prepare_resume(jobs, "none" if force else self.config.resume)
        self.config.run_id = run_id
        snapshot = self.config.snapshot()
        write_csv(self.artifacts.results_csv, RESULT_COLUMNS,
                  [build_results_csv_row(row) for row, _ in self._reusable.values()])
        _apply_llm_config(self.config.llm, mode=self.config.mode)
        write_config_snapshot(self.artifacts.config_snapshot, snapshot)
        write_env_json(self.artifacts.env_json)
        write_git_json(self.artifacts.git_json)

        mlflow_ctx = log_run_start(self.artifacts.run_dir, snapshot)
        try:
            return self._execute_jobs(jobs, run_id, config_hash, mlflow_ctx)
        except BaseException:
            log_run_end(mlflow_ctx, None)
            raise

    def _execute_jobs(
        self, jobs: list[JobSpec], run_id: str, config_hash: str, mlflow_ctx: MLflowRunContext | None,
    ) -> RunSummary:
        """Execute the prepared matrix and finalize the canonical run artifacts."""
        assert self.artifacts is not None
        max_workers = self.config.max_workers
        effective_timeout = self.config.job_timeout

        results: List[Dict[str, Any]] = []
        manifest_jobs: List[Dict[str, Any]] = []
        failed_flag = threading.Event()

        if max_workers == 1:
            # Sequential path (simple, no thread overhead)
            for job in jobs:
                if self.config.fail_fast and failed_flag.is_set():
                    break
                if job.job_id in self._excluded:
                    continue
                if job.job_id in self._reusable:
                    row, manifest_job = self._reusable[job.job_id]
                else:
                    row, manifest_job = self._run_job(job, timeout=effective_timeout)
                results.append(row)
                manifest_jobs.append(manifest_job)
                log_job_result(mlflow_ctx, manifest_job, row)
                if row.get("status") not in {"ok", "skipped"}:
                    failed_flag.set()
        else:
            # Parallel path using ThreadPoolExecutor.
            # Note: We use threads rather than processes because each job's
            # main cost is I/O-bound (LLM API calls). Threads share memory
            # (bundle cache, CSV lock) without serialization overhead.
            # Process-based parallelism is possible but not required.
            results_lock = threading.Lock()

            def _execute_job(j: JobSpec) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
                if self.config.fail_fast and failed_flag.is_set():
                    return None

                if j.job_id in self._excluded:
                    return None
                if j.job_id in self._reusable:
                    return self._reusable[j.job_id]

                row, manifest_job = self._run_job(j, timeout=effective_timeout)
                if row.get("status") not in {"ok", "skipped"}:
                    failed_flag.set()
                return row, manifest_job

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_job: Dict[Future, JobSpec] = {}
                for job in jobs:
                    if self.config.fail_fast and failed_flag.is_set():
                        break
                    f = executor.submit(_execute_job, job)
                    future_to_job[f] = job

                for future in as_completed(future_to_job):
                    result = future.result()
                    if result is not None:
                        row, manifest_job = result
                        with results_lock:
                            results.append(row)
                            manifest_jobs.append(manifest_job)
                        log_job_result(mlflow_ctx, manifest_job, row)

        # Fill unexecuted jobs (fail_fast stopped, or other reasons)
        recorded_job_ids = {entry["job_id"] for entry in manifest_jobs}
        for job in jobs:
            if job.job_id in recorded_job_ids:
                continue
            runtime = _resolve_runtime_without_bundle(job)
            manifest_jobs.append(
                {
                    "job_id": job.job_id,
                    "task_id": job.task_id,
                    "suite": job.suite,
                    "trainer_id": job.trainer_id,
                    "seed": job.seed,
                    "raw_params": dict(job.params),
                    "resolved_optimizer": runtime.get("resolved_optimizer"),
                    "resolved_guide": runtime.get("resolved_guide"),
                    "resolved_logger": runtime.get("resolved_logger"),
                    "resolved_trainer_kwargs": runtime.get("resolved_trainer_kwargs", {}),
                    "resolved_optimizer_kwargs": runtime.get("resolved_optimizer_kwargs", {}),
                    "resolved_guide_kwargs": runtime.get("resolved_guide_kwargs", {}),
                    "resolved_logger_kwargs": runtime.get("resolved_logger_kwargs", {}),
                    "eval_kwargs": dict(job.task.eval_kwargs or {}),
                    "status": "not_executed",
                    "skip_reason": self._excluded.get(job.job_id, "fail_fast_stopped"),
                }
            )

        order = {job.job_id: i for i, job in enumerate(jobs)}
        results.sort(key=lambda r: order[r["job_id"]])
        manifest_jobs.sort(key=lambda r: order[r["job_id"]])
        manifest = {
            "config_hash": config_hash,
            "run_id": run_id,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "jobs": manifest_jobs,
            "tags": list(self.config.tags),
        }
        write_manifest(self.artifacts.manifest_json, manifest)

        summary_payload = summarize_results(results)
        summary_payload["run_id"] = run_id
        summary_payload["tags"] = list(self.config.tags)
        summary_payload["token_scope"] = _token_scope_note()
        write_summary(self.artifacts.summary_json, summary_payload)

        write_csv(self.artifacts.results_csv, RESULT_COLUMNS, [build_results_csv_row(r) for r in results])
        write_csv(self.artifacts.leaderboard_csv, LEADERBOARD_COLUMNS, build_leaderboard_rows(results))
        write_csv(self.artifacts.run_dir / "aggregate.csv", AGGREGATE_COLUMNS, aggregate_results(results))

        write_files_index(self.artifacts.files_index_json, _build_files_index(self.artifacts, manifest_jobs))

        log_run_end(mlflow_ctx, summary_payload)
        return RunSummary(run_id=run_id, results=results)

    @staticmethod
    def _inject_tb_logdir(job: JobSpec, job_artifacts: JobArtifacts) -> JobSpec:
        """Inject TensorBoard logdir into trainer logger_kwargs.

        Returns a new JobSpec with a *copied* TrainerConfig so the original
        (potentially shared across jobs) is not mutated.
        """
        logger_name = str(job.trainer.logger or "").lower()
        if "tensorboard" not in logger_name:
            return job

        from dataclasses import replace as dc_replace
        new_logger_kwargs = dict(job.trainer.logger_kwargs or {})
        new_logger_kwargs["logdir"] = str(job_artifacts.tb_dir)
        new_trainer = dc_replace(job.trainer, logger_kwargs=new_logger_kwargs)
        return dc_replace(job, trainer=new_trainer)

    def _run_job(self, job: JobSpec, timeout: Optional[float] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        assert self.artifacts is not None
        job_artifacts = init_job_dir(self.artifacts, job.job_id)

        # Inject TensorBoard logdir into trainer logger_kwargs (copy to avoid
        # mutating shared TrainerConfig across jobs).
        job = self._inject_tb_logdir(job, job_artifacts)

        framework = job.task.eval_kwargs.get("framework")
        job = replace(job, task=effective_task(job.task, job.trainer_id))
        resolution = _trainer_resolution(job.trainer_id)
        # Keep previous attempts for diagnosis without exposing stale state as current.
        if job_artifacts.job_meta.exists() or job_artifacts.results_json.exists() or any(job_artifacts.artifacts_dir.iterdir()):
            archive = job_artifacts.job_dir / f"attempt-{uuid.uuid4().hex}"
            archive.mkdir()
            for previous in (job_artifacts.job_meta, job_artifacts.results_json, job_artifacts.artifacts_dir,
                             job_artifacts.stdout_log, job_artifacts.tb_dir):
                if previous.exists():
                    previous.rename(archive / previous.name)
            job_artifacts = init_job_dir(self.artifacts, job.job_id)
        started = time.monotonic()
        try:
            if resolution.get("compat_fallback") and job.params.get("allow_trainer_fallback") is not True:
                job_artifacts.stdout_log.touch()
                raise ValueError(f"{job.trainer_id} unavailable. Set allow_trainer_fallback to use {resolution['resolved']}.")
            if timeout and timeout > 0:
                payload = self._run_job_subprocess(job, timeout, str(job_artifacts.stdout_log))
            else:
                with job_artifacts.stdout_log.open("a", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
                    payload = self._run_job_inprocess(job, job_artifacts)
        except Exception as exc:
            payload = {**_resolve_runtime_without_bundle(job), "status": "failed",
                       "feedback": f"{type(exc).__name__}: {exc}", "elapsed": time.monotonic() - started}

        status = payload.get("status", "failed")
        feedback = payload.get("feedback")
        score_val_initial = payload.get("score_val_initial")
        score_val_final = payload.get("score_val_final")
        score_val = payload.get("score_val")
        score_test = payload.get("score_test")
        elapsed = payload.get("elapsed", 0.0)
        resolved_optimizer = payload.get("resolved_optimizer")
        resolved_guide = payload.get("resolved_guide")
        resolved_logger = payload.get("resolved_logger")
        resolved_trainer_kwargs = payload.get("resolved_trainer_kwargs", {})
        resolved_optimizer_kwargs = payload.get("resolved_optimizer_kwargs", {})
        resolved_guide_kwargs = payload.get("resolved_guide_kwargs", {})
        resolved_logger_kwargs = payload.get("resolved_logger_kwargs", {})

        tb_rel = str(Path("jobs") / job.job_id / "tb")
        llm_meta = _current_llm_meta(self.config.llm)
        state_paths = _state_rel_paths(job.job_id)
        prompt_tokens = payload.get("prompt_tokens")
        completion_tokens = payload.get("completion_tokens")
        total_tokens = payload.get("total_tokens")
        row = build_results_row(
            run_id=self.config.run_id or "",
            job_id=job.job_id,
            task_id=job.task_id,
            suite=job.suite,
            trainer_id=job.trainer_id,
            seed=job.seed,
            status=status,
            score_val_initial=score_val_initial,
            score_val_final=score_val_final,
            score_val=score_val,
            score_test=score_test,
            time_seconds=elapsed,
            resolved_optimizer=resolved_optimizer,
            resolved_guide=resolved_guide,
            resolved_logger=resolved_logger,
            resolved_trainer_kwargs=resolved_trainer_kwargs,
            resolved_optimizer_kwargs=resolved_optimizer_kwargs,
            resolved_guide_kwargs=resolved_guide_kwargs,
            resolved_logger_kwargs=resolved_logger_kwargs,
            eval_kwargs=job.task.eval_kwargs,
            feedback=feedback,
            llm_provider=llm_meta["llm_provider"],
            llm_model=llm_meta["llm_model"],
            llm_base_url=llm_meta["llm_base_url"],
            token_scope=_token_scope_note(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            initial_state_path=state_paths["initial_state_path"],
            best_state_path=state_paths["best_state_path"],
            final_state_path=state_paths["final_state_path"],
            state_history_path=state_paths["state_history_path"],
            tb_logdir=tb_rel,
        )
        settings = {k: v for k, v in job.resolved_kwargs.items()
                    if k not in ("eval_kwargs", "trainer_kwargs", "job_settings") and v}
        if framework:
            settings["framework"] = framework
        if payload.get("evaluator"):
            settings["evaluator"] = payload["evaluator"]
        variant = variant_label({**job.params, **settings}, job.task.eval_kwargs)
        row.update(variant=variant, resolved_trainer=resolution["resolved"],
                   evaluation_split=payload.get("evaluation_split"))
        job_meta = {
            "identity": self._identities.get(job.job_id),
            "trainer_resolution": resolution,
            "variant": variant,
            "job_id": job.job_id,
            "task_id": job.task_id,
            "suite": job.suite,
            "trainer_id": job.trainer_id,
            "seed": job.seed,
            "status": status,
            "raw_params": dict(job.params),
            "params": job.params,
            "resolved_optimizer": resolved_optimizer,
            "resolved_guide": resolved_guide,
            "resolved_logger": resolved_logger,
            "resolved_trainer_kwargs": resolved_trainer_kwargs,
            "resolved_optimizer_kwargs": resolved_optimizer_kwargs,
            "resolved_guide_kwargs": resolved_guide_kwargs,
            "resolved_logger_kwargs": resolved_logger_kwargs,
            "optimizer": job.trainer.optimizer,
            "optimizer_kwargs": job.trainer.optimizer_kwargs,
            "guide": job.trainer.guide,
            "guide_kwargs": job.trainer.guide_kwargs,
            "logger": job.trainer.logger,
            "logger_kwargs": job.trainer.logger_kwargs,
            "eval_kwargs": job.task.eval_kwargs,
            "feedback": feedback or "",
            "llm": llm_meta,
            "token_scope": _token_scope_note(),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "state_files": state_paths,
            "tb_logdir": tb_rel,
        }
        if payload.get("trainable_selection"):
            job_meta["trainable_selection"] = payload["trainable_selection"]
        evaluation = payload.get("evaluation")
        if isinstance(evaluation, dict):
            write_json(job_artifacts.artifacts_dir / "evaluation.json", evaluation)
            job_meta["evaluation_file"] = (Path("jobs") / job.job_id / "artifacts" / "evaluation.json").as_posix()
            job_meta["selection"] = evaluation.get("selection")
            job_meta["metrics_val_initial"] = (evaluation.get("val_initial") or {}).get("metrics")
            job_meta["metrics_val_final"] = (evaluation.get("val_final") or {}).get("metrics")
            job_meta["metrics_test"] = (evaluation.get("test") or {}).get("metrics")
            checks = evaluation.get("checks") or {}
            job_meta["warnings"] = (
                [{"check": "split_overlap", **(checks.get("split_overlap") or {})}]
                if (checks.get("split_overlap") or {}).get("ok") is False else []
            ) + list(checks.get("candidate_warnings") or [])
        if (job_meta.get("trainer_resolution") or {}).get("compat_fallback"):
            job_meta.setdefault("warnings", []).append(
                {"check": "trainer_fallback", **job_meta["trainer_resolution"]}
            )
        initial_state = payload.get("initial_state") or {}
        final_state = payload.get("final_state") or {}
        best_state = payload.get("best_state") or {}
        if initial_state:
            write_json(job_artifacts.initial_state_json, initial_state)
            write_yaml(job_artifacts.initial_state_yaml, initial_state)
            append_state_event(job_artifacts.state_history_jsonl, {"kind": "initial", "step": 0, "state": initial_state, "score": score_val_initial})
        if final_state:
            write_json(job_artifacts.final_state_json, final_state)
            write_yaml(job_artifacts.final_state_yaml, final_state)
            append_state_event(job_artifacts.state_history_jsonl, {"kind": "final", "step": None, "state": final_state, "score": score_val_final})
        if best_state:
            write_json(job_artifacts.best_state_json, best_state)
            write_yaml(job_artifacts.best_state_yaml, best_state)
            append_state_event(job_artifacts.state_history_jsonl, {"kind": "best", "step": None, "state": best_state, "score": score_val})
        with self._csv_lock:
            append_results_csv(self.artifacts.results_csv, RESULT_COLUMNS, build_results_csv_row(row))
        append_event(job_artifacts.events_jsonl, row)
        write_job_results(job_artifacts.results_json, row)
        if status == "ok":
            job_meta["output_digest"] = _output_digest(job_artifacts.job_dir)
        write_job_meta(job_artifacts.job_meta, job_meta)
        manifest_job = job_meta
        return row, manifest_job

    # ------------------------------------------------------------------
    # In-process job execution (no timeout)
    # ------------------------------------------------------------------

    def _run_job_inprocess(self, job: JobSpec, job_artifacts: JobArtifacts) -> Dict[str, Any]:
        """Execute a job in the current process. Uses bundle cache."""
        start_time = time.time()
        # Expose the run mode to guides/evaluators (useful for offline CI).
        os.environ["TRACE_BENCH_MODE"] = str(self.config.mode)

        status = "ok"
        feedback: Optional[str] = None

        status_hint, bundle, bundle_error = self._get_job_bundle(job.task)
        if status_hint != "ok":
            status = status_hint
            feedback = bundle_error

        trainable_selection: Dict[str, Any] = {}

        if bundle is not None and status == "ok":
            # Allow guides to write job-scoped artifacts (e.g., external benchmarks).
            guide_obj = bundle.get("guide")
            if guide_obj is not None and hasattr(guide_obj, "set_trace_bench_context"):
                try:
                    guide_obj.set_trace_bench_context(
                        run_id=str(self.config.run_id or ""),
                        job_id=str(job.job_id),
                        task_id=str(job.task_id),
                        suite=str(job.suite),
                        mode=str(self.config.mode),
                        job_dir=str(job_artifacts.job_dir),
                        artifacts_dir=str(job_artifacts.artifacts_dir),
                        tb_dir=str(job_artifacts.tb_dir),
                        runs_dir=str(self.artifacts.run_dir if self.artifacts else ""),
                    )
                except Exception:
                    pass

            try:
                trainable_selection = _apply_trainable_selection(bundle, job.params)
                selection_error = None
            except ValueError as exc:
                selection_error = str(exc)
            wrapper_error = None
            try:
                guide_wrappers = _apply_guide_wrappers(bundle, job.params, job_artifacts.job_dir)
                if guide_wrappers:
                    trainable_selection = {**trainable_selection, "guide_wrappers": guide_wrappers}
            except (ValueError, TypeError, OSError) as exc:
                wrapper_error = f"guide_wrapper_error: {exc}"
            if selection_error or wrapper_error:
                status = "failed"
                feedback = wrapper_error or f"trainable_selection_error: {selection_error}"
            elif not _has_trainables(bundle["param"]):
                status = "failed"
                feedback = "no_trainable_parameters"
            else:
                assert self.artifacts is not None
                _stub_bundle(bundle, self.config.mode)
                result = _train_and_evaluate(bundle, job.trainer, job.params, self.config.mode)
                return {**result, "trainable_selection": trainable_selection, "elapsed": time.time() - start_time}

        return {
            **_resolve_runtime_without_bundle(job), "status": status, "feedback": feedback,
            "trainable_selection": trainable_selection, "elapsed": time.time() - start_time,
        }

    # ------------------------------------------------------------------
    # Subprocess job execution (with hard timeout)
    # ------------------------------------------------------------------

    def _run_job_subprocess(self, job: JobSpec, timeout: float, stdout_log: str) -> Dict[str, Any]:
        """Execute a job in a child process with hard-kill timeout.

        The subprocess reloads the bundle from scratch (opto objects are
        not pickle-able) and runs the full job: load -> eval -> train -> eval.
        """
        start = time.monotonic()
        # Task loading belongs exclusively to the timed child. A failed worker
        # can only report settings available from the job specification.
        fallback = {
            **_resolve_runtime_without_bundle(job), "status": "failed",
            "score_val_initial": None, "score_val_final": None, "score_val": None, "score_test": None,
            "initial_state": {}, "final_state": {}, "best_state": {},
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        }
        with tempfile.TemporaryDirectory(prefix="tb_job_") as folder:
            result = Path(folder) / "result.json"
            proc = multiprocessing.get_context("spawn").Process(
                target=_subprocess_job_target,
                args=(
                    job.task_id, str(self.tasks_root), _trainer_config_to_dict(job.trainer),
                    dict(job.params), self.config.mode, dict(job.task.eval_kwargs or {}),
                    str(result), stdout_log, dict(self.config.llm) if self.config.llm else None,
                ),
            )
            proc.start()
            proc.join(timeout=max(0.0, timeout - (time.monotonic() - start)))
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
                feedback = f"job_timeout: exceeded {timeout}s (process killed)"
            elif result.is_file():
                try:
                    payload = json.loads(result.read_text(encoding="utf-8"))
                    if not isinstance(payload, dict):
                        raise TypeError("expected a job result object")
                    return {**fallback, **payload}
                except (OSError, ValueError, TypeError) as exc:
                    feedback = f"subprocess result unreadable: {exc}"
            else:
                feedback = f"subprocess crashed (no result file, exit code {proc.exitcode})"
            return {**fallback, "feedback": feedback, "elapsed": time.monotonic() - start}


__all__ = ["BenchRunner", "RunSummary"]
