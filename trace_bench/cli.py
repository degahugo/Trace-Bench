from __future__ import annotations

import argparse
import inspect
import json
from datetime import datetime
from pathlib import Path

from trace_bench._paths import DEFAULT_TASKS_ROOT
from trace_bench.config import load_config, default_timeout as _default_timeout
from trace_bench.matrix import JOB_SETTINGS, compute_run_id, expand_matrix, _stable_hash
from trace_bench.registry import (
    _parse_bench,
    normalize_task_id,
    discover_tasks,
    discover_trainers,
    expand_special_tasks,
    load_task_bundle,
)
from trace_bench.resolve import merge_kwargs, resolve_trainer_kwargs
from trace_bench.runner import BenchRunner, _has_trainables, _resolve_algorithm, effective_task, _trainer_resolution
from trace_bench.artifacts import init_run_dir, write_manifest
from trace_bench.ui import launch_ui


def cmd_list_tasks(root: str, bench: str | None = None) -> int:
    specs = discover_tasks(root, bench=bench)
    for spec in specs:
        print(spec.id)
    return 0


def cmd_list_trainers(include_all: bool = False) -> int:
    specs = discover_trainers()
    for spec in specs:
        if not include_all and not spec.available:
            continue
        status = "available" if spec.available else ("stub only" if spec.stub_only else "unavailable")
        print(f"{spec.id}\t{status}")
    return 0


def _task_in_bench(task_key: str, bench: str | None) -> bool:
    if not bench:
        return True
    return normalize_task_id(task_key).split(":", 1)[0] in _parse_bench(bench)


_ALLOWED_TRAINER_KWARGS = {
    "verbose",
    "threads",
    "num_threads",
    "num_epochs",
    "num_steps",
    "num_batches",
    "num_candidates",
    "num_proposals",
    "num_iters",
    "num_search_iterations",
    "train_batch_size",
    "batch_size",
    "merge_every",
    "pareto_subset_size",
    "ps_steps",
    "ps_batches",
    "ps_candidates",
    "ps_proposals",
    "ps_mem_update",
    "gepa_iters",
    "gepa_train_bs",
    "gepa_merge_every",
    "gepa_pareto_subset",
    *JOB_SETTINGS,
}


def _resolve_symbol(module_name: str, symbol: str) -> bool:
    try:
        module = __import__(module_name, fromlist=[symbol])
        return hasattr(module, symbol)
    except Exception:
        return False


def _allowed_trainer_kwargs_for(trainer_id: str) -> set[str]:
    """Return the trainer kwargs accepted by strict validation for a trainer id."""
    allowed = set(_ALLOWED_TRAINER_KWARGS)
    resolved = _resolve_algorithm(trainer_id)
    if not isinstance(resolved, type):
        return allowed

    try:
        signature = inspect.signature(resolved.train)
    except (TypeError, ValueError):
        return allowed

    ignored = {"self", "guide", "train_dataset", "validate_dataset", "test_dataset", "mode"}
    for name, parameter in signature.parameters.items():
        if name in ignored:
            continue
        if parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            allowed.add(name)
    return allowed


def _normalize_logger_override(raw: str | None) -> str | None:
    '''Normalize and validate a logger override string.

    Returns:
      - None to mean: keep config/default
      - 'none' to disable logging
      - a logger class name (e.g., 'ConsoleLogger')

    Unknown loggers warn and return None.
    '''
    if raw is None:
        return None
    name = str(raw).strip()
    if not name or name.lower() in ('default', 'config'):
        return None
    if name.lower() in ('none', 'null', 'off', 'disable', 'disabled'):
        return 'none'
    if _resolve_symbol('opto.trainer.loggers', name):
        return name
    print(f"[WARN] Unknown logger override '{name}'. Keeping config/default logger.")
    return None

def _validate_trainer_params(trainer, errors: list[str]) -> None:
    allowed_kwargs = _allowed_trainer_kwargs_for(trainer.id)
    for params in trainer.params_variants or [{}]:
        for key in ("trainable_params", "frozen_params"):
            if key in params and (not isinstance(params[key], list) or not params[key]
                                  or not all(isinstance(v, str) and v for v in params[key])):
                errors.append(f"{key} must name one or more parameters")
        if "human_feedback" in params:
            from trace_bench.hitl import replay_policy
            try:
                replay_policy(params["human_feedback"])
            except (TypeError, ValueError) as exc:
                errors.append(f"Invalid human_feedback settings. {exc}")
        if "feedback_template" in params and not isinstance(params["feedback_template"], str):
            errors.append("feedback_template must be a string")
        if type(params.get("allow_trainer_fallback", False)) is not bool:
            errors.append("allow_trainer_fallback must be a boolean")
        for key in params.keys():
            if key not in allowed_kwargs:
                errors.append(f"unknown trainer kwarg '{key}' for {trainer.id}")

    if trainer.optimizer and not _resolve_symbol("opto.optimizers", trainer.optimizer):
        errors.append(f"optimizer not found: {trainer.optimizer}")
    if trainer.guide and not _resolve_symbol("opto.trainer.guide", trainer.guide):
        errors.append(f"guide not found: {trainer.guide}")
    if trainer.logger and trainer.logger.lower() not in ('none','null','off','disable','disabled') and not _resolve_symbol("opto.trainer.loggers", trainer.logger):
        errors.append(f"logger not found: {trainer.logger}")


def cmd_validate(
    config_path: str,
    root: str,
    bench: str | None = None,
    strict: bool = False,
    runs_dir: str | None = None,
) -> int:
    cfg = load_config(config_path)
    if runs_dir:
        cfg.runs_dir = runs_dir
    tasks_root = Path(root)
    cfg.tasks = expand_special_tasks([t for t in cfg.tasks if _task_in_bench(t.id, bench)], tasks_root)
    if not cfg.tasks:
        print("[FAIL] No matching tasks")
        return 1
    errors = 0
    trainers = discover_trainers()
    trainer_ids = {t.id for t in trainers if t.available or (cfg.mode == "stub" and t.stub_only)}
    strict_errors: list[str] = []
    for trainer in cfg.trainers:
        fallback = (trainer.id.startswith("GEPA-") and _trainer_resolution(trainer.id)["compat_fallback"]
                    and all(p.get("allow_trainer_fallback") is True for p in trainer.params_variants or [{}]))
        if trainer.id not in trainer_ids and not fallback:
            errors += 1
            print(f"[FAIL] trainer {trainer.id}: not available")
        if strict:
            _validate_trainer_params(trainer, strict_errors)
    if strict_errors:
        for msg in strict_errors:
            print(f"[FAIL] {msg}")
        errors += len(strict_errors)

    bundle_cache: dict[str, dict | None] = {}
    unavailable: dict[str, tuple[str, str]] = {}

    def _bundle_cache_key(task) -> str:
        eval_sig = json.dumps(task.eval_kwargs or {}, sort_keys=True)
        return f"{task.id}|{eval_sig}"

    def _cache_bundle(task, bundle):
        bundle_cache[_bundle_cache_key(task)] = bundle

    effective = [effective_task(task, trainer.id) for task in cfg.tasks for trainer in cfg.trainers]
    for task in effective:
        key = _bundle_cache_key(task)
        if key in bundle_cache or key in unavailable:
            continue
        task_id = task.id
        try:
            bundle = load_task_bundle(task_id, tasks_root, eval_kwargs=task.eval_kwargs)
            _cache_bundle(task, bundle)
            print(f"[OK] {task_id}")
            if strict:
                if not _has_trainables(bundle["param"]):
                    if task_id == "internal:non_trainable":
                        print(f"[EXPECTED] {task_id}: no_trainable_parameters")
                    else:
                        errors += 1
                        print(f"[FAIL] {task_id}: no_trainable_parameters")
        except NotImplementedError as exc:
            unavailable[key] = ("skipped", str(exc))
            print(f"[SKIP] {task_id}: {exc}")
        except Exception as exc:
            unavailable[key] = ("failed", f"task_load_error: {exc}")
            errors += 1
            print(f"[FAIL] {task_id}: {exc}")

    if strict:
        jobs = expand_matrix(cfg)
        if not jobs:
            errors += 1
            print("[FAIL] matrix: no jobs expanded")
        else:
            print(f"\n[OK] matrix: {len(jobs)} jobs expanded deterministically")
            seen_trainers: set[str] = set()
            seen_tasks: set[str] = set()
            for job in jobs:
                seen_trainers.add(job.trainer_id)
                seen_tasks.add(job.task_id)
                print(f"  job {job.job_id}: {job.task_id} x {job.trainer_id} (seed={job.seed})")
            print(f"\n  tasks:    {sorted(seen_tasks)}")
            print(f"  trainers: {sorted(seen_trainers)}")
            run_id = compute_run_id(cfg.snapshot())
            artifacts = init_run_dir(cfg.runs_dir, run_id, exclusive=True)
            run_id = artifacts.run_dir.name
            manifest_jobs = []
            for job in jobs:
                job.task = effective_task(job.task, job.trainer_id)
                key = _bundle_cache_key(job.task)
                bundle = bundle_cache.get(key)
                status_hint, skip_reason = unavailable.get(key, ("ok", ""))

                manifest_jobs.append(
                    {
                        "job_id": job.job_id,
                        "task_id": job.task_id,
                        "suite": job.suite,
                        "trainer_id": job.trainer_id,
                        "seed": job.seed,
                        "raw_params": dict(job.params),
                        "resolved_trainer_kwargs": resolve_trainer_kwargs(job.params, job.trainer_id),
                        "resolved_optimizer_kwargs": merge_kwargs(
                            (bundle or {}).get("optimizer_kwargs", {}),
                            job.trainer.optimizer_kwargs or {},
                        ),
                        "resolved_guide_kwargs": merge_kwargs(
                            (bundle or {}).get("guide_kwargs"),
                            job.trainer.guide_kwargs or {},
                        ),
                        "resolved_logger_kwargs": merge_kwargs(
                            (bundle or {}).get("logger_kwargs"),
                            job.trainer.logger_kwargs or {},
                        ),
                        "eval_kwargs": dict(job.task.eval_kwargs or {}),
                        "status_hint": status_hint,
                        "skip_reason": skip_reason,
                    }
                )
            manifest = {
                "run_id": run_id,
                "config_hash": _stable_hash({k: v for k, v in cfg.snapshot().items() if k != "run_id"}, 64),
                "generated_at": datetime.utcnow().isoformat() + "Z",
                "jobs": manifest_jobs,
            }
            write_manifest(artifacts.manifest_json, manifest)
            print(f"[OK] manifest written: {artifacts.manifest_json}")
    return 1 if errors else 0


def cmd_run(
    config_path: str,
    root: str,
    runs_dir: str | None = None,
    max_workers: int | None = None,
    force: bool = False,
    job_timeout: float | None = None,
    resume: str | None = None,
    logger_override: str | None = None,
) -> int:
    cfg = load_config(config_path)
    if runs_dir:
        cfg.runs_dir = runs_dir
    if max_workers is not None:
        cfg.max_workers = max_workers
    if resume is not None:
        cfg.resume = resume

    override = _normalize_logger_override(logger_override)
    if override is not None:
        for t in cfg.trainers:
            t.logger = override

    cfg.tasks = expand_special_tasks(cfg.tasks, root)

    if job_timeout is not None:
        cfg.job_timeout = job_timeout
    if cfg.job_timeout is None:
        cfg.job_timeout = _default_timeout(cfg.mode)
    runner = BenchRunner(cfg, tasks_root=root, job_timeout=cfg.job_timeout)
    summary = runner.run(force=force)
    run_dir = Path(cfg.runs_dir) / summary.run_id
    counts, exit_code = summary.outcome()
    print(f"Run {summary.run_id} · {counts}")
    print(f"Run dir: {run_dir}")
    print(f"Manifest: {run_dir / Path('meta') / 'manifest.json'}")
    print(f"Results: {run_dir / 'results.csv'}")
    print(f"Summary: {run_dir / 'summary.json'}")
    print(f"Leaderboard: {run_dir / 'leaderboard.csv'}")
    print(f"Files index: {run_dir / 'meta' / 'files_index.json'}")
    return exit_code


def cmd_check(
    task_ids: list,
    root: str,
    eval_kwargs_json: str | None = None,
    checks: str = "split,metric",
    n: int = 5,
    json_out: str | None = None,
    strict: bool = False,
) -> int:
    """Run data/metric sanity checks on tasks without training anything."""
    from trace_bench.checks import check_split_overlap, metric_sanity_check
    from trace_bench.registry import load_task_bundle
    from trace_bench.runner import _stub_bundle

    wanted = {c.strip() for c in (checks or "").split(",") if c.strip()}
    unknown = wanted - {"split", "metric"}
    if unknown:
        print(f"Unknown checks: {sorted(unknown)} (use split,metric)")
        return 2
    eval_kwargs = json.loads(eval_kwargs_json) if eval_kwargs_json else {}
    report: dict = {}
    problems = 0
    for task_id in task_ids:
        entry: dict = {}
        try:
            bundle = load_task_bundle(task_id, root, eval_kwargs=eval_kwargs)
            _stub_bundle(bundle, "stub")
            context = getattr(bundle["guide"], "set_trace_bench_context", None)
            if callable(context):
                context(mode="stub")
        except Exception as exc:
            entry["load_error"] = f"{type(exc).__name__}: {exc}"
            report[task_id] = entry
            print(f"[load-error] {task_id}: {entry['load_error']}")
            problems += 1
            continue
        if "split" in wanted:
            entry["split_overlap"] = check_split_overlap(bundle)
            ov = entry["split_overlap"]
            tag = "ok" if ov["ok"] else "OVERLAP"
            print(f"[{tag}] {task_id} split sizes={ov['sizes']} overlaps={ {k: v['count'] for k, v in ov['overlaps'].items()} } duplicates={ov['duplicates']}")
            problems += 0 if ov["ok"] else 1
        if "metric" in wanted:
            ms = metric_sanity_check(bundle, n=n)
            entry["metric_sanity"] = ms
            tag = "ok" if ms["ok"] else "LENIENT"
            if ms["ok"] and ms["inconclusive"]:
                tag = "inconclusive"
            probes = {k: v["mean"] for k, v in ms["probes"].items()}
            print(f"[{tag}] {task_id} metric reference={ms['reference_mean']} probes={probes} flagged={ms['flagged']}")
            problems += int(not ms["ok"] or bool(ms["errors"]))
        report[task_id] = entry
    if json_out:
        from trace_bench.artifacts import sanitize_for_json

        Path(json_out).write_text(json.dumps(sanitize_for_json(report), indent=2), encoding="utf-8")
    return 1 if (strict and problems) else 0


def cmd_ui(runs_dir: str, tasks_root: str | None = None, share: bool = False, port: int | None = None) -> int:
    return launch_ui(runs_dir, tasks_root=tasks_root, share=share, port=port)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trace-bench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    list_p = sub.add_parser("list-tasks", help="List discoverable tasks")
    list_p.add_argument("--root", default=DEFAULT_TASKS_ROOT)
    list_p.add_argument(
        "--bench",
        "--dataset-name",
        dest="bench",
        default=None,
        help="Bench selection: llm4ad,trace_examples,internal,veribench,hf,terminal_bench,dea",
    )

    list_t = sub.add_parser("list-trainers", help="List discoverable trainers")
    list_t.add_argument("--all", action="store_true", help="Include unavailable trainers")

    val_p = sub.add_parser("validate", help="Validate tasks in config")
    val_p.add_argument("--config", required=True)
    val_p.add_argument("--root", default=DEFAULT_TASKS_ROOT)
    val_p.add_argument(
        "--bench",
        "--dataset-name",
        dest="bench",
        default=None,
        help="Bench selection: llm4ad,trace_examples,internal,veribench,hf,terminal_bench,dea",
    )
    val_p.add_argument("--strict", action="store_true")
    val_p.add_argument("--runs-dir", "--output-dir", dest="runs_dir", default=None)

    run_p = sub.add_parser("run", help="Run a benchmark config")
    run_p.add_argument("--config", required=True)
    run_p.add_argument("--root", default=DEFAULT_TASKS_ROOT)
    run_p.add_argument("--runs-dir", "--output-dir", dest="runs_dir", default=None)
    run_p.add_argument("--max-workers", "--n-concurrent", dest="max_workers", type=int, default=None)
    run_p.add_argument("--force", action="store_true", help="Re-run all jobs even if results exist")
    run_p.add_argument("--resume", choices=["auto", "failed", "none"], default=None,
                        help="Resume mode: auto (default), failed (only re-run failed), none (fresh run)")
    run_p.add_argument("--job-timeout", dest="job_timeout", type=float, default=None, help="Per-job timeout in seconds")
    run_p.add_argument("--logger", dest="logger_override", default=None,
                        help="Override logger for all trainers (e.g., ConsoleLogger, TensorboardLogger, WandbLogger, none).")


    chk_p = sub.add_parser("check", help="Sanity-check tasks: split overlap and metric leniency")
    chk_p.add_argument("--task", dest="tasks", action="append", required=True, help="Task id (repeatable)")
    chk_p.add_argument("--root", default=DEFAULT_TASKS_ROOT)
    chk_p.add_argument("--eval-kwargs", dest="eval_kwargs", default=None, help="JSON dict passed to the task")
    chk_p.add_argument("--checks", default="split,metric", help="Comma list: split,metric")
    chk_p.add_argument("-n", type=int, default=5, help="Examples used by the metric check")
    chk_p.add_argument("--json", dest="json_out", default=None, help="Write the full report to this file")
    chk_p.add_argument("--strict", action="store_true", help="Exit 1 when a check fails")

    ui_p = sub.add_parser("ui", help="Launch Gradio UI")
    ui_p.add_argument("--runs-dir", default="runs")
    ui_p.add_argument("--tasks-root", default=None, help="Root directory for task discovery")
    ui_p.add_argument("--share", action="store_true", help="Share an authenticated read-only run summary")
    ui_p.add_argument("--port", type=int, default=None, help="Server port for Gradio UI")

    return parser


def main(argv: list[str] | None = None) -> int:
    # Load .env from CWD (or any parent dir) so keys like HF_TOKEN, GEMINI_API_KEY
    # etc. are available without having to `export` them manually.
    try:
        from dotenv import load_dotenv
        load_dotenv(override=False)  # don't clobber vars already set in the shell
    except ImportError:
        pass

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "list-tasks":
        return cmd_list_tasks(args.root, args.bench)
    if args.cmd == "list-trainers":
        return cmd_list_trainers(args.all)
    if args.cmd == "validate":
        return cmd_validate(args.config, args.root, args.bench, args.strict, args.runs_dir)
    if args.cmd == "run":
        return cmd_run(args.config, args.root, args.runs_dir, args.max_workers, args.force, args.job_timeout, args.resume, args.logger_override)
    if args.cmd == "check":
        return cmd_check(args.tasks, args.root, args.eval_kwargs, args.checks, args.n, args.json_out, args.strict)
    if args.cmd == "ui":
        return cmd_ui(args.runs_dir, tasks_root=args.tasks_root, share=args.share, port=args.port)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
