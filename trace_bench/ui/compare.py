"""'Compare' tab: spread over seeds, Pareto front, paired job comparison, warnings.

The functions here are pure (files in, rows out) so they are tested without
Gradio; :func:`build_compare_tab` only wires them to widgets.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from trace_bench.results import aggregate_results, pareto_front
from trace_bench.ui.discovery import _read_csv, _read_json

__all__ = [
    "load_job_rows",
    "numeric_columns",
    "pareto_rows",
    "paired_jobs",
    "warning_rows",
    "build_compare_tab",
]

_BASE_NUMERIC = ("score_val", "score_test", "score_val_initial", "score_val_final",
                 "time_seconds", "total_tokens", "prompt_tokens", "completion_tokens")


def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and abs(f) != float("inf") else None


def load_job_rows(run_dir: str | Path) -> List[Dict[str, Any]]:
    """results.csv rows joined with per-job metrics (``metric:<name>``) and warnings."""
    run = Path(run_dir)
    rows = _read_csv(run / "results.csv")
    out = []
    for r in rows:
        row = dict(r)
        meta = _read_json(run / "jobs" / str(r.get("job_id")) / "job_meta.json")
        sel = meta.get("selection") or {}
        chosen = sel.get("chosen", "final")
        for name, v in (meta.get(f"metrics_val_{chosen}") or {}).items():
            row[f"metric:{name}"] = v
        row["warnings"] = len(meta.get("warnings") or [])
        row["selection"] = sel.get("rule", "")
        if "params" in meta and "variant" not in row:
            from trace_bench.results import variant_label

            row["variant"] = variant_label(meta.get("params"), meta.get("eval_kwargs"))
        out.append(row)
    return out


def numeric_columns(rows: Sequence[Dict[str, Any]]) -> List[str]:
    cols = [c for c in _BASE_NUMERIC if any(_num(r.get(c)) is not None for r in rows)]
    extra = sorted({k for r in rows for k in r if k.startswith("metric:") and _num(r.get(k)) is not None})
    return cols + extra


def pareto_rows(
    rows: Sequence[Dict[str, Any]],
    metrics: Sequence[str],
    minimize: Sequence[str] = (),
    only_ok: bool = True,
) -> List[Dict[str, Any]]:
    """Rows annotated with ``on_front``; front first, then by the first metric."""
    pool = [r for r in rows if not only_ok or str(r.get("status")) == "ok"]
    groups: dict[tuple, list[int]] = {}
    for i, row in enumerate(pool):
        group = (row.get("task_id"), row.get("evaluation_split"), row.get("selection"),
                 json.dumps(row.get("eval_kwargs"), sort_keys=True))
        groups.setdefault(group, []).append(i)
    front = {
        group[i] for group in groups.values()
        for i in pareto_front([pool[j] for j in group], list(metrics), set(minimize))
    }
    out = []
    for i, r in enumerate(pool):
        rec = {k: r.get(k) for k in ("job_id", "task_id", "trainer_id", "seed", "status", "evaluation_split", "selection")}
        rec.update({m: r.get(m) for m in metrics})
        rec["on_front"] = i in front
        out.append(rec)
    first, lower_better = metrics[0], metrics[0] in set(minimize)

    def _key(d: Dict[str, Any]) -> Tuple[bool, float]:
        v = _num(d.get(first))
        if v is None:
            return (not d["on_front"], float("inf"))
        return (not d["on_front"], v if lower_better else -v)

    out.sort(key=_key)
    return out


def paired_jobs(run_dir: str | Path, job_a: str, job_b: str, split: str = "val_final") -> Dict[str, Any]:
    """Compare B against A on matching examples from the same task and split."""
    from trace_bench.stats import paired_evaluations

    run = Path(run_dir)
    meta_a = _read_json(run / "jobs" / job_a / "job_meta.json")
    meta_b = _read_json(run / "jobs" / job_b / "job_meta.json")
    if not isinstance(meta_a, dict) or not isinstance(meta_b, dict):
        return {"error": "invalid job metadata"}
    if not meta_a.get("task_id") or meta_a.get("task_id") != meta_b.get("task_id"):
        return {"error": f"different tasks: {meta_a.get('task_id')} vs {meta_b.get('task_id')}"}
    records = [_read_json(run / "jobs" / job / "artifacts" / "evaluation.json") for job in (job_a, job_b)]
    if not all(isinstance(rec, dict) and isinstance(rec.get(split), dict) for rec in records):
        return {"error": f"no per-example scores for split {split!r}"}
    try:
        res = paired_evaluations(records[0][split], records[1][split],
                                 external=meta_a.get("source") == meta_b.get("source") == "external")
    except ValueError as exc:
        return {"error": str(exc)}
    res.update({"job_a": job_a, "job_b": job_b, "split": split, "task_id": meta_a.get("task_id")})
    return res


def warning_rows(run_dir: str | Path) -> List[Dict[str, Any]]:
    run = Path(run_dir)
    out = []
    jobs = run / "jobs"
    if not jobs.exists():
        return out
    for job in sorted(p for p in jobs.iterdir() if p.is_dir()):
        meta = _read_json(job / "job_meta.json")
        for w in meta.get("warnings") or []:
            detail = {k: v for k, v in w.items() if k != "check"}
            out.append({"job_id": job.name, "task_id": meta.get("task_id"), "trainer_id": meta.get("trainer_id"),
                        "check": w.get("check"), "detail": json.dumps(detail, sort_keys=True, default=str)[:300]})
    return out


def _table(rows: List[Dict[str, Any]], columns: Optional[List[str]] = None) -> Tuple[List[str], List[List[Any]]]:
    cols = columns or (list(rows[0].keys()) if rows else [])
    return cols, [[r.get(c) for c in cols] for r in rows]


def build_compare_tab(gr: Any, ctx: Any) -> None:
    """Gradio widgets for the Compare tab (called inside ``with gr.Tab(...)``)."""
    from trace_bench.ui.discovery import discover_runs

    gr.Markdown(
        "Spread over seeds (ok jobs only), separate Pareto fronts by task, split and evaluation settings, "
        "paired per-example comparison of two jobs, and the warnings recorded per job."
    )
    runs_dir = gr.Textbox(value=ctx.runs_dir, label="runs_dir")
    run_sel = gr.Dropdown(choices=[(r.label or r.run_id, str(r.run_dir)) for r in discover_runs(ctx.runs_dir)],
                          label="Run")
    refresh = gr.Button("Refresh runs")
    agg = gr.Dataframe(label="Spread over seeds (aggregate)", interactive=False)
    with gr.Row():
        metrics = gr.Dropdown(choices=[], multiselect=True, label="Pareto metrics (2+)")
        minimize = gr.Dropdown(choices=[], multiselect=True, label="Lower is better")
    pareto_btn = gr.Button("Compute Pareto front")
    pareto = gr.Dataframe(label="Pareto fronts by task and evaluation settings (on_front first)", interactive=False)
    with gr.Row():
        job_a = gr.Dropdown(choices=[], label="Job A (baseline)")
        job_b = gr.Dropdown(choices=[], label="Job B")
        split = gr.Dropdown(choices=["val_final", "val_initial", "test"], value="val_final", label="Split")
    paired_btn = gr.Button("Paired comparison (B - A)")
    paired = gr.JSON(label="Paired comparison")
    warns = gr.Dataframe(label="Warnings (split overlap, candidate checks, trainer fallback)", interactive=False)

    def _refresh(rd):
        return gr.Dropdown(choices=[(r.label or r.run_id, str(r.run_dir)) for r in discover_runs(rd)])

    def _load(run_dir):
        if not run_dir:
            return None, gr.Dropdown(choices=[]), gr.Dropdown(choices=[]), gr.Dropdown(choices=[]), gr.Dropdown(choices=[]), None
        rows = load_job_rows(run_dir)
        cols, data = _table(aggregate_results(rows))
        num = numeric_columns(rows)
        ids = [str(r.get("job_id")) for r in rows]
        wc, wd = _table(warning_rows(run_dir))
        default = [c for c in ("score_val", "total_tokens") if c in num]
        return ({"headers": cols, "data": data},
                gr.Dropdown(choices=num, value=default, multiselect=True),
                gr.Dropdown(choices=num, value=[c for c in default if c != "score_val"], multiselect=True),
                gr.Dropdown(choices=ids, value=ids[0] if ids else None),
                gr.Dropdown(choices=ids, value=ids[1] if len(ids) > 1 else None),
                {"headers": wc, "data": wd} if wc else None)

    def _pareto(run_dir, ms, mins):
        if not run_dir or not ms or len(ms) < 2:
            return None
        rows = pareto_rows(load_job_rows(run_dir), ms, mins or [])
        cols, data = _table(rows)
        return {"headers": cols, "data": data}

    refresh.click(_refresh, inputs=[runs_dir], outputs=[run_sel])
    run_sel.change(_load, inputs=[run_sel], outputs=[agg, metrics, minimize, job_a, job_b, warns])
    pareto_btn.click(_pareto, inputs=[run_sel, metrics, minimize], outputs=[pareto])
    paired_btn.click(lambda rd, a, b, s: paired_jobs(rd, a, b, s) if rd and a and b else {},
                     inputs=[run_sel, job_a, job_b, split], outputs=[paired])
