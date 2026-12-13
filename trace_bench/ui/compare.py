"""'Compare' tab: spread over seeds, Pareto front, paired job comparison, warnings.

The functions here are pure (files in, rows out) so they are tested without
Gradio; :func:`build_compare_tab` only wires them to widgets.
"""
from __future__ import annotations

import json
from html import escape
from os.path import commonpath
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from trace_bench.results import _num, aggregate_results, pareto_front
from trace_bench.stats import paired_evaluations
from trace_bench.ui.discovery import _read_csv, _read_json, run_choices

__all__ = [
    "load_job_rows",
    "numeric_columns",
    "gain_chart",
    "gain_rows",
    "comparison_label",
    "case_table",
    "initial_vs_final",
    "job_choices",
    "pareto_rows",
    "paired_jobs",
    "warning_rows",
    "build_compare_tab",
]

_BASE_NUMERIC = ("score_val", "score_test", "score_val_initial", "score_val_final",
                 "time_seconds", "total_tokens", "prompt_tokens", "completion_tokens")


def load_job_rows(run_dir: str | Path) -> List[Dict[str, Any]]:
    """results.csv rows joined with per-job metrics (``metric:<name>``) and warnings."""
    run = Path(run_dir)
    rows = _read_csv(run / "results.csv")
    out = []
    for r in rows:
        row = dict(r)
        meta = _read_json(run / "jobs" / str(r.get("job_id")) / "job_meta.json")
        sel = meta.get("selection")
        sel = sel if isinstance(sel, dict) else {}
        chosen = sel.get("chosen")
        row["selected"] = chosen if chosen in ("initial", "final") else ""
        for state in ("initial", "final"):
            key = f"metrics_val_{state}"
            row[key] = meta[key] if isinstance(meta.get(key), dict) else {}
        for name, v in row.get(f"metrics_val_{row['selected'] or 'final'}", {}).items():
            row[f"metric:{name}"] = v
        warnings = meta.get("warnings")
        row["warnings"] = len(warnings) if isinstance(warnings, list) else 0
        row["selection"] = sel["rule"] if isinstance(sel.get("rule"), str) else ""
        if isinstance(meta.get("params"), dict) and "variant" not in row:
            from trace_bench.results import variant_label

            options = meta.get("eval_kwargs")
            row["variant"] = variant_label(meta["params"], options if isinstance(options, dict) else None)
        out.append(row)
    return out


def numeric_columns(rows: Sequence[Dict[str, Any]]) -> List[str]:
    cols = [c for c in _BASE_NUMERIC if any(_num(r.get(c)) is not None for r in rows)]
    extra = sorted({k for r in rows for k in r if k.startswith("metric:") and _num(r.get(k)) is not None})
    return cols + extra


def job_choices(rows: Sequence[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """Identify jobs by experiment and seed while keeping the artifact ID as the value."""
    return [(f"{r.get('task_id')} · {r.get('trainer_id')} · seed {r.get('seed')} · {r['job_id']}", str(r["job_id"]))
            for r in rows if r.get("job_id")]


def gain_rows(run: str, others: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """Keep provenance even when runs share a basename, job IDs or seeds."""
    if not run:
        return []
    paths = list(dict.fromkeys(Path(p).resolve() for p in (run, *(others or []))))
    if len(paths) == 1:
        return load_job_rows(paths[0])
    root = Path(commonpath(paths))
    return [{**row, "run_label": str(path.relative_to(root))} for path in paths for row in load_job_rows(path)]


def _gain_cell(delta: float, scale: float) -> str:
    """Draw a signed value and its bar relative to the other gains in the same group."""
    width = abs(delta) / (scale or 1) * 50
    left = 50 if delta >= 0 else 50 - width
    color = "#0e9486" if delta >= 0 else "#d97706"
    return (
        f'<td data-label="Gain"><strong>{delta:+.5g}</strong><div class="tb-axis" aria-hidden="true">'
        f'<div style="background:{color};margin-left:{left:.3f}%;width:{width:.3f}%;height:8px"></div></div></td>'
    )


def gain_chart(
    rows: Sequence[Dict[str, Any]], metric: str = "score_val_final", lower_is_better: bool = False,
    task: str = "",
) -> str:
    """Plot signed within-job changes, scaling bars separately for each task and evaluation split."""
    pairs = []
    scales: Dict[tuple, float] = {}
    excluded = 0
    component = metric.startswith("metric:")
    for row in rows:
        if task and row.get("task_id") != task:
            continue
        if component:
            name = metric.removeprefix("metric:")
            a = _num((row.get("metrics_val_initial") or {}).get(name))
            b = _num((row.get("metrics_val_final") or {}).get(name))
        else:
            a = _num(row.get("score_val_initial"))
            b = _num(row.get(metric)) if metric in {"score_val_final", "score_val"} else None
        if row.get("status") != "ok" or a is None or b is None or _num(b - a) is None:
            excluded += 1
            continue
        delta = a - b if component and lower_is_better else b - a
        group = (row.get("task_id"), row.get("evaluation_split"), row.get("selection"))
        pairs.append((group, row, a, b, delta))
        scales[group] = max(scales.get(group, 0), abs(delta))
    if not pairs:
        return f"<p>No comparable initial and end values. {excluded} excluded.</p>"
    target = "retained" if metric == "score_val" else "final"
    out = [
        f"<p><strong>{len(pairs)} {'job' if len(pairs) == 1 else 'jobs'}</strong> · {excluded} excluded · "
        f"{escape(metric.removeprefix('metric:')) if component else 'Score'} · {'lower' if component and lower_is_better else 'higher'} is better. "
        "Each task, split and rule has its own scale.</p>",
        '<div style="overflow:auto;max-height:480px"><table class="tb-gain"><thead><tr>',
        f"<th>Problem / split</th><th>Trainer · seed</th><th>Initial → {target}</th>"
        "<th>Gain</th><th>Retained</th><th>Test score</th><th>Tokens</th></tr></thead><tbody>",
    ]
    for group, row, a, b, delta in sorted(pairs, key=lambda pair: str(pair[0])):
        task_id, split, rule = group
        name = f"{row.get('trainer_id')} · seed {row.get('seed')}"
        if row.get("run_label"):
            name = f"{row['run_label']} · {name}"
        detail = " · ".join(str(row[k]) for k in ("job_id", "llm_model", "variant", "resolved_trainer") if row.get(k))
        scope = str(row.get("token_scope") or "").replace("_", " ")
        rule = str(rule or "").removeprefix("objective_config:").replace("_", " ")
        test = _num(row.get("score_test"))
        tokens = _num(row.get("total_tokens"))
        out.append(
            f"<tr><td><strong>{escape(str(task_id))}</strong><br>{escape(str(split or 'unknown split'))}</td>"
            f"<td><details><summary>{escape(name)}</summary>{escape(detail)}</details></td>"
            f'<td data-label="Initial → {target}">{a:.5g} → {b:.5g}</td>'
            f'{_gain_cell(delta, scales[group])}'
            f"<td data-label='Retained'>{escape(str(row.get('selected') or '—'))}<br>{escape(str(rule or ''))}</td>"
            f"<td data-label='Test score'>{format(test, '.5g') if test is not None else '—'}</td>"
            f"<td data-label='Tokens'>{format(tokens, ',.0f') if tokens is not None else '—'}<br>"
            f"{escape(scope)}</td></tr>"
        )
    return "".join(out) + "</tbody></table></div>"


def pareto_rows(
    rows: Sequence[Dict[str, Any]],
    metrics: Sequence[str],
    minimize: Sequence[str] = (),
    only_ok: bool = True,
) -> List[Dict[str, Any]]:
    """Rows annotated with ``on_front``; front first, then by the first metric."""
    if not metrics:
        return []
    pool = [r for r in rows if not only_ok or str(r.get("status")) == "ok"]
    groups: dict[tuple, list[int]] = {}
    for i, row in enumerate(pool):
        scope = row.get("token_scope") if any(m.endswith("_tokens") for m in metrics) else None
        group = (row.get("task_id"), row.get("evaluation_split"), row.get("selection"), scope,
                 json.dumps(row.get("eval_kwargs"), sort_keys=True))
        groups.setdefault(group, []).append(i)
    front = {
        group[i] for group in groups.values()
        for i in pareto_front([pool[j] for j in group], list(metrics), set(minimize))
    }
    out = []
    for i, r in enumerate(pool):
        rec = {k: r.get(k) for k in ("job_id", "task_id", "trainer_id", "seed", "status", "evaluation_split", "selection", "token_scope")}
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


def _unit(task_id: str) -> tuple[str, str]:
    """Name known evaluation units without guessing for custom benchmarks."""
    task = str(task_id).partition("/")[0]
    if task in {"hf:bbeh", "hf:bbeh_eight", "hf:bbeh_horizon",
                "internal:multiobjective_bbeh", "internal:multiobjective_gsm8k"}:
        return "Question", "questions"
    if task == "internal:rag_research_team":
        return "Query", "queries"
    return {"dea": ("Document", "documents"), "llm4ad": ("Instance", "instances"),
            "game": ("Episode", "episodes")}.get(task.partition(":")[0], ("Example", "examples"))


def comparison_label(task_id: str) -> str:
    """Use the same action label for a job and a workshop trial."""
    return f"Compare {_unit(task_id)[1]}"


def case_table(task_id: str, result: dict[str, Any], caption: str) -> str:
    """Show every paired score, including losses, with only the available workshop diagnostics."""
    rows = result.get("cases")
    if not rows:
        message = result.get("error", "no finite score pairs")
        return f"<p>Comparison unavailable · {escape(str(message))}</p>"
    unit = "Position" if result.get("identity_verified") is False else _unit(task_id)[0]
    gain = result.get("mean_diff", result.get("gain"))
    extras = [(key, name) for key, name in (("quality_gain", "Quality Δ"), ("call_change", "Calls Δ"))
              if all(key in row for row in rows)]
    excluded = f" · {result['n_dropped']} excluded" if result.get("n_dropped") else ""
    counts = ", ".join(f"{result[key]} {singular if result[key] == 1 else key}"
                       for key, singular in (("wins", "win"), ("ties", "tie"), ("losses", "loss")))
    out = [
        f"<p><strong>{escape(caption)}</strong> · mean gain {gain:+.5g} · {counts}{excluded}</p>",
        f"<p>{escape(result['warning'])}</p>" if result.get("warning") else "",
        '<div style="overflow:auto;max-height:420px"><table class="tb-gain"><thead><tr>',
        f"<th>{unit}</th><th>Before</th><th>After</th><th>Gain</th>",
        "".join(f"<th>{name}</th>" for _, name in extras),
        "</tr></thead><tbody>",
    ]
    scale = max(abs(row["gain"]) for row in rows)
    for i, row in enumerate(rows, 1):
        label = escape(str(row["case"]))
        if len(label) > 24:
            label = f"<details><summary>#{i} · {label[:12]}…</summary>{label}</details>"
        out.append(f'<tr><td data-label="{unit}">{label}</td>'
                   f'<td data-label="Before">{row["before"]:.6g}</td>'
                   f'<td data-label="After">{row["after"]:.6g}</td>'
                   f'{_gain_cell(row["gain"], scale)}')
        out.extend(f'<td data-label="{name}">{row[key]:+.5g}</td>' for key, name in extras)
        out.append("</tr>")
    return "".join(out) + "</tbody></table></div>"


def initial_vs_final(meta: dict[str, Any], record: dict[str, Any]) -> str:
    """Compare the two evaluated states without rerunning inference or reading held-out scores."""
    a, b = record.get("val_initial"), record.get("val_final")
    if not isinstance(a, dict) or not isinstance(b, dict):
        return "<p>Comparison unavailable · missing initial or final scores.</p>"
    try:
        result = paired_evaluations(a, b, external=meta.get("source") == "external",
                                    include_cases=True, descriptive_only=True)
    except (ValueError, ArithmeticError) as exc:
        result = {"error": str(exc)}
    return case_table(meta.get("task_id", ""), result, f"Initial → final · {a.get('dataset') or 'evaluation'}")


def paired_jobs(run_dir: str | Path, job_a: str, job_b: str, split: str = "val_final", *,
                include_cases: bool = False) -> Dict[str, Any]:
    """Compare B against A on matching examples from the same task and split."""
    if job_a == job_b or split not in {"val_initial", "val_final", "test"}:
        return {"error": "Select two different jobs and an evaluation split."}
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
        res = paired_evaluations(records[0][split], records[1][split], include_cases=include_cases,
                                 external=meta_a.get("source") == meta_b.get("source") == "external")
    except (ValueError, ArithmeticError) as exc:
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
        warnings = meta.get("warnings")
        if not isinstance(warnings, list):
            continue
        for w in warnings:
            if not isinstance(w, dict):
                continue
            detail = {k: v for k, v in w.items() if k != "check"}
            out.append({"job_id": job.name, "task_id": meta.get("task_id"), "trainer_id": meta.get("trainer_id"),
                        "check": w.get("check"), "detail": json.dumps(detail, sort_keys=True, default=str)[:300]})
    return out


def _table(rows: List[Dict[str, Any]], columns: Optional[List[str]] = None) -> Tuple[List[str], List[List[Any]]]:
    cols = columns or (list(rows[0].keys()) if rows else [])
    return cols, [[r.get(c) for c in cols] for r in rows]


def build_compare_tab(gr: Any, ctx: Any, run_sel: Any = None, demo: Any = None, folder: Any = None) -> None:
    """Compare evaluation evidence for the same run used in Browse and Job Inspector."""
    if run_sel is None:
        folder = gr.Textbox(value=ctx.runs_dir, label="runs_dir")
        run_sel = gr.Dropdown(choices=run_choices(ctx.runs_dir), label="Run")
        gr.Button("Refresh runs").click(
            lambda root: gr.Dropdown(choices=run_choices(root), value=None),
            inputs=[folder], outputs=[run_sel],
        )

    gr.Markdown("### Optimization gains\nFinal shows the last evaluated state. Retained shows the state selected by "
                "the run's rule. Test scores are independent. Expand a trainer for its model, variant and job ID.")
    scores = [("Final score", "score_val_final"), ("Retained score", "score_val")]
    with gr.Row():
        extra = gr.Dropdown(choices=[], multiselect=True, label="Additional runs · chart only")
        problem = gr.Dropdown(label="Problem", choices=[("All problems", "")], value="")
        metric = gr.Dropdown(label="Change from initial", choices=scores, value="score_val_final")
        lower = gr.Checkbox(label="Lower is better for this component", visible=False)
    chart = gr.HTML()
    with gr.Accordion("Spread over seeds and warnings", open=False):
        gr.Markdown("Gain here uses final minus initial. Token sums include unsuccessful jobs.")
        agg = gr.Dataframe(label="Aggregate by configuration", interactive=False)
        warns = gr.Dataframe(label="Warnings", interactive=False)
    with gr.Accordion("Pareto fronts", open=False):
        with gr.Row():
            metrics = gr.Dropdown(choices=[], multiselect=True, label="Pareto metrics (2+)")
            minimize = gr.Dropdown(choices=[], multiselect=True, label="Lower is better")
        pareto_btn = gr.Button("Compute Pareto front")
        pareto = gr.Dataframe(label="Front by task, split and settings. Missing objectives are off the front.",
                              interactive=False)
    with gr.Accordion("Compare examples across jobs", open=False):
        gr.Markdown("Choose two jobs on the same task. For initial → final within one job, use **Job Inspector**.")
        with gr.Row():
            job_a = gr.Dropdown(choices=[], label="Job A (baseline)")
            job_b = gr.Dropdown(choices=[], label="Job B")
            split = gr.Dropdown(choices=["val_final", "val_initial", "test"], value="val_final", label="Split")
        paired_btn = gr.Button(comparison_label(""))
        cases = gr.HTML()
        with gr.Accordion("Paired statistics", open=False):
            paired = gr.JSON(label="Paired comparison")

    def _reset_comparison(run: str, job: str | None) -> tuple[str, str, None]:
        """Invalidate both outputs immediately when the user changes a comparison input."""
        meta = _read_json(Path(run) / "jobs" / job / "job_meta.json") if run and job else {}
        return comparison_label(meta.get("task_id", "") if isinstance(meta, dict) else ""), "", None

    def _compare_jobs(run: str, a: str, b: str, split_name: str) -> tuple[str, dict[str, Any]]:
        """Keep individual examples out of the statistical JSON shown below the chart."""
        result = (paired_jobs(run, a, b, split_name, include_cases=True) if run and a and b
                  else {"error": "Select two jobs."})
        chart = case_table(result.get("task_id", ""), result, f"B − A · {split_name}")
        result.pop("cases", None)
        return chart, result

    def _chart_controls(rows: List[Dict[str, Any]]) -> tuple:
        """Reset the task, direction and metric together when the comparison set changes."""
        problems = sorted({r["task_id"] for r in rows if r.get("task_id")})
        components = sorted({k for r in rows for k in r["metrics_val_initial"].keys() & r["metrics_val_final"].keys()
                             if _num(r["metrics_val_initial"][k]) is not None and _num(r["metrics_val_final"][k]) is not None})
        return (gr.Dropdown(choices=[("All problems", "")] + [(p, p) for p in problems], value=""),
                gr.Dropdown(choices=scores + [(f"{k} · final", f"metric:{k}") for k in components],
                            value="score_val_final"),
                gr.Checkbox(visible=False, value=False), gain_chart(rows))

    def _load(run_dir: str, root: str) -> tuple:
        """Reset dependent results and pick controls from the new run only."""
        rows = load_job_rows(run_dir) if run_dir else []
        cols, data = _table(aggregate_results(rows))
        num = numeric_columns(rows)
        jobs = [r for r in rows if r.get("status") == "ok" and r.get("job_id")]
        ids = job_choices(jobs)
        first = ids[0][1] if ids else None
        second = next((r["job_id"] for r in jobs[1:] if r.get("task_id") == jobs[0].get("task_id")), None)
        wc, wd = _table(warning_rows(run_dir)) if run_dir else ([], [])
        default = [c for c in ("score_val", "total_tokens") if c in num]
        choices = run_choices(root, run_dir)
        return ({"headers": cols, "data": data} if cols else None,
                gr.Dropdown(choices=num, value=default, multiselect=True),
                gr.Dropdown(choices=default, value=[c for c in default if c != "score_val"], multiselect=True),
                gr.Dropdown(choices=ids, value=first),
                gr.Dropdown(choices=ids, value=second),
                {"headers": wc, "data": wd} if wc else None,
                gr.Dropdown(choices=choices, value=[], multiselect=True), *_chart_controls(rows), None,
                *_reset_comparison(run_dir, first))

    def _pareto(run_dir: str, ms: List[str], mins: List[str]) -> Optional[Dict[str, Any]]:
        """Compute only on the current objectives."""
        if not run_dir or not ms or len(ms) < 2:
            raise gr.Error("Select a run and at least two metrics.")
        cols, data = _table(pareto_rows(load_job_rows(run_dir), ms, mins or []))
        return {"headers": cols, "data": data} if cols else None

    def _plot(rd: str, others: List[str], selected: str, down: bool, task: str) -> str:
        """Read the selected run when the user requests a different view."""
        return gain_chart(gain_rows(rd, others), selected or "score_val_final", down, task)

    chart_outputs = [problem, metric, lower, chart]
    comparison_outputs = [paired_btn, cases, paired]
    outputs = [agg, metrics, minimize, job_a, job_b, warns, extra, *chart_outputs, pareto, *comparison_outputs]
    run_sel.change(_load, inputs=[run_sel, folder], outputs=outputs)
    if demo is not None:
        demo.load(_load, inputs=[run_sel, folder], outputs=outputs)
    extra.input(lambda rd, more: _chart_controls(gain_rows(rd, more)), inputs=[run_sel, extra],
                outputs=chart_outputs)
    plot_inputs = [run_sel, extra, metric, lower, problem]
    metric.input(lambda m: gr.Checkbox(visible=bool(m and m.startswith("metric:")), value=False),
                 inputs=[metric], outputs=[lower]).then(_plot, inputs=plot_inputs, outputs=[chart])
    for control in (problem, lower):
        control.input(_plot, inputs=plot_inputs, outputs=[chart])
    metrics.input(lambda ms, mins: (gr.Dropdown(choices=ms or [], value=[v for v in mins or [] if v in (ms or [])],
                                              multiselect=True), None),
                  inputs=[metrics, minimize], outputs=[minimize, pareto])
    minimize.input(lambda: None, outputs=[pareto])
    for control in (job_a, job_b, split):
        control.input(_reset_comparison, inputs=[run_sel, job_a], outputs=comparison_outputs)
    pareto_btn.click(_pareto, inputs=[run_sel, metrics, minimize], outputs=[pareto])
    paired_btn.click(_compare_jobs, inputs=[run_sel, job_a, job_b, split], outputs=[cases, paired])
