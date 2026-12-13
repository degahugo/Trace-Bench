"""Compare tab helpers on real runs (BenchRunner stub runs and an external run)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from trace_bench.config import RunConfig
from trace_bench.external_run import ExternalRunWriter
from trace_bench.runner import BenchRunner
from trace_bench.ui.compare import load_job_rows, numeric_columns, paired_jobs, pareto_rows, warning_rows

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def mo_run(tmp_path_factory):
    os.chdir(REPO_ROOT)
    runs = tmp_path_factory.mktemp("runs")
    cfg = RunConfig.from_dict({
        "runs_dir": str(runs), "mode": "stub", "seeds": [1, 2],
        "tasks": [{"id": "internal:multiobjective_convex", "eval_kwargs": {"objective_mode": "pareto"}},
                  {"id": "internal:numeric_param"}],
        "trainers": [{"id": "NoOpTrainer"}, {"id": "GEPA-Beam", "params_variants": [{"gepa_iters": 1}]}],
    })
    s = BenchRunner(cfg).run()
    return runs / s.run_id


def test_rows_metrics_and_columns(mo_run):
    rows = load_job_rows(mo_run)
    assert len(rows) == 8
    cols = numeric_columns(rows)
    assert "score_val" in cols and "metric:base_loss" in cols and "metric:reg_loss" in cols
    assert {r["selection"] for r in rows if r["task_id"] == "internal:multiobjective_convex" and r["status"] == "ok"} \
        == {"objective_config:pareto"}


def test_pareto_rows_on_metrics(mo_run):
    rows = [r for r in load_job_rows(mo_run) if r["task_id"] == "internal:multiobjective_convex"]
    pr = pareto_rows(rows, ["metric:base_loss", "metric:reg_loss"], minimize=["metric:base_loss", "metric:reg_loss"])
    assert pr and pr[0]["on_front"] is True
    assert all(not r["on_front"] for r in pr[[r["on_front"] for r in pr].count(True):])


def test_paired_and_refusals(mo_run):
    rows = load_job_rows(mo_run)
    num = [r["job_id"] for r in rows if r["task_id"] == "internal:numeric_param"]
    conv = [r["job_id"] for r in rows if r["task_id"] == "internal:multiobjective_convex"]
    res = paired_jobs(mo_run, num[0], num[1], "val_final")
    assert res["n"] == 1 and res["task_id"] == "internal:numeric_param"
    assert "different tasks" in paired_jobs(mo_run, num[0], conv[0])["error"]
    assert "no per-example" in paired_jobs(mo_run, num[0], num[1], "test")["error"]


def test_warning_rows_show_gepa_fallback(mo_run):
    try:
        import opto.features.gepa.gepa_algorithms  # noqa: F401
        pytest.skip("opto.features.gepa installed: no fallback to report")
    except Exception:
        pass
    w = warning_rows(mo_run)
    assert {x["check"] for x in w} == {"trainer_fallback"}
    assert all(x["trainer_id"] == "GEPA-Beam" for x in w)


def test_external_run_is_comparable(tmp_path):
    w = ExternalRunWriter(tmp_path, run_id="ext")
    ev = lambda a, b: {"val_initial": {"per_example": a}, "val_final": {"per_example": b}}  # noqa: E731
    j1 = w.add_job(task_id="t", trainer_id="auto", score_val_initial=0.5, score_val_final=0.6,
                   evaluation=ev([0, 1, 0, 1], [1, 1, 0, 1]))
    j2 = w.add_job(task_id="t", trainer_id="human", score_val_initial=0.5, score_val_final=0.75,
                   evaluation=ev([0, 1, 0, 1], [1, 1, 1, 1]))
    w.finalize()
    res = paired_jobs(tmp_path / "ext", j1, j2)
    assert res["wins"] == 1 and res["losses"] == 0 and res["ties"] == 3


@pytest.mark.parametrize(("task", "unit", "plural"), [
    ("dea:custom", "Document", "documents"),
    ("hf:bbeh_eight/dyck_languages", "Question", "questions"),
    ("hf:bbeh/boolean_expressions", "Question", "questions"),
    ("hf:bbeh_horizon/boardgame_qa", "Question", "questions"),
    ("internal:multiobjective_bbeh", "Question", "questions"),
    ("llm4ad:circle_packing", "Instance", "instances"),
    ("internal:rag_research_team", "Query", "queries"),
    ("game:demo", "Episode", "episodes"),
    ("custom:dea:demo", "Example", "examples"),
    ("hf:bbeh_fake", "Example", "examples"),
    ("", "Example", "examples"),
])
def test_case_presentation(task: str, unit: str, plural: str) -> None:
    """Derive the vocabulary from the task while keeping raw scores and escaping external IDs."""
    from trace_bench.ui.compare import comparison_label, initial_vs_final

    before = {"dataset": "validate_dataset", "example_ids": ["<script>", "b", "c"], "per_example": [0, 1, None]}
    after = {**before, "example_ids": ["b", "c", "<script>"], "per_example": [0.75, 1, 1]}
    chart = initial_vs_final({"task_id": task}, {"val_initial": before, "val_final": after,
                                                "selection": {"chosen": "initial"}})
    assert comparison_label(task) == f"Compare {plural}"
    assert f"<th>{unit}</th>" in chart and "Initial → final" in chart
    assert "&lt;script&gt;" in chart and "<script>" not in chart
    assert "1 excluded" in chart and "+0.375" in chart and "-0.25" in chart
    assert "1 win, 0 ties, 1 loss" in chart
    assert chart.count('class="tb-axis"') == 2 and "Calls Δ" not in chart


@pytest.mark.parametrize("part", [None, [], {"score": 0.7}, {"per_example": [None], "example_ids": ["x"],
                                                               "dataset": "validation"}])
def test_inspector_never_substitutes_test_scores(part: Any) -> None:
    """A missing or invalid final record cannot turn held-out data into apparent progress."""
    from trace_bench.ui.compare import initial_vs_final

    test = {"per_example": [1], "example_ids": ["private"], "dataset": "validation"}
    chart = initial_vs_final({"task_id": "dea:demo"}, {"val_initial": part, "val_final": part, "test": test})
    assert "unavailable" in chart and "private" not in chart and "<table" not in chart


def test_tab_builds(tmp_path: Path) -> None:
    """Exercise comparison defaults, rendered data and reset paths through the actual Gradio callbacks."""
    pytest.importorskip("gradio")
    from trace_bench.ui import build_ui

    writer = ExternalRunWriter(tmp_path, run_id="paired")
    for task, value in [("hf:bbeh", 0), ("dea:demo", 1), ("hf:bbeh", 1)]:
        part = {"dataset": "validation", "example_ids": ["a"], "per_example": [value]}
        writer.add_job(task_id=task, trainer_id=f"trainer{value}", score_val_initial=0, score_val_final=value,
                       evaluation={"val_initial": {**part, "per_example": [0]}, "val_final": part})
    writer.finalize()
    demo = build_ui(str(tmp_path))
    assert demo is not None
    run = str(tmp_path / "paired")
    handlers = {dep.fn.__name__: dep.fn for dep in demo.fns.values() if hasattr(dep.fn, "__name__")}
    jobs = {row["task_id"] + row["trainer_id"]: row["job_id"] for row in load_job_rows(run)}
    a, b = jobs["hf:bbehtrainer0"], jobs["hf:bbehtrainer1"]
    other = jobs["dea:demotrainer1"]
    defaults = handlers["_load"](run, str(tmp_path))
    assert defaults[3].value == a and defaults[4].value == b
    assert defaults[-3:] == ("Compare questions", "", None)
    assert handlers["_load"]("", str(tmp_path))[-3:] == ("Compare examples", "", None)
    assert "<th>Question</th>" in handlers["_load_job"](str(tmp_path), run, b)[-1]
    assert handlers["_load_job"](str(tmp_path), run, "")[-1] == ""
    chart, stats = handlers["_compare_jobs"](run, a, b, "val_final")
    assert "<th>Question</th>" in chart and "+1" in chart and stats["wins"] == 1
    assert "cases" not in stats
    for args in [(run, a, other, "val_final"), (run, a, b, "test"), ("", a, b, "val_final")]:
        error, stats = handlers["_compare_jobs"](*args)
        assert "<table" not in error and "error" in stats
    assert handlers["_reset_comparison"](run, other) == ("Compare documents", "", None)
    assert handlers["_reset_comparison"]("", None) == ("Compare examples", "", None)
