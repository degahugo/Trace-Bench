"""Run source selection, saved artifacts and resume behavior in the UI."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from trace_bench.ui.app import (
    _dropdown_choices,
    _resume_run,
    _rows_to_table,
    _unified_run,
)
from trace_bench.ui.discovery import discover_runs, load_job_details, load_run_summary

_CONFIG = """\
mode: stub
seeds: [123]
max_workers: 1
resume: auto
tasks:
  - id: internal:numeric_param
trainers:
  - id: PrioritySearch
    params_variants:
      - ps_steps: 1
        ps_batches: 1
"""


@pytest.mark.parametrize(
    "editor, upload, source, expected",
    [
        (True, True, "", "editor"),
        (False, True, "", "upload"),
        (False, False, "", "picker"),
        (True, False, "picker", "picker"),
    ],
    ids=["editor_priority", "upload_second_priority", "picker_fallback", "explicit_picker"],
)
def test_unified_run_source(tmp_path: Path, editor: bool, upload: bool, source: str, expected: str) -> None:
    """Verify the exact configuration dispatched even when multiple sources are available."""
    picked = tmp_path / "picked.yaml"
    uploaded = tmp_path / "uploaded.yaml"
    if expected == "picker":
        picked.write_text(_CONFIG + "run_id: picker\n", encoding="utf-8")
    if expected == "upload":
        uploaded.write_text(_CONFIG + "run_id: upload\n", encoding="utf-8")

    with patch("trace_bench.ui.app._run_config", return_value=("ok", "run-123")) as run:
        result = _unified_run(
            runs_dir_text=str(tmp_path),
            tasks_root=".",
            editor_text=_CONFIG + "run_id: editor\n" if editor else "",
            uploaded=SimpleNamespace(name=str(uploaded)) if upload else None,
            config_path=str(picked),
            config_source=source,
            job_timeout=0,
        )
    assert result == ("ok", "run-123")
    run.assert_called_once()
    assert run.call_args.args[0].run_id == expected


def test_unified_run_no_config() -> None:
    """Reject launches with no source."""
    log, run_id = _unified_run("runs", ".", "", None, "", job_timeout=0)
    assert "No config" in log
    assert run_id == ""


def test_unified_run_rejects_negative_max_workers() -> None:
    """Reject invalid worker counts."""
    log, run_id = _unified_run("runs", ".", _CONFIG, None, "", max_workers=-1, job_timeout=0)
    assert "Invalid input:" in log and "max_workers" in log
    assert run_id == ""


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a minimal JSON artifact with the expected directory layout."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    """Create one saved run shared by the discovery and resume scenarios."""
    path = tmp_path / "runs" / "20260219-000000-deadbeef"
    (path / "meta").mkdir(parents=True)
    (path / "meta" / "config.snapshot.yaml").write_text(_CONFIG, encoding="utf-8")
    _write_json(path / "summary.json", {"counts": {"ok": 1, "failed": 0, "skipped": 0}, "total_jobs": 1})
    return path


def test_discover_runs_and_load_summary(run_dir: Path) -> None:
    runs_dir = run_dir.parent
    _write_json(run_dir / "meta" / "manifest.json", {"run_id": run_dir.name, "generated_at": "x", "jobs": []})
    (run_dir / "results.csv").write_text(
        "run_id,job_id,task_id,suite,trainer_id,seed,status,score_initial,score_final,score_best,time_seconds,resolved_trainer_kwargs,resolved_optimizer_kwargs,eval_kwargs,feedback,tb_logdir\n"
        f"{run_dir.name},job123,internal:numeric_param,internal,PrioritySearch,123,ok,0,0,0,0.1,{{}},{{}},{{}},ok,jobs/job123/tb\n",
        encoding="utf-8",
    )
    _write_json(run_dir / "jobs" / "job123" / "job_meta.json", {"job_id": "job123", "status": "ok"})
    _write_json(run_dir / "jobs" / "job123" / "results.json", {"job_id": "job123", "status": "ok"})
    (run_dir / "jobs" / "job123" / "events.jsonl").write_text("{}", encoding="utf-8")

    runs = discover_runs(runs_dir)
    assert len(runs) == 1
    assert runs[0].run_id == run_dir.name

    summary = load_run_summary(run_dir)
    assert summary["summary"]["total_jobs"] == 1
    assert len(summary["results_rows"]) == 1

    job = load_job_details(run_dir, "job123")
    assert job["job_meta"]["status"] == "ok"


def test_rows_to_table_stringifies_nested_values() -> None:
    rows = [
        {"job_id": "j1", "status": "ok", "payload": {"a": 1}},
        {"job_id": "j2", "status": "failed", "payload": ["x", 2]},
    ]
    headers, data = _rows_to_table(rows)
    assert headers == ["job_id", "status", "payload"]
    assert data[0][2] == '{"a": 1}'
    assert data[1][2] == '["x", 2]'


def test_dropdown_choices_collects_unique_sorted_values() -> None:
    rows = [
        {"suite": "llm4ad"},
        {"suite": "internal"},
        {"suite": "llm4ad"},
        {"suite": ""},
    ]
    assert _dropdown_choices(rows, "suite") == ["", "internal", "llm4ad"]


@pytest.mark.parametrize("new_run_id", [False, True], ids=["preserve_run_id", "new_run_id"])
def test_resume_run_id(run_dir: Path, new_run_id: bool) -> None:
    """Only request a fresh ID when the operator explicitly asks for a new run."""
    expected = "new-run-xyz" if new_run_id else run_dir.name
    with patch("trace_bench.ui.app.BenchRunner") as runner:
        runner.return_value.run.return_value = SimpleNamespace(run_id=expected, results=[])
        log, run_id = _resume_run(str(run_dir.parent), ".", run_id=run_dir.name, new_run_id=new_run_id)
    cfg = runner.call_args.args[0]
    assert cfg.run_id == (None if new_run_id else run_dir.name)
    assert cfg.resume == "auto"
    assert "Resume incomplete" in log and "no results" in log
    assert run_id == expected


def test_resume_no_run_selected() -> None:
    """Resume with no run_id returns error."""
    log, run_id = _resume_run(
        runs_dir_text="runs",
        tasks_root=".",
        run_id="",
        new_run_id=False,
    )
    assert "No run selected" in log
    assert run_id == ""


def test_resume_missing_config_snapshot(tmp_path: Path) -> None:
    """Resume with missing config snapshot returns error."""
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "broken-run"
    run_dir.mkdir(parents=True, exist_ok=True)
    # No config.snapshot.yaml created

    log, run_id = _resume_run(
        runs_dir_text=str(runs_dir),
        tasks_root=".",
        run_id="broken-run",
        new_run_id=False,
    )
    assert "No config snapshot" in log
    assert run_id == ""
