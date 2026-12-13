"""Verify the artifact tree and the consistency of job metadata."""

import json
from pathlib import Path

from trace_bench.config import RunConfig, load_config
from trace_bench.runner import BenchRunner


def _run_in(cfg: RunConfig, tmp_path: Path) -> Path:
    """Run the supplied experiment and locate its collected artifacts."""
    cfg.runs_dir = str(tmp_path / "runs")
    summary = BenchRunner(cfg).run()
    return Path(cfg.runs_dir) / summary.run_id


def test_artifacts_layout(tmp_path: Path) -> None:
    run_dir = _run_in(load_config("configs/smoke.yaml"), tmp_path)
    assert (run_dir / "meta" / "config.snapshot.yaml").exists()
    assert (run_dir / "meta" / "env.json").exists()
    assert (run_dir / "meta" / "git.json").exists()
    assert (run_dir / "meta" / "manifest.json").exists()
    assert (run_dir / "results.csv").exists()
    assert (run_dir / "summary.json").exists()

    jobs_dir = run_dir / "jobs"
    job_dirs = [p for p in jobs_dir.iterdir() if p.is_dir()]
    assert job_dirs, "expected at least one job directory"
    job_dir = job_dirs[0]
    assert (job_dir / "job_meta.json").exists()
    assert (job_dir / "results.json").exists()
    assert (job_dir / "events.jsonl").exists()
    assert (job_dir / "tb").exists()


def test_manifest_matches_job_meta(tmp_path: Path) -> None:
    cfg = RunConfig.from_dict(
        {
            "mode": "stub",
            "seeds": [123],
            "tasks": [
                {"id": "internal:numeric_param"},
                {"id": "trace_examples:greeting_stub"},
            ],
            "trainers": [
                {"id": "PrioritySearch", "params_variants": [{"threads": 2}]},
                {"id": "GEPA-Base", "params_variants": [{"gepa_iters": 1}]},
            ],
        }
    )
    run_dir = _run_in(cfg, tmp_path)
    manifest = json.loads((run_dir / "meta" / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["jobs"], "expected manifest jobs"
    for entry in manifest["jobs"]:
        if entry.get("status") == "not_executed":
            continue
        job_meta_path = run_dir / "jobs" / entry["job_id"] / "job_meta.json"
        assert job_meta_path.exists()
        job_meta = json.loads(job_meta_path.read_text(encoding="utf-8"))
        assert entry["raw_params"] == job_meta["raw_params"]
        assert entry["resolved_trainer_kwargs"] == job_meta["resolved_trainer_kwargs"]
        assert entry["resolved_optimizer_kwargs"] == job_meta["resolved_optimizer_kwargs"]
        assert entry["resolved_guide_kwargs"] == job_meta["resolved_guide_kwargs"]
        assert entry["resolved_logger_kwargs"] == job_meta["resolved_logger_kwargs"]
        assert entry["eval_kwargs"] == job_meta["eval_kwargs"]
