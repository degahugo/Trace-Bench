"""Failure-path contracts for optional Harbor and MLflow integrations."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from trace_bench import runner
from trace_bench.integrations import mlflow_client as tracking
from trace_bench.terminal_bench import harbor_runner as harbor
from trace_bench.terminal_bench import task as terminal

from .test_review_runner import config, read


def evaluate(
    root: Path, job: Any, trial: Any = None, folder: str = "task__abc", code: int = 0
) -> harbor.HarborEvalResult:
    """Supply realistic Harbor output files while keeping all agent calls offline."""
    directory = root / "requested"
    directory.mkdir()
    (directory / "result.json").write_text(json.dumps(job))
    if trial is not None:
        trial_dir = directory / folder
        trial_dir.mkdir(parents=True)
        (trial_dir / "result.json").write_text(trial if isinstance(trial, str) else json.dumps(trial))
    proc = SimpleNamespace(returncode=code, stdout="", stderr="")
    with (
        patch.object(harbor, "harbor_available", return_value=True),
        patch.object(harbor, "_run_harbor_subprocess", return_value=proc),
    ):
        return harbor.run_harbor_eval(
            job_name="requested",
            jobs_dir=root,
            model_name="fake",
            env_type="fake",
            task_name="task",
            dataset="bench",
        )


@pytest.mark.parametrize("folder", ["task__abc", "trials/abc", "trial-1"])
@pytest.mark.parametrize("reward", [0, 1, 0.25])
def test_37_verified_rewards(tmp_path: Path, folder: str, reward: float) -> None:
    """Harbor 0.6 verifier rewards include genuine zeros and partial scores."""
    trial = {"verifier_result": {"rewards": {"reward": reward}}, "exception_info": None}
    result = evaluate(tmp_path, {"stats": {"n_completed_trials": 1, "n_errored_trials": 0}}, trial, folder)
    assert result.status == "ok" and result.score == reward
    assert result.trial_dir == tmp_path / "requested" / folder


def test_37_installed_harbor_schema(tmp_path: Path) -> None:
    """Serialize a real installed verifier and progress record when available."""
    verifier = pytest.importorskip("harbor.models.verifier.result")
    job = pytest.importorskip("harbor.models.job.result")
    trial = {"verifier_result": verifier.VerifierResult(rewards={"reward": 1}).model_dump(mode="json")}
    stats = job.JobStats(n_completed_trials=1).model_dump(mode="json")
    result = evaluate(tmp_path, {"stats": stats, "trial_results": [trial]})
    assert result.status == "ok" and result.score == 1


@pytest.mark.parametrize(
    ("job", "trial"),
    [
        ({}, None),
        (["invalid"], None),
        ({"score": "NaN"}, None),
        ({"reward": float("inf")}, None),
        ({"score": 1}, "{"),
        ({"score": 1}, []),
        ({"score": 1}, {"exception_info": {"exception_type": "Error"}}),
        ({"score": 1, "stats": {"n_errors": 1}}, None),
        ({"score": 1, "stats": {"n_errored_trials": "bad"}}, None),
        ({"stats": {"n_cancelled_trials": 1}}, {"score": 1}),
        ({"status": "failed", "score": 1}, None),
        ({"score": 1, "stats": {"n_completed_trials": 0}}, None),
        ({"score": 1, "trial_results": [{"exception_info": {"exception_type": "Error"}}]}, None),
        ({"stats": {}}, {"score": 1, "task_name": "wrong"}),
        ({"stats": {}}, {"reward": 1, "status": "failed"}),
        ({"trial_results": [{"score": 1}, {"score": 0}]}, None),
        ({"stats": {}}, {"verifier_result": {"rewards": {"other": 1}}}),
        ({"stats": {}}, {"verifier_result": {"rewards": {"reward": 1, "other": 0}}}),
        ({"stats": {}}, {"verifier_result": {"rewards": None}, "success": True}),
    ],
)
def test_37_failed_or_unrecognized_is_not_a_score(tmp_path: Path, job: Any, trial: Any) -> None:
    """Malformed diagnostics must fail cleanly even with a fallback score."""
    result = evaluate(tmp_path, job, trial)
    assert result.status == "failed" and result.job_result["trace_bench"]["failure_reason"]


@pytest.mark.parametrize("job", [{"score": 0}, {"summary": {"reward": "0"}}, {"success": False}])
def test_37_legacy_valid_zero(tmp_path: Path, job: dict[str, Any]) -> None:
    """Preserve existing explicit zero formats."""
    result = evaluate(tmp_path, job)
    assert result.status == "ok" and result.score == 0


def test_37_do_not_reuse_another_job(tmp_path: Path) -> None:
    """A concurrent job's reward must never be selected by modification time."""
    old = tmp_path / "other"
    old.mkdir()
    (old / "result.json").write_text('{"score":1}')
    with (
        patch.object(harbor, "harbor_available", return_value=True),
        patch.object(
            harbor, "_run_harbor_subprocess", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")
        ),
    ):
        result = harbor.run_harbor_eval(
            job_name="missing",
            jobs_dir=tmp_path,
            model_name="fake",
            env_type="fake",
            task_name="task",
            dataset="bench",
        )
    assert result.status == "failed" and result.job_dir == tmp_path / "missing"


def test_37_failed_feedback_keeps_diagnostics(tmp_path: Path) -> None:
    """A nonzero process exit cannot enter the validation mean as a legitimate zero."""
    result = evaluate(tmp_path, {"score": 1}, code=2)
    guide = terminal.TerminalBenchGuide(eval_kwargs={"harbor_model": "fake"})
    guide.set_trace_bench_context(mode="real", artifacts_dir=tmp_path)
    with (
        patch.object(terminal, "run_harbor_eval", return_value=result),
        pytest.raises(RuntimeError, match="Harbor"),
    ):
        guide.get_feedback("task", "prompt", None)
    assert (
        read(next((tmp_path / "terminal_bench").glob("*.job_result.json")))["trace_bench"]["returncode"] == 2
    )


@pytest.fixture
def ml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MagicMock:
    """Inject an isolated tracking backend without importing optional MLflow."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "tracking").as_uri())
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    client = MagicMock()
    client.active_run.return_value = None

    def start(**kwargs: Any) -> MagicMock:
        """Model the fluent API leaving its parent active between child contexts."""
        active = MagicMock()
        if not kwargs.get("nested"):
            active.info.run_id = "parent"
            client.active_run.return_value = active
        return active

    client.start_run.side_effect = start
    monkeypatch.setitem(sys.modules, "mlflow", client)
    return client


def test_57_final_only_and_nested_once(tmp_path: Path, ml: MagicMock) -> None:
    """Resumed runs must upload the final files, including all reused rows."""
    captured: dict[str, bytes] = {}

    def capture(file: str, artifact_path: str) -> None:
        """Read at upload time so stale content cannot pass."""
        assert artifact_path == "trace_bench"
        captured[Path(file).name] = Path(file).read_bytes()

    ml.log_artifact.side_effect = capture
    root = tmp_path / "audit"
    (root / "meta").mkdir(parents=True)
    (root / "summary.json").write_text("{}")
    (root / "meta" / "manifest.json").write_text('{"jobs":[]}')
    result = runner.BenchRunner(config(tmp_path, seeds=[1, 2], resume="none")).run()
    assert len(result.results) == 2
    for rel in (
        "meta/manifest.json",
        "results.csv",
        "summary.json",
        "meta/env.json",
        "meta/git.json",
        "meta/config.snapshot.yaml",
    ):
        assert captured[Path(rel).name] == (root / rel).read_bytes()
    assert ml.log_artifact.call_count == 6
    starts = [c.kwargs for c in ml.start_run.call_args_list]
    assert len(starts) == 3 and all(c.get("nested") for c in starts[1:])
    ml.end_run.assert_called_once()


@pytest.mark.parametrize("operation", ["start_run", "log_param", "log_artifact", "log_metric", "end_run"])
def test_57_tracking_faults_do_not_change_benchmark(
    tmp_path: Path, ml: MagicMock, operation: str, caplog: pytest.LogCaptureFixture
) -> None:
    """An unavailable backend emits a safe diagnostic without leaking server details."""
    getattr(ml, operation).side_effect = RuntimeError("private diagnostic detail")
    result = runner.BenchRunner(config(tmp_path)).run()
    assert result.results[0]["status"] == "ok"
    assert "mlflow" in caplog.text.lower() and "private diagnostic detail" not in caplog.text
    if operation != "start_run":
        ml.end_run.assert_called_once()


def test_57_interrupted_benchmark_ends_failed_parent(tmp_path: Path, ml: MagicMock) -> None:
    """Keep the original error and avoid uploading abandoned artifacts."""
    with (
        patch.object(runner, "write_summary", side_effect=OSError("interrupted")),
        pytest.raises(OSError, match="interrupted"),
    ):
        runner.BenchRunner(config(tmp_path)).run()
    ml.end_run.assert_called_once_with(status="FAILED")
    ml.log_artifact.assert_not_called()


def test_57_user_run_is_never_reopened_or_closed(tmp_path: Path, ml: MagicMock) -> None:
    """A caller-owned active run must survive benchmark telemetry."""
    ml.active_run.return_value = SimpleNamespace(info=SimpleNamespace(run_id="ambient"))
    ctx = tracking.log_run_start(tmp_path, {}, {}, {})
    tracking.log_run_end(ctx, {})
    ml.start_run.assert_not_called()
    ml.end_run.assert_not_called()


def test_57_installed_mlflow_two_jobs_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check persisted parents, nested runs, and finalized artifacts using a local MLflow store."""
    uri = (tmp_path / "tracking").as_uri()
    for key in ("MLFLOW_RUN_ID", "MLFLOW_EXPERIMENT_NAME", "MLFLOW_EXPERIMENT_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow = pytest.importorskip("mlflow")
    if mlflow.active_run() is not None:
        pytest.skip("caller has an active MLflow run")
    old_uri = mlflow.get_tracking_uri()
    try:
        mlflow.set_tracking_uri(uri)
        for resume in ("none", "auto"):
            result = runner.BenchRunner(config(tmp_path, seeds=[1, 2], resume=resume)).run()
            assert len(result.results) == 2 and mlflow.active_run() is None
        client = mlflow.MlflowClient(tracking_uri=uri)
        records = client.search_runs(["0"])
        parents = [r for r in records if r.data.tags.get("trace_bench.run_id") == "audit"]
        assert len(parents) == 2 and len(records) == 6
        for parent in parents:
            children = [r for r in records if r.data.tags.get("mlflow.parentRunId") == parent.info.run_id]
            assert len(children) == 2 and parent.data.metrics["run.count_ok"] == 2
            assert {r.data.tags["trace_bench.job_id"] for r in children} == {
                r["job_id"] for r in result.results
            }
            assert all("score_val" in r.data.metrics for r in children)
            assert all(r.info.status == "FINISHED" for r in [parent, *children])
            files = client.list_artifacts(parent.info.run_id, "trace_bench")
            assert len(files) == 6
            path = client.download_artifacts(parent.info.run_id, "trace_bench/summary.json")
            assert read(Path(path))["counts"]["ok"] == 2
    finally:
        mlflow.set_tracking_uri(old_uri)


def test_37_ambiguous_trial_directories(tmp_path: Path) -> None:
    """A single-example evaluation must not choose a trial based on timestamps."""
    with (
        patch.object(harbor, "harbor_available", return_value=True),
        patch.object(
            harbor, "_run_harbor_subprocess", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")
        ),
    ):
        for index in (0, 1):
            trial = tmp_path / "requested" / f"task__{index}"
            trial.mkdir(parents=True)
            (trial / "result.json").write_text(json.dumps({"score": index}))
        (tmp_path / "requested" / "result.json").write_text('{"stats": {}}')
        result = harbor.run_harbor_eval(
            job_name="requested",
            jobs_dir=tmp_path,
            model_name="fake",
            env_type="fake",
            task_name="task",
            dataset="bench",
        )
    assert result.status == "failed" and result.trial_dir is None


def test_57_changed_active_run_is_left_alone(tmp_path: Path, ml: MagicMock) -> None:
    """Changing the active run after startup must not redirect metrics or termination."""
    ctx = tracking.log_run_start(tmp_path, {}, {}, {})
    assert ctx is not None
    ml.active_run.return_value = SimpleNamespace(info=SimpleNamespace(run_id="new-user-run"))
    tracking.log_job_result(ctx, {}, {"job_id": "j", "score_val": 0.5})
    tracking.log_run_end(ctx, {"counts": {"ok": 1}})
    ml.log_metric.assert_not_called()
    ml.end_run.assert_not_called()


@pytest.mark.parametrize(
    "inline",
    [
        {"exception_info": {"exception_type": "WorkerError"}},
        {"verifier_result": {"rewards": {"reward": 0}}},
        {"task_name": "wrong", "score": 1},
    ],
)
def test_37_conflicting_inline_and_disk_trial(tmp_path: Path, inline: dict[str, Any]) -> None:
    """A passing directory must not hide contradictory job-level trial data."""
    result = evaluate(tmp_path, {"trial_results": [inline]}, {"score": 1, "task_name": "task"})
    assert result.status == "failed" and result.score is None
