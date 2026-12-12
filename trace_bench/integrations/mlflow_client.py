"""Optional MLflow mirror of completed Trace-Bench artifacts."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trace_bench.artifacts import sanitize_for_json

logger = logging.getLogger(__name__)


@dataclass
class MLflowRunContext:
    run_id: str
    active_run_id: str
    run_dir: Path
    client: Any

    def owns_active_run(self) -> bool:
        """Never send data to or terminate a run opened by another caller."""
        active = self.client.active_run()
        if active is not None and active.info.run_id == self.active_run_id:
            return True
        logger.warning("MLflow parent changed. Skipping telemetry for this run.")
        return False


def _warn(operation: str, exc: Exception) -> None:
    """Backend exception messages may contain tracking credentials."""
    logger.warning("MLflow %s failed (%s)", operation, type(exc).__name__)


def log_run_start(
    run_dir: str | Path,
    config_snapshot: dict[str, Any],
    env_json: dict[str, Any] | None = None,
    git_json: dict[str, Any] | None = None,
) -> MLflowRunContext | None:
    """Start a parent only when explicitly configured and no caller owns the session."""
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        return None
    ctx = None
    try:
        import mlflow

        if mlflow.active_run() is not None or os.getenv("MLFLOW_RUN_ID"):
            logger.warning("MLflow already has a caller-owned run. Skipping the benchmark mirror.")
            return None
        mlflow.set_tracking_uri(uri)
        path = Path(run_dir)
        active = mlflow.start_run(run_name=path.name)
        ctx = MLflowRunContext(path.name, active.info.run_id, path, mlflow)
        mlflow.set_tag("trace_bench.run_id", path.name)
        mlflow.set_tag("trace_bench.run_dir", str(path))
        for key, value in sanitize_for_json(config_snapshot).items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                mlflow.log_param(f"cfg.{key}", value)
        return ctx
    except Exception as exc:
        _warn("startup", exc)
        log_run_end(ctx, None)
        return None


def log_job_result(
    ctx: MLflowRunContext | None, job_meta: dict[str, Any], results_row: dict[str, Any]
) -> None:
    """Log each job as a nested run under the already active parent."""
    if ctx is None:
        return
    try:
        if not ctx.owns_active_run():
            return
        mlflow = ctx.client
        job_id = job_meta.get("job_id") or results_row.get("job_id") or "unknown"
        with mlflow.start_run(run_name=f"job:{job_id}", nested=True):
            mlflow.set_tag("trace_bench.parent_run_id", ctx.run_id)
            for key in ("job_id", "task_id", "trainer_id", "suite"):
                mlflow.set_tag(f"trace_bench.{key}", str(job_meta.get(key) or results_row.get(key) or ""))
            for key in ("score_val_initial", "score_val_final", "score_val", "score_test", "time_seconds"):
                value = results_row.get(key)
                if isinstance(value, (int, float)):
                    mlflow.log_metric(key, float(value))
            mlflow.log_param("status", str(results_row.get("status") or job_meta.get("status") or ""))
            for key in ("resolved_trainer_kwargs", "resolved_optimizer_kwargs"):
                mlflow.log_param(key, json.dumps(sanitize_for_json(job_meta.get(key) or {}), sort_keys=True))
    except Exception as exc:
        _warn("job logging", exc)


def log_run_end(ctx: MLflowRunContext | None, summary_json: dict[str, Any] | None) -> None:
    """Upload finalized artifacts on success and close the parent on either exit."""
    if ctx is None:
        return
    try:
        if not ctx.owns_active_run():
            return
        mlflow = ctx.client
        if summary_json is None:
            mlflow.end_run(status="FAILED")
            return
        try:
            for rel in (
                "meta/config.snapshot.yaml",
                "meta/manifest.json",
                "results.csv",
                "summary.json",
                "meta/env.json",
                "meta/git.json",
            ):
                try:
                    mlflow.log_artifact(str(ctx.run_dir / rel), artifact_path="trace_bench")
                except Exception as exc:
                    _warn(f"upload of {rel}", exc)
            for key, value in (summary_json.get("counts") or {}).items():
                if isinstance(value, int):
                    mlflow.log_metric(f"run.count_{key}", float(value))
        finally:
            mlflow.end_run()
    except Exception as exc:
        _warn("finalization", exc)


__all__ = ["MLflowRunContext", "log_run_start", "log_job_result", "log_run_end"]
