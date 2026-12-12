"""Harbor CLI wrapper for Terminal-Bench evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import math
import os
import shutil
import subprocess
import time


@dataclass
class HarborEvalResult:
    score: float | None
    status: str
    job_dir: Path
    trial_dir: Optional[Path]
    job_result: Dict[str, Any]
    trial_result: Dict[str, Any]
    trajectory_path: Optional[Path]
    stdout: str
    stderr: str
    cmd: List[str]


def harbor_available() -> bool:
    return shutil.which("harbor") is not None


def default_env_type() -> str:
    """Prefer Daytona when an API key is present (useful for Colab)."""

    return "daytona" if os.environ.get("DAYTONA_API_KEY") else "docker"


def build_harbor_cmd(
    *,
    job_name: str,
    jobs_dir: Path,
    model_name: str,
    env_type: str,
    task_name: str,
    dataset: Optional[str] = None,
    task_path: Optional[Path] = None,
    agent_name: Optional[str] = None,
    agent_import_path: Optional[
        str
    ] = "trace_bench.terminal_bench.agent:TraceBenchTerminus2",
    agent_kwargs: Optional[Dict[str, Any]] = None,
    n_concurrent: int = 1,
    quiet: bool = True,
    extra_env: Optional[Dict[str, str]] = None,
) -> Tuple[List[str], Dict[str, str]]:
    """Return (cmd, env) for `harbor run`.

    Exactly one of (dataset, task_path) must be provided.
    """

    if (dataset is None) == (task_path is None):
        raise ValueError("Provide exactly one of dataset or task_path")

    cmd: List[str] = [
        "harbor",
        "run",
        "--job-name",
        job_name,
        "--jobs-dir",
        str(jobs_dir),
    ]

    if task_path is not None:
        cmd += ["--path", str(task_path)]
    else:
        cmd += [
            "--dataset",
            str(dataset),
            # Current Harbor docs expose this as --task-name / -t.
            # Older internal builds may have accepted --include-task-name, but
            # using the public CLI name makes this adapter less brittle.
            "--task-name",
            task_name,
            "--n-tasks",
            "1",
        ]

    if agent_name:
        cmd += ["--agent", agent_name]
    cmd += ["--model", model_name]
    if agent_import_path:
        cmd += ["--agent-import-path", agent_import_path]

    for k, v in (agent_kwargs or {}).items():
        cmd += ["--agent-kwarg", f"{k}={v}"]

    cmd += ["--env", env_type]
    cmd += ["--n-concurrent", str(int(n_concurrent))]

    if quiet:
        cmd += ["--quiet"]

    env = dict(os.environ)
    env.update(extra_env or {})
    return cmd, env


def _trial_dirs(job_dir: Path) -> list[Path]:
    """Collect trial directories from both known layouts without guessing by date."""
    if not job_dir.is_dir():
        return []
    trials = [
        p for p in job_dir.iterdir()
        if p.is_dir() and p.name != "trials" and (p.name.startswith("trial") or (p / "result.json").is_file())
    ]
    root = job_dir / "trials"
    if root.is_dir():
        trials.extend(p for p in root.iterdir() if p.is_dir())
    return trials


def _read_json(path: Path) -> Dict[str, Any]:
    """Use an empty record to signal a missing or malformed Harbor result."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _run_harbor_subprocess(
    cmd: List[str],
    *,
    env: Dict[str, str],
    timeout_seconds: Optional[float],
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd, text=True, capture_output=True, env=env, timeout=timeout_seconds
        )
    except subprocess.TimeoutExpired as exc:
        stdout = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        stderr = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        if stderr:
            stderr += "\n"
        stderr += f"Harbor CLI timed out after {timeout_seconds} seconds"
        return subprocess.CompletedProcess(
            cmd, returncode=124, stdout=stdout, stderr=stderr
        )


def _extract_score(job_result: dict[str, Any], trial_result: dict[str, Any]) -> float | None:
    """Read an unambiguous verifier reward or a legacy scalar, including zero."""
    for record in (trial_result, job_result):
        if "verifier_result" in record:
            verifier = record["verifier_result"]
            rewards = verifier.get("rewards") if isinstance(verifier, dict) else None
            if not isinstance(rewards, dict) or set(rewards) != {"reward"}:
                return None
            value = rewards["reward"]
        else:
            keys = ("score", "reward", "resolved", "success", "passed", "verified", "ok")
            values = [obj[k] for obj in (record, record.get("summary")) if isinstance(obj, dict)
                      for k in keys if k in obj]
            if not values:
                continue
            value = values[0]
            if isinstance(value, str):
                if value.lower() in {"true", "ok", "pass", "passed", "success"}:
                    return 1.0
                if value.lower() in {"false", "fail", "failed"}:
                    return 0.0
        try:
            score = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return score if math.isfinite(score) else None
    return None


def _completed(record: dict[str, Any]) -> bool:
    """Check current and legacy progress counters for a single successful trial."""
    if record.get("exception_info") or str(record.get("status", "ok")).lower() not in {
        "ok", "success", "completed", "finished", "succeeded",
    }:
        return False
    stats = record.get("stats", {})
    if not isinstance(stats, dict) or record.get("n_total_trials", 1) != 1:
        return False
    errors = ("n_errors", "n_errored_trials", "n_cancelled_trials", "n_pending_trials", "n_running_trials")
    return (all(stats.get(key, 0) in (0, "0") for key in errors)
            and stats.get("n_completed_trials", 1) in (1, "1"))


def run_harbor_eval(
    *,
    job_name: str,
    jobs_dir: Path,
    model_name: str,
    env_type: str,
    task_name: str,
    dataset: Optional[str] = None,
    task_path: Optional[Path] = None,
    agent_name: Optional[str] = None,
    agent_import_path: Optional[
        str
    ] = "trace_bench.terminal_bench.agent:TraceBenchTerminus2",
    agent_kwargs: Optional[Dict[str, Any]] = None,
    n_concurrent: int = 1,
    quiet: bool = True,
    timeout_seconds: Optional[float] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> HarborEvalResult:
    if not harbor_available():
        raise RuntimeError(
            "Harbor CLI not found on PATH. Install Harbor or ensure the `harbor` "
            "binary is available before running Terminal-Bench tasks."
        )

    jobs_dir.mkdir(parents=True, exist_ok=True)

    cmd, env = build_harbor_cmd(
        job_name=job_name,
        jobs_dir=jobs_dir,
        model_name=model_name,
        env_type=env_type,
        task_name=task_name,
        dataset=dataset,
        task_path=task_path,
        agent_name=agent_name,
        agent_import_path=agent_import_path,
        agent_kwargs=agent_kwargs,
        n_concurrent=n_concurrent,
        quiet=quiet,
        extra_env=extra_env,
    )

    start = time.monotonic()
    parser_diagnostic = ""
    proc = _run_harbor_subprocess(cmd, env=env, timeout_seconds=timeout_seconds)

    # Retry only a CLI parser rejection, before any agent can have run.
    message = (proc.stderr or "").lower()
    parser_error = proc.returncode == 2 and any(
        text in message for text in ("no such option", "unrecognized arguments", "unknown option")
    )
    remaining = None if timeout_seconds is None else timeout_seconds - (time.monotonic() - start)
    if (parser_error and dataset is not None and task_path is None and "--task-name" in cmd
            and ("--task-name" in message or message.strip() == "no such option")
            and (remaining is None or remaining > 0)):
        parser_diagnostic = (proc.stderr or "").strip() + "\n"
        cmd = list(cmd)
        cmd[cmd.index("--task-name")] = "--include-task-name"
        proc = _run_harbor_subprocess(cmd, env=env, timeout_seconds=remaining)

    elapsed = time.monotonic() - start

    job_dir = jobs_dir / job_name
    trials = _trial_dirs(job_dir)
    trial_dir = trials[0] if len(trials) == 1 else None
    job_result = _read_json(job_dir / "result.json")
    embedded = job_result.get("trial_results", [])
    trial_result: Dict[str, Any] = {}
    trajectory_path: Optional[Path] = None
    if trial_dir is not None:
        trial_result = _read_json(trial_dir / "result.json")
        trajectory_path = next(trial_dir.glob("**/trajectory.json"), None)
    elif isinstance(embedded, list) and len(embedded) == 1 and isinstance(embedded[0], dict):
        trial_result = embedded[0]

    score = _extract_score(job_result, trial_result)
    reason = None
    if not job_result:
        reason = "harbor_failed_without_job_result"
    elif proc.returncode:
        reason = "harbor_cli_failed"
    elif len(trials) > 1 or not isinstance(embedded, list) or len(embedded) > 1:
        reason = "ambiguous_harbor_trials"
    elif (trial_dir or embedded) and not trial_result:
        reason = "invalid_harbor_trial"
    elif trial_result.get("task_name", task_name) != task_name:
        reason = "unexpected_harbor_task"
    elif not _completed(job_result) or not _completed(trial_result):
        reason = "harbor_evaluation_failed"
    elif score is None:
        reason = "missing_or_invalid_harbor_reward"

    if not reason and trial_dir and embedded:
        inline = embedded[0]
        if (not isinstance(inline, dict) or not _completed(inline)
                or inline.get("task_name", task_name) != task_name
                or _extract_score({}, inline) != score):
            reason = "conflicting_harbor_trials"

    diagnostics: dict[str, Any] = {"wall_seconds": elapsed, "returncode": proc.returncode}
    if reason:
        diagnostics["failure_reason"] = reason
    job_result["trace_bench"] = diagnostics

    return HarborEvalResult(
        score=None if reason else score,
        status="failed" if reason else "ok",
        job_dir=job_dir,
        trial_dir=trial_dir,
        job_result=job_result,
        trial_result=trial_result,
        trajectory_path=trajectory_path,
        stdout=proc.stdout,
        stderr=parser_diagnostic + proc.stderr,
        cmd=cmd,
    )


__all__ = [
    "HarborEvalResult",
    "harbor_available",
    "default_env_type",
    "build_harbor_cmd",
    "run_harbor_eval",
]
