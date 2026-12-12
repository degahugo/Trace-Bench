"""Write Trace-Bench run artifacts from an optimisation loop that BenchRunner did not run.

WHY THIS EXISTS
---------------
Not every optimisation fits ``BenchRunner``: a notebook that alternates
automatic steps and human choices, a GEPA ``optimize_anything`` call, an
ablation script. Such loops still benefit from Trace-Bench's artifact layout,
because "Browse Runs", "Job Inspector", the leaderboard and any analysis code
then work on them unchanged. This module writes exactly the layout BenchRunner
writes (same file names, same ``results.csv`` columns, same summary and
leaderboard builders), with atomic writes so a crash never leaves a half-written
JSON file.

Usage::

    from trace_bench.external_run import ExternalRunWriter

    with ExternalRunWriter("runs", label="human-in-the-loop") as run:
        run.add_job(task_id="mytask", trainer_id="OptoPrime+human", seed=0,
                    score_val_initial=0.41, score_val_final=0.52, score_test=0.49,
                    initial_state={"prompt": "..."}, best_state={"prompt": "..."},
                    history=[{"step": 1, "score": 0.47, "state": {...}}])
    # -> runs/<run_id>/ is now visible in the Trace-Bench UI.
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from trace_bench.artifacts import (
    JobArtifacts,
    RunArtifacts,
    atomic_write_text,
    write_csv,
    init_job_dir,
    init_run_dir,
    sanitize_for_json,
    write_env_json,
    write_git_json,
)
from trace_bench.results import (
    _num,
    AGGREGATE_COLUMNS,
    LEADERBOARD_COLUMNS,
    RESULT_COLUMNS,
    aggregate_results,
    variant_label,
    build_leaderboard_rows,
    build_results_csv_row,
    build_results_row,
    summarize_results,
)

__all__ = ["ExternalRunWriter", "atomic_write_text"]

_STATUSES = {"ok", "failed", "skipped", "budget_exceeded", "timeout"}


def _json_text(payload: Any) -> str:
    return json.dumps(sanitize_for_json(payload), indent=2, sort_keys=True, ensure_ascii=False)


def _yaml_text(payload: Any) -> str:
    try:
        import yaml  # type: ignore

        return yaml.safe_dump(sanitize_for_json(payload), sort_keys=True, allow_unicode=True)
    except Exception:
        return _json_text(payload)


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z"


def _best_of(si: Any, sf: Any) -> Any:
    """Select the greatest finite observation, retaining zero as a valid score."""
    return max((v for v in (_num(si), _num(sf)) if v is not None), default=None)


class ExternalRunWriter:
    """Create a Trace-Bench run directory and fill it job by job."""

    def __init__(
        self,
        runs_dir: str | os.PathLike,
        run_id: Optional[str] = None,
        *,
        label: str = "external",
        config: Optional[Dict[str, Any]] = None,
        tags: Iterable[str] = (),
        capture_env: bool = True,
    ) -> None:
        self.run_id = run_id or f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        if any(sep in self.run_id for sep in ("/", "\\")) or self.run_id in {"", ".", ".."}:
            raise ValueError(f"invalid run_id {self.run_id!r}")
        self.label = label
        self.tags = [str(t) for t in tags]
        self.artifacts: RunArtifacts = init_run_dir(str(runs_dir), self.run_id)
        self.rows: List[Dict[str, Any]] = []
        self.manifest_jobs: List[Dict[str, Any]] = []
        self._finalized = False
        snapshot = {"mode": "external", "label": label, "run_id": self.run_id, "tags": self.tags}
        snapshot.update(config or {})
        atomic_write_text(self.artifacts.config_snapshot, _yaml_text(snapshot))
        if capture_env:
            try:
                write_env_json(self.artifacts.env_json)
                write_git_json(self.artifacts.git_json)
            except Exception:
                pass

    # ------------------------------------------------------------------
    @property
    def run_dir(self) -> Path:
        return self.artifacts.run_dir

    def add_job(
        self,
        *,
        task_id: str,
        trainer_id: str,
        seed: int = 0,
        status: str = "ok",
        score_val_initial: Any = None,
        score_val_final: Any = None,
        score_val: Any = None,
        score_test: Any = None,
        time_seconds: float = 0.0,
        initial_state: Optional[Dict[str, Any]] = None,
        final_state: Optional[Dict[str, Any]] = None,
        best_state: Optional[Dict[str, Any]] = None,
        history: Optional[Iterable[Dict[str, Any]]] = None,
        feedback: str = "",
        resolved_optimizer: Any = "",
        resolved_guide: Any = "",
        params: Optional[Dict[str, Any]] = None,
        eval_kwargs: Optional[Dict[str, Any]] = None,
        tokens: Optional[Dict[str, int]] = None,
        llm: Optional[Dict[str, str]] = None,
        extra: Optional[Dict[str, Any]] = None,
        evaluation: Optional[Dict[str, Any]] = None,
        job_id: Optional[str] = None,
    ) -> str:
        """Record one job. Returns its job id.

        ``history`` is an iterable of per-step dicts (``step``, ``score``,
        ``state``, any extra keys such as ``source="human"``); it is written to
        ``state_history.jsonl`` between the initial and final snapshots.
        ``extra`` is stored in ``job_meta.json`` (e.g. decision-log path)
        and never in ``results.csv``. ``evaluation`` follows the runner's
        ``artifacts/evaluation.json`` schema (``val_initial`` / ``val_final``
        / ``test`` with ``per_example`` and ``metrics``); when omitted a
        minimal record with the aggregate scores is written.
        """
        if self._finalized:
            raise RuntimeError("run already finalized")
        if not task_id or not trainer_id:
            raise ValueError("task_id and trainer_id are required")
        if status not in _STATUSES:
            raise ValueError(f"status must be one of {sorted(_STATUSES)}, got {status!r}")
        job_id = job_id or f"{len(self.rows):04d}-{uuid.uuid4().hex[:8]}"
        if any(r["job_id"] == job_id for r in self.rows):
            raise ValueError(f"duplicate job_id {job_id!r}")
        if score_val is None:
            score_val = _best_of(score_val_initial, score_val_final)
        if status == "ok" and (_num(score_val) is None or (score_test is not None and _num(score_test) is None)):
            status, feedback = "failed", "Missing or non-finite score"
        chosen = "final" if score_val == score_val_final else "initial" if score_val == score_val_initial else None
        if best_state is None and chosen:
            best_state = final_state if chosen == "final" else initial_state
        tokens = dict(tokens or {})
        llm = dict(llm or {})
        suite = task_id.split(":", 1)[0] if ":" in task_id else "external"
        job_art: JobArtifacts = init_job_dir(self.artifacts, job_id)
        rel = lambda p: Path(p).relative_to(self.run_dir).as_posix()  # noqa: E731
        row = build_results_row(
            run_id=self.run_id, job_id=job_id, task_id=task_id, suite=suite,
            trainer_id=trainer_id, seed=int(seed), status=status,
            score_val_initial=score_val_initial, score_val_final=score_val_final,
            score_val=score_val, score_test=score_test, time_seconds=float(time_seconds or 0.0),
            resolved_optimizer=resolved_optimizer, resolved_guide=resolved_guide, resolved_logger="",
            resolved_trainer_kwargs=dict(params or {}), resolved_optimizer_kwargs={},
            resolved_guide_kwargs={}, resolved_logger_kwargs={}, eval_kwargs=dict(eval_kwargs or {}),
            feedback=feedback, llm_provider=llm.get("provider", ""), llm_model=llm.get("model", ""),
            llm_base_url=llm.get("base_url", ""), token_scope=tokens.pop("scope", "external"),
            prompt_tokens=tokens.get("prompt_tokens"), completion_tokens=tokens.get("completion_tokens"),
            total_tokens=tokens.get("total_tokens"),
            initial_state_path=rel(job_art.initial_state_yaml), best_state_path=rel(job_art.best_state_yaml),
            final_state_path=rel(job_art.final_state_yaml), state_history_path=rel(job_art.state_history_jsonl),
            tb_logdir=rel(job_art.tb_dir),
        )
        row["variant"] = variant_label(sanitize_for_json(params or {}), sanitize_for_json(eval_kwargs or {}))
        row["resolved_trainer"] = trainer_id
        if evaluation is None:
            evaluation = {"val_initial": {"score": score_val_initial}, "val_final": {"score": score_val_final},
                          "selection": {"rule": "external"}}
            if score_test is not None:
                evaluation["test"] = {"score": score_test}
        else:
            evaluation = dict(evaluation)
            evaluation.setdefault("selection", {"rule": "external"})
            a = (evaluation.get("val_initial") or {}).get("per_example")
            b = (evaluation.get("val_final") or {}).get("per_example")
            if isinstance(a, list) and isinstance(b, list) and a and len(a) == len(b):
                from trace_bench.stats import paired_evaluations

                try:
                    comparison = paired_evaluations(
                        evaluation["val_initial"], evaluation["val_final"], external=True, n_boot=2000, seed=0
                    )
                    evaluation.setdefault("val_final_vs_initial", comparison)
                except ValueError as exc:
                    evaluation["comparison_error"] = str(exc)
        if chosen:
            evaluation["selection"] = {"chosen": chosen, **(evaluation.get("selection") or {})}
        row["evaluation_split"] = (evaluation.get("val_initial") or {}).get("dataset")
        atomic_write_text(job_art.artifacts_dir / "evaluation.json", _json_text(evaluation))
        meta = {
            "job_id": job_id, "task_id": task_id, "suite": suite, "trainer_id": trainer_id,
            "seed": int(seed), "params": dict(params or {}), "eval_kwargs": dict(eval_kwargs or {}),
            "status": status, "feedback": feedback, "source": "external", "label": self.label,
            "written_at": _now_iso(), "extra": dict(extra or {}),
            "evaluation_file": f"jobs/{job_id}/artifacts/evaluation.json",
            "selection": evaluation.get("selection"),
            "metrics_val_initial": (evaluation.get("val_initial") or {}).get("metrics"),
            "metrics_val_final": (evaluation.get("val_final") or {}).get("metrics"),
            "metrics_test": (evaluation.get("test") or {}).get("metrics"),
        }
        atomic_write_text(job_art.job_meta, _json_text(meta))
        atomic_write_text(job_art.results_json, _json_text(row))
        atomic_write_text(job_art.events_jsonl, json.dumps(sanitize_for_json(row), ensure_ascii=False) + "\n")
        atomic_write_text(job_art.stdout_log, "")
        lines: List[str] = []
        for kind, state, score in (("initial", initial_state, score_val_initial),):
            if state is not None:
                lines.append(json.dumps(sanitize_for_json({"kind": kind, "step": 0, "state": state, "score": score}), ensure_ascii=False))
        for i, ev in enumerate(history or [], start=1):
            ev = dict(ev)
            ev.setdefault("kind", "step")
            ev.setdefault("step", i)
            lines.append(json.dumps(sanitize_for_json(ev), ensure_ascii=False))
        for kind, state, score in (("final", final_state, score_val_final), ("best", best_state, score_val)):
            if state is not None:
                lines.append(json.dumps(sanitize_for_json({"kind": kind, "step": None, "state": state, "score": score}), ensure_ascii=False))
        atomic_write_text(job_art.state_history_jsonl, "\n".join(lines) + ("\n" if lines else ""))
        for state, jpath, ypath in (
            (initial_state, job_art.initial_state_json, job_art.initial_state_yaml),
            (final_state, job_art.final_state_json, job_art.final_state_yaml),
            (best_state, job_art.best_state_json, job_art.best_state_yaml),
        ):
            if state is not None:
                atomic_write_text(jpath, _json_text(state))
                atomic_write_text(ypath, _yaml_text(state))
        self.rows.append(row)
        self.manifest_jobs.append({k: meta[k] for k in ("job_id", "task_id", "suite", "trainer_id", "seed", "status")})
        self._write_tables()
        return job_id

    # ------------------------------------------------------------------
    def _write_tables(self) -> None:
        write_csv(self.artifacts.results_csv, RESULT_COLUMNS, [build_results_csv_row(r) for r in self.rows])
        summary = summarize_results(self.rows)
        summary.update({"run_id": self.run_id, "tags": self.tags, "token_scope": "external", "label": self.label})
        atomic_write_text(self.artifacts.summary_json, _json_text(summary))
        write_csv(self.artifacts.leaderboard_csv, LEADERBOARD_COLUMNS, build_leaderboard_rows(self.rows))
        write_csv(self.run_dir / "aggregate.csv", AGGREGATE_COLUMNS, aggregate_results(self.rows))
        manifest = {"run_id": self.run_id, "generated_at": _now_iso(), "jobs": self.manifest_jobs,
                    "tags": self.tags, "source": "external", "label": self.label}
        atomic_write_text(self.artifacts.manifest_json, _json_text(manifest))

    def finalize(self) -> Path:
        """Write the files index; tables are already up to date after each job."""
        if not self._finalized:
            from trace_bench.runner import _build_files_index

            atomic_write_text(self.artifacts.files_index_json,
                              _json_text(_build_files_index(self.artifacts, self.manifest_jobs)))
            self._finalized = True
        return self.run_dir

    def __enter__(self) -> "ExternalRunWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.finalize()
