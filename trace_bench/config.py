from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import math
import uuid


_LLM4AD_KNOBS = {
    "threads",
    "num_threads",
    "ps_steps",
    "ps_batches",
    "ps_candidates",
    "ps_proposals",
    "ps_mem_update",
    "gepa_iters",
    "gepa_train_bs",
    "gepa_merge_every",
    "gepa_pareto_subset",
    "verbose",
}


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def parse_config_text(text: str) -> Dict[str, Any]:
    """Parse editor and file configurations with identical validation and safe error locations."""
    try:
        import yaml
    except ImportError:
        data = json.loads(text)
    else:
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            location = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
            raise ValueError(f"Invalid YAML configuration{location}") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Config must be a mapping at top-level")
    return data


def _validate_seeds(seeds: List[int], owner: str) -> None:
    """Reject duplicate jobs and implicit seed conversions."""
    if (not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError(f"{owner}: seeds must be a non-empty list of distinct integers")


def default_timeout(mode: str) -> float:
    """Use process isolation by default for paid CLI and UI runs."""
    return 0.0 if mode == "stub" else 600.0


def _as_dict(value: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if value is not None and not isinstance(value, dict):
        raise ValueError("Expected a mapping for options")
    return dict(value or {})


def _normalize_key(key: str) -> str:
    return key.replace("-", "_")


def _extract_llm4ad_knobs(data: Dict[str, Any]) -> Dict[str, Any]:
    knobs: Dict[str, Any] = {}
    for raw_key, value in data.items():
        key = _normalize_key(raw_key)
        if key in _LLM4AD_KNOBS:
            knobs[key] = value
    return knobs


@dataclass
class TaskConfig:
    id: str
    eval_kwargs: Dict[str, Any] = field(default_factory=dict)
    trainable_params: Optional[List[str]] = None


@dataclass
class TrainerConfig:
    id: str
    params_variants: List[Dict[str, Any]] = field(default_factory=list)
    optimizer: Optional[str] = None
    optimizer_kwargs: Dict[str, Any] = field(default_factory=dict)
    guide: Optional[str] = None
    guide_kwargs: Dict[str, Any] = field(default_factory=dict)
    logger: Optional[str] = None
    logger_kwargs: Dict[str, Any] = field(default_factory=dict)
    seeds: Optional[List[int]] = None

    def __post_init__(self) -> None:
        """Reject ambiguous overrides before creating jobs with duplicate identifiers."""
        if self.seeds is not None:
            _validate_seeds(self.seeds, self.id)
        for variant in self.params_variants:
            for key in ("optimizer_kwargs", "eval_kwargs"):
                if key in variant:
                    location = "trainer" if key == "optimizer_kwargs" else "task"
                    raise ValueError(f"Set {key} on the {location}, outside params_variants")


@dataclass
class RunConfig:
    run_id: Optional[str] = None
    runs_dir: str = "runs"
    mode: str = "stub"
    seeds: List[int] = field(default_factory=lambda: [123])
    max_workers: int = 1
    fail_fast: bool = False
    resume: str = "auto"  # "auto" | "failed" | "none"
    job_timeout: Optional[float] = None  # per-job timeout in seconds
    tasks: List[TaskConfig] = field(default_factory=list)
    trainers: List[TrainerConfig] = field(default_factory=list)
    llm: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    eval_kwargs: Dict[str, Any] = field(default_factory=dict)
    trainer_kwargs: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Check mutable settings again after CLI or UI overrides."""
        _validate_seeds(self.seeds, "run")
        for task in self.tasks:
            names = task.trainable_params
            if names is not None and (
                not isinstance(names, list) or not names
                or any(not isinstance(n, str) or not n.strip() for n in names)
                or len(set(names)) != len(names)
            ):
                raise ValueError("Task trainable_params must be a non-empty list of distinct names")
        if type(self.max_workers) is not int or self.max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        if type(self.fail_fast) is not bool:
            raise ValueError("fail_fast must be a boolean")
        if self.job_timeout is not None and (
            type(self.job_timeout) not in (int, float) or not math.isfinite(self.job_timeout) or self.job_timeout < 0
        ):
            raise ValueError("job_timeout must be finite and non-negative")
        if self.resume not in ("auto", "failed", "none"):
            raise ValueError("Invalid resume mode: expected auto, failed or none")
        if self.mode not in ("stub", "real"):
            raise ValueError("Run mode must be stub or real")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RunConfig":
        runs_dir = data.get("runs_dir", data.get("runs_root", "runs"))
        mode = data.get("mode", "stub")
        for name in ("tasks", "trainers", "tags"):
            if name in data and not isinstance(data[name], list):
                raise ValueError(f"{name} must be a list")
        seeds = data.get("seeds", [data.get("seed", 123)])

        if "max_workers" in data:
            max_workers = data.get("max_workers")
        else:
            max_workers = data.get("n_concurrent", data.get("n-concurrent", 1))
        fail_fast = data.get("fail_fast", False)
        resume = data.get("resume", "auto")
        job_timeout = data.get("job_timeout", data.get("job-timeout"))
        default_optimizer = _as_dict(data.get("optimizer_kwargs"))
        default_eval = _as_dict(data.get("eval_kwargs"))
        default_trainer_kwargs = _as_dict(data.get("trainer_kwargs"))
        default_trainer_kwargs.update(_extract_llm4ad_knobs(data))
        llm = _as_dict(data.get("llm"))
        tags = [str(x) for x in (data.get("tags") or [])]

        tasks: List[TaskConfig] = []
        for index, item in enumerate(data.get("tasks", [])):
            if isinstance(item, str):
                tasks.append(TaskConfig(id=item, eval_kwargs=dict(default_eval)))
            elif isinstance(item, dict):
                task_id = item.get("id") or item.get("key") or item.get("task")
                if not task_id:
                    raise ValueError(f"Task entry {index} is missing an ID")
                eval_kwargs = dict(default_eval)
                eval_kwargs.update(_as_dict(item.get("eval_kwargs")))
                tasks.append(TaskConfig(id=str(task_id), eval_kwargs=eval_kwargs,
                                        trainable_params=item.get("trainable_params")))
            else:
                raise ValueError(f"Task entry {index} must be a name or mapping")

        trainers: List[TrainerConfig] = []
        for index, item in enumerate(data.get("trainers", [])):
            if isinstance(item, str):
                params_variants = [dict(default_trainer_kwargs)]
                trainers.append(TrainerConfig(id=item, params_variants=params_variants, optimizer_kwargs=dict(default_optimizer)))
                continue
            if not isinstance(item, dict):
                raise ValueError(f"Trainer entry {index} must be a name or mapping")

            trainer_id = item.get("id") or item.get("name") or item.get("trainer") or item.get("key")
            if not trainer_id:
                raise ValueError(f"Trainer entry {index} is missing an ID")

            params_variants = item.get("params_variants")
            if params_variants is None:
                params = item.get("params") or item.get("trainer_kwargs") or {}
                params_variants = [params]
            if not isinstance(params_variants, list) or not all(isinstance(p, dict) for p in params_variants):
                raise ValueError("params_variants must be a list of mappings")
            normalized_variants: List[Dict[str, Any]] = []
            for variant in list(params_variants or [{}]):
                merged = dict(default_trainer_kwargs)
                merged.update(_extract_llm4ad_knobs(item))
                merged.update(dict(variant or {}))
                normalized_variants.append(merged)

            trainers.append(
                TrainerConfig(
                    id=str(trainer_id),
                    seeds=item.get("seeds"),
                    params_variants=normalized_variants,
                    optimizer=item.get("optimizer"),
                    optimizer_kwargs={**default_optimizer, **_as_dict(item.get("optimizer_kwargs"))},
                    guide=item.get("guide"),
                    guide_kwargs=_as_dict(item.get("guide_kwargs")),
                    logger=item.get("logger"),
                    logger_kwargs=_as_dict(item.get("logger_kwargs")),
                )
            )

        if not trainers:
            trainers = [TrainerConfig(id="PrioritySearch", params_variants=[dict(default_trainer_kwargs)], optimizer_kwargs=default_optimizer)]

        config = cls(
            run_id=data.get("run_id"),
            runs_dir=runs_dir,
            mode=mode,
            seeds=seeds,
            max_workers=max_workers,
            fail_fast=fail_fast,
            resume=resume,
            job_timeout=job_timeout,
            tasks=tasks,
            trainers=trainers,
            llm=llm,
            tags=tags,
            eval_kwargs=default_eval,
            trainer_kwargs=default_trainer_kwargs,
        )

        config.validate()
        return config

    def ensure_run_id(self) -> str:
        if not self.run_id:
            self.run_id = str(uuid.uuid4())
        return self.run_id

    def snapshot(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "runs_dir": self.runs_dir,
            "mode": self.mode,
            "seeds": list(self.seeds),
            "max_workers": self.max_workers,
            "fail_fast": self.fail_fast,
            "resume": self.resume,
            "job_timeout": self.job_timeout,
            "tasks": [
                {"id": task.id, "eval_kwargs": dict(task.eval_kwargs),
                 **({"trainable_params": list(task.trainable_params)} if task.trainable_params else {})}
                for task in self.tasks
            ],
            "llm": dict(self.llm),
            "tags": list(self.tags),
            "trainers": [
                {
                    "id": trainer.id,
                    **({"seeds": list(trainer.seeds)} if trainer.seeds is not None else {}),
                    "params_variants": [dict(p) for p in trainer.params_variants],
                    "optimizer": trainer.optimizer,
                    "optimizer_kwargs": dict(trainer.optimizer_kwargs),
                    "guide": trainer.guide,
                    "guide_kwargs": dict(trainer.guide_kwargs),
                    "logger": trainer.logger,
                    "logger_kwargs": dict(trainer.logger_kwargs),
                }
                for trainer in self.trainers
            ],
            "eval_kwargs": dict(self.eval_kwargs),
            "trainer_kwargs": dict(self.trainer_kwargs),
        }


def load_config(path: str | Path) -> RunConfig:
    config_path = Path(path)
    data = parse_config_text(_load_text(config_path))
    return RunConfig.from_dict(data)


__all__ = ["RunConfig", "TaskConfig", "TrainerConfig", "load_config"]
