"""Trace-Bench document generation and evaluation with optional DEA dependencies."""

from __future__ import annotations

import math
import inspect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from opto.trainer.objectives import ObjectiveConfig

from .data import datasets
from .evaluation import DocumentGuide
from .generation import DocumentAgent, task_contract


@dataclass
class Options:
    task_id: str
    repo_root: str | None = None
    auto_clone: bool = True
    generation_backend: str = "openrouter"
    optimization_method: str = "direct_dea"
    optimize_target: str = "model"
    initial_system_prompt: str = (
        "Summarize faithfully in Markdown. Use only the supplied evidence."
    )
    initial_model_params: dict = field(default_factory=dict)
    train_model_params: bool = False
    initial_tool_params: dict = field(default_factory=dict)
    strict_exposed_tool_params: bool = False
    include_bridge_trace: bool = True
    model_keep_existing_tool_fields: bool = False
    model_prompt_mode: str = "bridge_field"
    target_model_id: str = ""
    bridge_url: str = "http://127.0.0.1:8001/generate"
    timeout_seconds: int = 180
    max_source_chars: int = 48000
    max_generation_tokens: int = 4096
    promptfoo_config: str = ""
    promptfoo_workdir: str = ""
    judge_base_url: str = ""
    judge_model: str = ""
    judge_api_key_env: str = "OPENROUTER_API_KEY"
    judge_system_prompt: str = ""
    judge_prompt_template: str = ""
    judge_extra_body: dict = field(default_factory=dict)
    # Only the runner's job context may opt into paid calls.
    mode: str = field(default="stub", init=False)

    def __post_init__(self) -> None:
        """Validate options and adapt defaults to the stock Promptfoo configuration."""
        for flag in (
            "auto_clone",
            "train_model_params",
            "include_bridge_trace",
            "model_keep_existing_tool_fields",
            "strict_exposed_tool_params",
        ):
            if type(getattr(self, flag)) is not bool:
                raise ValueError(f"{flag} must be a boolean")
        if self.optimization_method not in {
            "direct_dea",
            "direct_dea_judge",
            "direct_llm_judge",
            "step2_promptfoo",
            "step3_promptfoo",
        }:
            raise ValueError("Invalid optimization_method")
        if self.generation_backend not in {"bridge", "openrouter"}:
            raise ValueError("generation_backend must be bridge or openrouter")
        if self.optimize_target not in {"model", "tool"}:
            raise ValueError("optimize_target must be model or tool")
        if self.optimize_target == "tool" and self.generation_backend != "bridge":
            raise ValueError("A tool target needs generation_backend=bridge")
        if self.model_prompt_mode not in {"bridge_field", "wrapped", "both", "none"}:
            raise ValueError("Invalid model_prompt_mode")
        if (
            self.optimize_target == "model"
            and self.model_prompt_mode == "none"
            and not self.train_model_params
        ):
            raise ValueError(
                "Enable train_model_params when the system prompt is disabled"
            )
        if self.optimization_method == "step3_promptfoo":
            if self.generation_backend != "bridge":
                raise ValueError(
                    "step3_promptfoo delegates live generation to the Promptfoo bridge"
                )
            if (
                not self.promptfoo_config
                and self.bridge_url != "http://127.0.0.1:8001/generate"
            ):
                raise ValueError(
                    "Step 3 uses the URL in promptfoo_config. Set it for a custom bridge_url"
                )
            if self.model_prompt_mode == "bridge_field" and not self.promptfoo_config:
                self.model_prompt_mode = (
                    "wrapped"  # stock Step 3 YAML forwards request_prompt
                )
        if (
            self.optimization_method.endswith("_promptfoo")
            and self.task_id in {"demo", "custom"}
            and not self.promptfoo_config
        ):
            raise ValueError("Set promptfoo_config for this dataset")
        if self.optimization_method == "direct_llm_judge" and not self.judge_model:
            raise ValueError("direct_llm_judge requires judge_model")
        if (
            self.judge_base_url
            and self.judge_api_key_env == "OPENROUTER_API_KEY"
            and self.judge_base_url.rstrip("/") != "https://openrouter.ai/api/v1"
        ):
            raise ValueError(
                "Use a dedicated judge_api_key_env for a custom judge_base_url"
            )
        for key in ("timeout_seconds", "max_source_chars", "max_generation_tokens"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not isinstance(self.initial_model_params, dict) or not isinstance(
            self.initial_tool_params, dict
        ):
            raise TypeError("Pass model and tool parameters as mappings")


def build_trace_problem(
    *,
    task_id: str,
    input_csv: str | Path | None = None,
    num_train: int = 1,
    num_validate: int = 1,
    num_test: int = 1,
    batch_size: int = 1,
    objective_mode: str = "scalar",
    weights: dict[str, float] | None = None,
    minimize: Sequence[str] | None = None,
    pareto_metrics: Sequence[str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build a native Trace problem. No evaluation is performed while validating."""
    if "required_metrics" not in inspect.signature(ObjectiveConfig).parameters:
        raise RuntimeError("DEA requires OpenTrace with ObjectiveConfig.required_metrics. See docs/dea.md.")
    options = Options(task_id=task_id, **kwargs)
    if weights is None:
        weights = (
            {"score": 1.0}
            if objective_mode == "scalar"
            else {
                "score": 1.0,
                "execution_duration_score": 0.15,
                "llm_calls_score": 0.05,
                "tool_calls_score": 0.03,
            }
        )
    if (
        not isinstance(weights, dict)
        or not weights
        or not any(weights.values())
        or any(
            not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
            for v in weights.values()
        )
    ):
        raise ValueError(
            "Expected finite non-negative weights, with at least one positive weight"
        )
    if objective_mode == "scalar" and weights != {"score": 1.0}:
        raise ValueError("Use weighted or pareto mode for custom weights")
    if isinstance(minimize, str) or isinstance(pareto_metrics, str):
        raise TypeError("minimize and pareto_metrics must be lists of metric names")
    selected = tuple(pareto_metrics or weights)
    objective = ObjectiveConfig(
        mode=objective_mode,
        weights=dict(weights),
        minimize=frozenset(minimize or ()),
        pareto_metrics=selected,
        required_metrics=frozenset(weights) | frozenset(selected),
        scalarize_dict="score" if objective_mode == "scalar" else "weighted",
    )
    splits = datasets(
        task_id,
        options,
        input_csv=input_csv,
        num_train=num_train,
        num_validate=num_validate,
        num_test=num_test,
        batch_size=batch_size,
    )
    return {
        "param": DocumentAgent(options),
        "task_contract": task_contract(options),
        "guide": DocumentGuide(options, objective),
        "objective_config": objective,
        "cache_bundle": False,
        "strict_evaluation": True,
        "optimizer_kwargs": {
            "objective": (
                "Improve the document using the evaluation feedback. Preserve source facts, "
                "citations and section structure. Keep JSON parameters valid."
            )
        },
        "metadata": {
            "benchmark": "dea",
            "entry": task_id,
            "method": options.optimization_method,
        },
        **splits,
    }
