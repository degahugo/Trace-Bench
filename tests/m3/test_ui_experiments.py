"""Experiment workflow contracts shared by the Gradio callbacks and browser tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from trace_bench.config import RunConfig
from trace_bench.matrix import expand_matrix
from trace_bench.ui import app, compare
from trace_bench.ui.discovery import discover_runs, load_job_details

TASK = "internal:numeric_param"
STUB = f"tasks: [{TASK}]\ntrainers: [NoOpTrainer]\n"


def _build(**options: Any) -> str:
    """Compose the same heterogeneous selection made in Launch Run."""
    return app._compose_editor_config(
        "",
        ["hf:gsm8k", "dea:demo", "llm4ad:circle_packing"],
        ["PrioritySearch", "GEPA-Beam", "OptimizeAnythingTrainer", "NoOpTrainer"],
        "ollama",
        "http://127.0.0.1:11434",
        "ollama_chat/local",
        False,
        **options,
    )


def test_budget_and_split_scope() -> None:
    """Only supported task and trainer knobs may enter the matrix."""
    config = RunConfig.from_dict(
        yaml.safe_load(
            _build(
                seeds="7, 9",
                steps=2,
                candidates=3,
                proposals=4,
                batch_size="5",
                num_train="6",
                num_validate="2",
                num_test="0",
            )
        )
    )
    jobs = expand_matrix(config)
    assert len(jobs) == 24 and {j.seed for j in jobs} == {7, 9}
    assert config.mode == "stub" and config.max_workers == 1
    assert "api_key_env" not in config.llm
    for task in config.tasks:
        expected = {} if task.id.startswith("llm4ad:") else {"num_train": 6, "num_validate": 2, "num_test": 0}
        assert task.eval_kwargs == expected
    ps, gepa, optimize, noop = [j.resolved_kwargs["trainer_kwargs"] for j in jobs[:8:2]]
    assert (ps["num_steps"], ps["num_candidates"], ps["num_proposals"], ps["batch_size"]) == (2, 3, 4, 5)
    assert (gepa["num_search_iterations"], gepa["train_batch_size"]) == (2, 5)
    assert (optimize["max_steps"], optimize["reflection_minibatch_size"]) == (2, 5)
    assert not ({"num_steps", "batch_size", "num_proposals"} & set(noop))


@pytest.mark.parametrize(
    "options",
    [
        {"seeds": "1,1"},
        {"seeds": "1,"},
        {"seeds": " "},
        {"candidates": 0},
        {"proposals": True},
        {"steps": 1.1},
        {"num_test": "-1"},
        {"num_validate": "0"},
        {"num_train": "inf"},
        {"batch_size": "1.5"},
    ],
)
def test_bad_builder_inputs(options: dict[str, Any]) -> None:
    """Reject ambiguous counts instead of silently creating extra or empty evaluations."""
    with pytest.raises(ValueError):
        _build(**options)


def test_architecture_root_and_empty_expansion(tmp_path: Path) -> None:
    """Applicability and expansion must agree on the caller's custom root."""
    with patch("trace_bench.architectures.task_applicability", return_value={}) as lookup:
        app._architecture_table([TASK], str(tmp_path))
        assert lookup.call_args.args[1] == str(tmp_path)
        with pytest.raises(ValueError, match="applicable"):
            _build(tasks_root=str(tmp_path), architectures=["single_llm"])
        assert lookup.call_args.args[1] == str(tmp_path)


def test_preview_is_effective_matrix_without_execution(tmp_path: Path) -> None:
    """File settings, per-trainer seeds and override precedence should match the runner."""
    path = tmp_path / "live.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "mode": "real",
                "tasks": [TASK],
                "seeds": [0],
                "llm": {"model": "demo", "provider": "custom"},
                "trainers": [
                    {
                        "id": "PrioritySearch",
                        "seeds": [1, 2],
                        "params_variants": [{"ps_steps": 1}, {"ps_steps": 3}],
                    }
                ],
            }
        )
    )
    args = (str(tmp_path), ".", STUB, None, str(path), "picker")
    with patch.object(app, "BenchRunner", side_effect=AssertionError):
        plan = app._preview_run(*args)
        assert plan["jobs"] == 4 and plan["mode"] == "real" and plan["timeout_seconds"] == 600
        assert plan["model"] == "demo" and plan["seeds"] == [1, 2]
        assert "num_steps" in str(plan) and TASK in str(plan)
        assert app._preview_run(*args, job_timeout="0")["timeout_seconds"] == 0
        assert app._preview_run(*args, mode="stub", job_timeout="")["timeout_seconds"] == 0
        assert app._preview_run(*args[:-1], "editor")["jobs"] == 1
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("text", ["tasks: []", "false", "tasks: [x, x]", "llm: {api_key: MASKED}\n" + STUB])
def test_no_launch_on_bad_plan(text: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Validation happens before credentials, filesystem mutations or worker creation."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with patch.object(app, "BenchRunner") as runner:
        log, run = app._unified_run(
            "", ".", text, None, "", "editor", provider="openrouter", api_key="MASKED"
        )
        assert not run and "MASKED" not in log and "OPENROUTER_API_KEY" not in os.environ
        runner.assert_not_called()


@pytest.mark.parametrize("fail", [None, RuntimeError, ValueError])
def test_launch_scope(fail: type[Exception] | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Manual settings never change later experiments, even if a provider fails."""
    monkeypatch.setenv("TRACE_LITELLM_MODEL", "original")
    monkeypatch.setenv("TRACE_BENCH_MODE", "stub")
    monkeypatch.setenv("OPENAI_API_KEY", "existing")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    def simulate(cfg: RunConfig, *args: Any) -> tuple[str, str]:
        """Simulate both configuration and worker effects on process state."""
        assert cfg.llm["model"] == "openrouter/demo"
        assert os.environ["OPENROUTER_API_KEY"] == "temporary"
        assert os.environ["OPENAI_API_KEY"] == "existing"
        os.environ["TRACE_LITELLM_MODEL"] = "changed"
        os.environ["TRACE_BENCH_MODE"] = cfg.mode
        if fail:
            raise fail("provider rejected temporary")
        return "ok", "run"

    with patch.object(app, "_run_config", simulate):
        log, run = app._unified_run(
            "",
            ".",
            STUB,
            None,
            "",
            "editor",
            mode="real",
            provider="openrouter",
            api_key="temporary",
            model_name="openrouter/demo",
            override_llm=True,
        )
    assert bool(run) == (fail is None) and "temporary" not in log
    assert os.environ["TRACE_LITELLM_MODEL"] == "original" and "OPENROUTER_API_KEY" not in os.environ
    assert os.environ["TRACE_BENCH_MODE"] == "stub"


def test_provider_switch_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """A provider change must not reuse a model explicitly routed through a different service."""
    monkeypatch.setattr(app, "_colab_secret", lambda name: "")
    monkeypatch.setenv("TRACE_LITELLM_MODEL", "ollama_chat/local")
    assert app._provider_defaults("ollama")[2] == "ollama_chat/local"
    assert app._provider_defaults("openrouter")[2] == app.DEFAULT_OPENROUTER_MODEL
    assert app._provider_defaults("openai")[2] == "gpt-4o-mini"
    monkeypatch.setenv("TRACE_LITELLM_MODEL", "openrouter/demo")
    assert app._provider_defaults("openrouter")[2] == "openrouter/demo"
    assert app._provider_defaults("openai")[2] == "gpt-4o-mini"
    assert app._provider_defaults("ollama")[2] == ""
    assert app._model_options("custom", "", "my-model")["model"] == "my-model"


def test_nested_run_and_partial_metadata(tmp_path: Path) -> None:
    """A nested resume stays with its snapshot and a corrupt sibling cannot hide it."""
    run = tmp_path / "group" / "run"
    run.mkdir(parents=True)
    (run / "config.snapshot.yaml").write_text(STUB)
    (run / "summary.json").write_text('{"total_jobs":"?", "counts":{"failed": null}}')
    (run / "jobs" / "j" / "artifacts").mkdir(parents=True)
    (run / "jobs" / "j" / "job_meta.json").write_text("[]")
    (run / "jobs" / "j" / "artifacts" / "evaluation.json").write_text('{"val_final":{"n":3}}')
    assert discover_runs(tmp_path)[0].run_dir == run and compare.warning_rows(run) == []
    assert load_job_details(run, "j")["evaluation"]["val_final"]["n"] == 3
    with patch.object(app, "BenchRunner") as runner:
        app._resume_run(str(tmp_path), ".", str(run))
        assert Path(runner.call_args.args[0].runs_dir) == run.parent


def test_gain_chart_separates_scores_and_escapes_labels() -> None:
    """Negative scores can improve, a retained initial can hide a regression, and test is independent."""
    row = {
        "status": "ok",
        "task_id": "llm4ad:<b>x</b>",
        "evaluation_split": "train_dataset",
        "trainer_id": "PrioritySearch",
        "seed": 3,
        "job_id": "a",
        "score_val_initial": "-2",
        "score_val_final": "-4",
        "score_val": "-2",
        "score_test": "789",
        "selected": "initial",
    }
    other = dict(
        row,
        task_id="hf:bbeh",
        evaluation_split="validate_dataset",
        score_val_initial="0",
        score_val_final="0.5",
        score_val="0.5",
        job_id="b",
    )
    rows = [row, other] + [
        dict(row, task_id="BAD", **change)
        for change in (
            {"score_val_final": "NaN"},
            {"score_val_initial": None},
            {"status": "failed"},
            {"score_val_final": True},
            {"score_val_initial": "-1e308", "score_val_final": "1e308"},
        )
    ]
    chart = compare.gain_chart(rows)
    assert "BAD" not in chart and "<b>x</b>" not in chart and "&lt;b&gt;" in chart
    assert "<strong>-2</strong>" in chart
    assert "+0.5" in chart and "5 excluded" in chart and "+791" not in chart
    assert "train_dataset" in chart and "validate_dataset" in chart and "initial" in chart
    retained = compare.gain_chart([row], "score_val")
    assert "+0" in retained and "-4" not in retained
    assert "No" in compare.gain_chart([])


def test_component_metric_direction_and_comparability(tmp_path: Path) -> None:
    """Use like-for-like metrics, including zero, and keep failed or missing points off the front."""
    (tmp_path / "results.csv").write_text(
        "job_id,task_id,trainer_id,status,score_val\na,dea:demo,T,ok,1\nb,dea:demo,T,ok,4\n"
    )
    job = tmp_path / "jobs" / "a"
    job.mkdir(parents=True)
    (job / "job_meta.json").write_text(
        json.dumps(
            {
                "selection": {"chosen": "initial"},
                "metrics_val_initial": {"loss": 2},
                "metrics_val_final": {"loss": 0},
            }
        )
    )
    rows = compare.load_job_rows(tmp_path)
    assert rows[0]["metric:loss"] == 2
    assert "+2" in compare.gain_chart(rows, "metric:loss", lower_is_better=True)
    assert "-2" in compare.gain_chart(rows, "metric:loss")
    assert "1 excluded" in compare.gain_chart(rows, "metric:loss")
    assert [
        r["job_id"] for r in compare.pareto_rows(rows, ["score_val", "metric:loss"]) if r["on_front"]
    ] == ["a"]
    assert compare.pareto_rows(rows, []) == []
    assert "error" in compare.paired_jobs(tmp_path, "a", "a")
    assert "error" in compare.paired_jobs(tmp_path, "a", "b", "val_final_vs_initial")


def test_operator_layout(tmp_path: Path) -> None:
    """Check the active source, filters and Gradio event targets without a browser server."""
    pytest.importorskip("gradio")
    demo = app.build_ui(str(tmp_path), include_registered_tabs=False)
    props = {c["id"]: c["props"] for c in demo.config["components"]}
    labels = {p.get("label"): i for i, p in props.items() if p.get("label")}
    assert sum(p.get("label") == "runs_dir" for p in props.values()) == 1
    assert {"hf", "terminal_bench", "dea"} <= {v for _, v in props[labels["bench filter"]]["choices"]}
    assert Path(props[labels["config picker (select from list)"]]["value"]).name == "smoke.yaml"
    editor, source = labels["Config editor"], labels["config source"]
    deps = demo.config["dependencies"]
    assert any((editor, "input") in map(tuple, d["targets"]) and source in d["outputs"] for d in deps)
    assert any(editor in d["outputs"] and source in d["outputs"] for d in deps)
    assert any(
        "timeout" in str(p.get("label")).lower() and p.get("value") in ("", None) for p in props.values()
    )


def test_gain_across_runs_keeps_identity(tmp_path: Path) -> None:
    """Matching job IDs in nested runs are distinct, repeated paths are not additional results."""
    paths = [tmp_path / group / "same" for group in ("first", "second")]
    for path, end in zip(paths, (0.25, -0.5)):
        path.mkdir(parents=True)
        (path / "results.csv").write_text(
            f"job_id,task_id,trainer_id,status,score_val_initial,score_val_final\na,hf:bbeh,T,ok,0,{end}\n"
        )
    rows = compare.gain_rows(str(paths[0]), [str(paths[1]), str(paths[0])])
    chart = compare.gain_chart(rows)
    assert len(rows) == 2 and "first/same" in chart and "second/same" in chart
    assert "+0.25" in chart and "-0.5" in chart
    assert "<script" not in chart
    assert compare.gain_chart(rows, task="dea:demo").startswith("<p>No")


def test_pareto_token_coverage() -> None:
    """Optimizer-only and end-to-end usage cannot dominate each other on token cost."""
    row = {
        "status": "ok",
        "task_id": TASK,
        "job_id": "a",
        "score_val": 1,
        "total_tokens": 10,
        "token_scope": "trace_optimization_only",
    }
    rows = [row, dict(row, job_id="b", total_tokens=100, token_scope="all")]
    assert all(
        r["on_front"] for r in compare.pareto_rows(rows, ["score_val", "total_tokens"], ["total_tokens"])
    )


def test_source_error_and_api_key_boundary(tmp_path: Path) -> None:
    """Malformed or credential-bearing files cannot expose their contents through the draft."""
    invalid = tmp_path / "secret.yml"
    invalid.write_text("llm: {api_key: MASKED}\n")
    assert "MASKED" not in app._load_uploaded_config_to_editor(str(invalid))
    invalid.write_text("tasks: [MASKED\n")
    assert "MASKED" not in str(app._preview_run("", ".", "", None, str(invalid)))
    assert "error" in app._preview_run("", ".", STUB, None, "", "editor", api_key="MASKED")


def test_discovery_preserves_explicit_choices() -> None:
    """Switching suites leaves the user's chosen tasks available for a mixed run."""
    pytest.importorskip("gradio")
    _, control = app._discover_tasks_for_ui(".", "dea", [TASK, "dea:demo"])
    ids = [value for _, value in control.choices]
    assert control.value == [TASK, "dea:demo"] and "dea:arxiv" in ids and ids.count("dea:demo") == 1


def test_partial_evaluation_metadata(tmp_path: Path) -> None:
    """A broken selection or missing metric dictionary must not take down all charts."""
    (tmp_path / "results.csv").write_text(
        "job_id,task_id,trainer_id,status,score_val_initial,score_val_final\na,hf:bbeh,T,ok,0,1\n"
    )
    job = tmp_path / "jobs/a"
    job.mkdir(parents=True)
    (job / "job_meta.json").write_text(
        json.dumps(
            {
                "selection": {"rule": [], "chosen": {}},
                "warnings": ["bad"],
                "metrics_val_initial": 0,
                "params": ["bad"],
                "eval_kwargs": False,
            }
        )
    )
    rows = compare.load_job_rows(tmp_path)
    assert "+1" in compare.gain_chart(rows)
    assert not compare.warning_rows(tmp_path)


def test_invalid_mode_and_optimizer_timeout() -> None:
    """Reject explicit invalid values before dispatch, including non-finite text."""
    for overrides in (
        {"mode": "unknown"},
        {"job_timeout": "nan"},
        {"job_timeout": "-1"},
        {"max_workers": 1.5},
    ):
        plan = app._preview_run("", ".", STUB, None, "", "editor", **overrides)
        assert "error" in plan


def test_preview_preserves_partial_llm_settings() -> None:
    """A runtime override should leave unrelated DSPy configuration intact."""
    log = []
    config = STUB + "llm: {model: original, dspy_model: secondary}\n"
    with patch.object(app, "_run_config", side_effect=lambda cfg, *args: log.append(cfg.llm) or ("OK", "ID")):
        app._unified_run(
            "",
            ".",
            config,
            None,
            "",
            "editor",
            provider="ollama",
            model_name="ollama_chat/local",
            override_llm=True,
        )
    assert log[0]["model"] == "ollama_chat/local" and log[0]["dspy_model"] == "secondary"
