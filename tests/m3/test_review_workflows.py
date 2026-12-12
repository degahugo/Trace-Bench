"""Adversarial UI, student and human decision tests with no paid clients."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import yaml

from trace_bench import cli
from trace_bench.config import RunConfig
from trace_bench.hitl import HumanGate, ReplayResponder, SelectionPolicy, choose_candidate
from trace_bench.hitl_loop import optimize_with_human, param_values, run_session, set_param_values
from trace_bench.matrix import expand_matrix
from trace_bench.registry import load_task_bundle
from trace_bench.student_lab import StudentLab
from trace_bench.ui import app
from trace_bench.ui.setup_tab import bench_config, default_session, task_parameters
from trace_bench.usage import UsageLedger

from .test_hitl_loop import _toy_model


def test_02_operator_controls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Colab must not publish the operator UI or launch a shell."""
    monkeypatch.setitem(sys.modules, "google.colab", Mock())
    with patch.object(app, "build_ui") as builder:
        app.launch_ui(str(tmp_path))
        assert not builder.return_value.launch.call_args.kwargs["share"]
        builder.reset_mock()
        monkeypatch.delenv("TRACE_BENCH_UI_PASSWORD", raising=False)
        with pytest.raises(ValueError):
            app.launch_ui(str(tmp_path), share=True)
        builder.return_value.launch.assert_not_called()
    with patch.object(app.subprocess, "Popen") as start:
        app._try_launch_tensorboard(str(tmp_path / "spaces here"))
    args, kwargs = start.call_args
    assert isinstance(args[0], list) and not kwargs.get("shell")
    assert "--bind_all" not in args[0] and "127.0.0.1" in args[0]


def test_02_save_scope(tmp_path: Path) -> None:
    """Only new configuration files inside the configured root may be created."""
    root = tmp_path / "configs"
    root.mkdir()
    with patch.object(app, "_default_configs_dir", return_value=str(root)):
        for path in (tmp_path / "other.yaml", root / "script.py"):
            app._save_config("mode: stub", str(path))
            assert not path.exists()
        target = root / "ok.yaml"
        app._save_config("mode: stub", str(target))
        app._save_config("mode: real", str(target))
        assert "stub" in target.read_text()


def test_05_58_offline_defaults_and_timeout() -> None:
    """Unspecified mode inherits YAML and explicit zero survives real-mode defaults."""
    text = app._compose_editor_config(
        "", ["internal:numeric_param"], ["NoOpTrainer"], "openai", "", "", False
    )
    assert yaml.safe_load(text)["mode"] == "stub"
    for mode, timeout, expected in (("real", None, 600), ("real", 0, 0), ("stub", None, 0)):
        cfg = RunConfig(mode=mode, job_timeout=timeout)
        with patch.object(app, "BenchRunner") as bench:
            bench.return_value.run.return_value.outcome.return_value = ({"ok": 1}, 0)
            app._run_config(cfg, "", ".", "", 0, "", None, False)
        assert cfg.mode == mode and bench.call_args.args[0].job_timeout == expected


@pytest.mark.parametrize("limit,expected", [(1, 0), (3, 2), (4, 2), (5, 2), (6, 6)])
def test_46_keep_committed_step(limit: int, expected: int) -> None:
    """Rollback only the incomplete step at every dispatch boundary."""
    model, guide, opt = _toy_model()
    result = optimize_with_human(
        model,
        guide,
        [(0, {})],
        opt,
        steps=2,
        candidates=2,
        batch_size=1,
        ledger=UsageLedger({"model_run": limit}),
    )
    assert result["final"]["x"] == expected


def test_46_rollback_exception() -> None:
    """Unexpected scoring exceptions cannot leave the candidate applied."""
    model, guide, opt = _toy_model()
    with patch.object(guide, "get_feedback", side_effect=[(0, "ok"), ValueError("broken score")]):
        with pytest.raises(ValueError, match="broken score"):
            optimize_with_human(model, guide, [(0, {})], opt, steps=1, candidates=1, batch_size=1)
    assert param_values(opt.parameters) == {"x": 0}


def test_47_duplicate_names() -> None:
    """Repeated node base names remain independently addressable across reloads."""
    first, second = [load_task_bundle("internal:multi_param", ".")["param"] for _ in range(2)]
    params = [p for p in first.parameters() if p.trainable]
    names = [p["name"] for p in task_parameters(first)]
    assert names == [p["name"] for p in task_parameters(second)]
    assert len(set(names)) == len(params) == len(param_values(params))
    set_param_values(params, {names[0]: 10, names[1]: 20})
    assert [p.data for p in params[:2]] == [10, 20]
    with pytest.raises(ValueError):
        set_param_values(params, {"float": 0})


@pytest.mark.parametrize("targets", [[], ["bad"], ["x", "bad"]])
def test_48_target_selection(targets: list[str]) -> None:
    """An explicit selection cannot expand to every parameter."""
    model, guide, opt = _toy_model()
    b = {"param": model, "guide": guide, "train_dataset": {"inputs": [0], "infos": [{}]}}
    with pytest.raises(ValueError):
        run_session(b, {"targets": targets}, optimizer=opt)


def test_49_record_applied_answer() -> None:
    """Missing replay and invalid choices are defaults, not human decisions."""
    gate = HumanGate(responder=ReplayResponder([]))
    assert gate.request("feedback", default="auto")[0] == "auto"
    assert gate.log.records[0]["source"] == "default"
    gate = HumanGate(
        responder=ReplayResponder(
            [{"kind": "feedback", "source": "human", "status": "answered", "final": "text"}]
        )
    )
    assert gate.request("feedback")[1].source == "replay"
    gate = HumanGate(responder=lambda d: 99)
    idx, decision = choose_candidate(gate, SelectionPolicy("each_step"), ["a", "b"], [0, 1])
    assert idx == decision.final == gate.log.records[0]["final"] == 1
    assert gate.log.records[0]["source"] == "default"


def test_49_only_first_answer() -> None:
    """Two responders racing before the waiting thread resumes cannot both succeed."""
    gate = HumanGate(timeout=2)
    worker = threading.Thread(target=gate.request, args=("feedback",))
    worker.start()
    pending = gate.wait_for_pending()
    with gate._cond:
        assert gate.respond(pending[0].request_id, "one")
        assert not gate.respond(pending[0].request_id, "two")
    worker.join(timeout=3)
    assert gate.log.records[0]["final"] == "one"


def test_50_session_final_prompt() -> None:
    """The setup-driven session owns a single final decision."""
    model, guide, opt = _toy_model()
    gate = HumanGate(responder=lambda d: 0)
    b = {"param": model, "guide": guide, "train_dataset": {"inputs": [0], "infos": [{}]}}
    result = run_session(
        b,
        {"steps": 2, "candidates": 2, "batch_size": 1, "human_selection": {"policy": "final"}},
        gate=gate,
        optimizer=opt,
    )
    assert len(gate.log.records) == 1 and result["final"] == {"x": 2}


def test_43_51_export_roundtrip() -> None:
    """Strict validation and runtime agree on supported controls."""
    session = default_session("internal:numeric_param", [{"name": "float"}])
    session.update(steps=7, candidates=8, batch_size=3)
    cfg = RunConfig.from_dict(bench_config(session))
    errors: list[str] = []
    cli._validate_trainer_params(cfg.trainers[0], errors)
    assert not errors
    params = expand_matrix(cfg)[0].resolved_kwargs["trainer_kwargs"]
    assert [params[k] for k in ("num_steps", "num_candidates", "batch_size")] == [7, 8, 3]
    import inspect
    from opto.trainer.algorithms.priority_search import PrioritySearch

    train = inspect.getclosurevars(PrioritySearch.train).nonlocals.get("function", PrioritySearch.train)
    inspect.signature(train).bind_partial(**params)


@pytest.mark.parametrize(
    "task,metric", [("dea:demo", "score"), ("internal:multiobjective_convex", "base_loss")]
)
def test_52_objective_exports(task: str, metric: str) -> None:
    """Weights reach both supported native task families."""
    s = default_session(task, [{"name": "x"}], [metric])
    s["objective"].update(mode="weighted", weights={metric: 2.5})
    kwargs = bench_config(s)["tasks"][0]["eval_kwargs"]
    assert load_task_bundle(task, ".", kwargs)["objective_config"].weights == {metric: 2.5}
    s["objective"]["weights"] = {metric: -1}
    with pytest.raises(ValueError, match="weight"):
        bench_config(s)


def test_52_no_pareto_scalarization() -> None:
    """Live sessions cannot silently substitute a weighted sum for Pareto selection."""
    model, guide, opt = _toy_model()
    b = {"param": model, "guide": guide, "train_dataset": {"inputs": [0], "infos": [{}]}}
    with pytest.raises(ValueError, match="(?i)pareto"):
        run_session(b, {"objective": {"mode": "pareto", "weights": {"x": 1}}}, optimizer=opt)


def test_53_frozen_recovery_only_before_dispatch(tmp_path: Path) -> None:
    """Recover the same frozen parent after a local failure, with no second test after success."""
    lab = StudentLab(tmp_path)
    args = ("dea:demo", "single_llm")
    lab.run(*args)
    with patch.object(lab, "_execute", side_effect=ValueError("local")):
        with pytest.raises(ValueError, match="local"):
            lab.run(*args, parent=1, freeze=True)
    assert lab.balance()["test"]["used"] == 0
    with pytest.raises(ValueError):
        lab.run(*args, parent=1, hypothesis="keep tuning")
    with pytest.raises(ValueError):
        lab.run(*args, parent=2, freeze=True)
    lab = StudentLab(tmp_path)
    assert lab.run(*args, parent=1, freeze=True)["status"] == "complete"
    with pytest.raises(ValueError, match="frozen"):
        lab.run(*args, parent=1, freeze=True)


def test_02_shared_view_is_read_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sharing must omit run controls and registered callbacks even with authentication."""
    monkeypatch.setenv("TRACE_BENCH_UI_PASSWORD", "test-only")
    from unittest.mock import MagicMock

    gr = MagicMock()
    with patch.object(app, "_import_gradio", return_value=gr), patch.object(app, "build_ui") as builder:
        app.launch_ui(str(tmp_path), share=True)
    builder.assert_not_called()
    gr.Button.assert_not_called()
    assert gr.Blocks.return_value.__enter__.return_value.launch.call_args.kwargs["auth"][0] == "reviewer"


def test_58_explicit_zero_override() -> None:
    """A deliberate UI timeout of zero can disable the real-mode default."""
    cfg = RunConfig(mode="real", job_timeout=42)
    assert app._apply_overrides(cfg, "", 0, "", 0, False)[0].job_timeout == 0


def test_49_replay_is_not_live_feedback() -> None:
    """An annotation replayed many times contributes no human effort to the current session."""
    gate = HumanGate(responder=ReplayResponder([{"kind": "feedback", "status": "answered", "final": "text"}]))
    gate.request("feedback", draft="auto")
    gate.request("feedback")
    stats = gate.log.summary()
    assert stats["human"] == stats["human_seconds"] == stats["edited"] == 0
    assert stats["replayed"] == 1


def test_53_no_recovery_after_first_dispatch(tmp_path: Path) -> None:
    """A failed request has already spent a test call and cannot be retried."""
    lab = StudentLab(tmp_path)
    args = ("dea:demo", "single_llm")
    lab.run(*args)
    lab.transport = Mock(side_effect=RuntimeError("remote"))
    from opto.trace.errors import ExecutionError

    with pytest.raises(ExecutionError):
        lab.run(*args, parent=1, freeze=True)
    assert lab.balance()["test"]["used"] == 1
    with pytest.raises(ValueError, match="frozen"):
        StudentLab(tmp_path).run(*args, parent=1, freeze=True)


def test_51_per_trainer_controls() -> None:
    """Map controls to native trainer names and preserve explicit overrides."""
    s = default_session("internal:x", [{"name": "x"}])
    s.update(
        trainers=["OptimizeAnythingTrainer", "NoOpTrainer", "PrioritySearch", "GEPA-Base"],
        trainer_params={"PrioritySearch": {"ps_steps": 1}},
        steps=9,
        batch_size=4,
    )
    params = [t["params_variants"][0] for t in bench_config(s)["trainers"]]
    assert params[0]["max_steps"] == 9 and params[0]["reflection_minibatch_size"] == 4
    assert params[1] == {"trainable_params": ["x"]}
    assert params[2]["ps_steps"] == 1 and "num_steps" not in params[2]
    assert params[3]["num_iters"] == 9 and params[3]["train_batch_size"] == 4


@pytest.mark.parametrize("value", [[], ["3"], [1, 1], [True]])
def test_51_invalid_seeds(value: list) -> None:
    """A bad seed list cannot silently fall back to another experiment."""
    s = default_session("internal:x", [{"name": "x"}])
    with pytest.raises(ValueError, match="(?i)seed"):
        bench_config(dict(s, seeds=value))


def test_47_selected_duplicate_roundtrip() -> None:
    """Saving a single selected value retains its original model-wide identity."""
    bundle = load_task_bundle("internal:multi_param", ".")
    params = [p for p in bundle["param"].parameters() if p.trainable]
    target = next(k for k in param_values(params) if k.endswith("[1]"))
    optimizer = Mock(parameters=params)
    result = run_session(bundle, {"targets": [target], "steps": 0}, optimizer=optimizer)
    assert list(result["final"]) == [target]
    set_param_values(params, result["final"])
