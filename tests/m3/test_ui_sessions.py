"""Interactive setup, benchmark target parity and private review sessions."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from trace_bench.config import RunConfig
from trace_bench.hitl import HumanGate
from trace_bench.hitl_loop import run_session
from trace_bench.matrix import expand_matrix
from trace_bench.registry import load_task_bundle
from trace_bench.runner import _apply_trainable_selection
from trace_bench.ui import app
from trace_bench.ui.human_tab import answer_request, pending_rows
from trace_bench.ui.interactive import Session, load_view, step_summary
from trace_bench.ui.setup_tab import (
    bench_config,
    default_session,
    setup_tab_builder,
    task_parameters,
)

ROOT = app._default_tasks_root()
TERMINAL = "terminal_bench:local-check"
RAG = "internal:rag_research_team"


@pytest.mark.parametrize(
    "task",
    [
        "internal:numeric_param",
        "internal:code_param",
        "internal:multiobjective_convex",
        "llm4ad:online_bin_packing_local",
    ],
)
def test_visible_target_is_usable(task: str) -> None:
    """A target accepted by setup and the standard matrix should support an advertised live step."""
    bundle = load_task_bundle(task, ROOT)
    s = default_session(task, task_parameters(bundle["param"]))
    s.update(steps=1, batch_size=1, candidates=1, seeds=[1])
    assert s["targets"]
    (job,) = expand_matrix(RunConfig.from_dict(bench_config(s)))
    other = load_task_bundle(task, ROOT)
    assert _apply_trainable_selection(other, job.params)["trainable"]
    s["human_feedback"] = {"policy": "every_step"}
    gate = HumanGate(responder=lambda d: "keep")
    result = run_session(bundle, s, gate=gate)
    assert gate.log.summary()["answered"] == 1
    assert len(result["history"]) == 1 and set(result["final"]) == set(s["targets"])


def test_stub_does_not_dispatch_harbor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop at the external call boundary. An offline test must never start a container."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TRACE_BENCH_MODE", raising=False)
    bundle = load_task_bundle(TERMINAL, ROOT, {"harbor_model": "local-check"})
    s = default_session(TERMINAL, task_parameters(bundle["param"]))
    s.update(steps=1, batch_size=1, candidates=1)
    with patch(
        "trace_bench.terminal_bench.task.run_harbor_eval",
        side_effect=AssertionError("stub tried to start Harbor"),
    ) as call:
        result = run_session(bundle, s)
        call.assert_not_called()
        assert len(result["history"]) == 1


@pytest.mark.parametrize("mode", ["real", "stub"])
def test_dea_mode_before_model_calls(mode: str) -> None:
    """Check execution mode on the generation agent and evaluator before sending anything."""
    b = load_task_bundle("dea:demo", ROOT, {"auto_clone": False, "num_test": 0})
    s = default_session("dea:demo", task_parameters(b["param"]))
    s["mode"] = mode
    with patch("trace_bench.hitl_loop.optimize_with_human", return_value={}) as boundary:
        run_session(b, s, optimizer_llm=object())
        model, guide = boundary.call_args.args[:2]
        assert (model.options.mode, guide.options.mode) == (mode, mode)


def test_live_vs_replay_export() -> None:
    """Only recorded feedback is exported for the benchmark runner."""
    s = default_session(RAG, [{"name": "writer_prompt"}])
    s.update(human_feedback={"policy": "every_step"}, human_selection={"policy": "each_step"})
    (auto,) = bench_config(s)["trainers"][0]["params_variants"]
    assert not {"human_feedback", "human_selection"}.intersection(auto)
    automatic, replay = bench_config(s, replay="local.jsonl")["trainers"][0]["params_variants"]
    assert automatic == auto and replay["human_feedback"]["replay"] == "local.jsonl"
    assert "human_selection" not in replay


def test_gate_ownership_and_duplicate_answers() -> None:
    """A newly created review gate cannot see or answer the original gate's request."""
    gate = HumanGate(timeout=4)
    other = HumanGate(timeout=4)
    t = threading.Thread(target=gate.request, args=("feedback",))
    t.start()
    try:
        (request,) = gate.wait_for_pending(timeout=2)
        assert not pending_rows(other)
        assert "No such" in answer_request(other, request.request_id, "wrong")
        assert "Sent" in answer_request(gate, request.request_id, "correct")
        assert not gate.respond(request.request_id, "second")
    finally:
        gate.close()
        t.join(timeout=3)
    assert not t.is_alive() and gate.log.records[0]["final"] == "correct"


def test_repeated_registration_and_explicit_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check stock plugin ordering and duplicate handling with realistic title collisions."""
    pytest.importorskip("gradio")
    monkeypatch.setattr(app, "_EXTRA_TABS", app.OrderedDict())
    called = []
    title = "Human review"
    monkeypatch.setattr(app, "_entry_point_tabs", lambda: [(title, lambda gr: called.append("entry"))])
    app.register_ui_tab(title, lambda gr: called.append("old"))
    app.register_ui_tab(title, lambda gr: called.append("registered"))
    demo = app.build_ui(str(tmp_path), extra_tabs=[(title, lambda gr: called.append("explicit"))])
    assert called == ["explicit"] and demo.trace_bench_failed_tabs == []
    assert [c["props"].get("label") for c in demo.config["components"] if c["type"] == "tabitem"].count(
        title
    ) == 1


def test_unbound_setup(tmp_path: Path) -> None:
    """Mounting setup without a session owner intentionally leaves startup disabled."""
    pytest.importorskip("gradio")
    tab = setup_tab_builder("internal:numeric_param")
    demo = app.build_ui(
        str(tmp_path), extra_tabs=[("Optimisation setup", tab)], include_registered_tabs=False
    )
    (button,) = [
        c["props"]
        for c in demo.config["components"]
        if c["type"] == "button" and c["props"].get("value") == "Start session"
    ]
    assert button["interactive"] is False


def test_generated_target_after_new_interpreter() -> None:
    """Generated code labels exported by setup must remain resolvable in a fresh worker."""
    program = """
import json
from trace_bench.registry import load_task_bundle
from trace_bench.ui.app import _default_tasks_root
from trace_bench.ui.setup_tab import task_parameters
load_task_bundle('internal:numeric_param', _default_tasks_root())
b = load_task_bundle('internal:code_param', _default_tasks_root())
print(json.dumps([p['name'] for p in task_parameters(b['param'])]))
"""
    exported = json.loads(
        subprocess.check_output([sys.executable, "-c", program], text=True).splitlines()[-1]
    )
    clean_code = program.replace("load_task_bundle('internal:numeric_param', _default_tasks_root())", "")
    clean_code += """
from trace_bench.runner import _apply_trainable_selection
import sys
_apply_trainable_selection(b, {"trainable_params":json.loads(sys.argv[1])})
"""
    fresh = subprocess.run(
        [sys.executable, "-c", clean_code, json.dumps(exported)], text=True, capture_output=True, check=False
    )

    assert fresh.returncode == 0, fresh.stderr.splitlines()[-1]


def plan(tmp_path: Path) -> RunConfig:
    """Two tasks with independent domains and trainer-specific settings."""
    return RunConfig.from_dict(
        {
            "runs_dir": str(tmp_path),
            "tags": ["demo"],
            "mode": "stub",
            "tasks": [
                "internal:numeric_param",
                {"id": "internal:multi_param", "eval_kwargs": {"architecture": "native"}},
            ],
            "seeds": [11, 12],
            "trainers": [{"id": "PrioritySearch", "seeds": [45], "params": {"ps_steps": 1}}, "NoOpTrainer"],
        }
    )


def test_task_selection_roundtrip(tmp_path: Path) -> None:
    """Apply changes only to matching jobs, including resume and the run plan."""

    cfg = plan(tmp_path)
    before = expand_matrix(cfg)
    v = load_view(cfg, ROOT, 1)
    assert "float[1]" in v.names
    edited = v.apply(cfg, ROOT, ["float[1]"])
    after = RunConfig.from_dict(edited)
    assert after.snapshot() == {
        **cfg.snapshot(),
        "tasks": [
            cfg.snapshot()["tasks"][0],
            {**cfg.snapshot()["tasks"][1], "trainable_params": ["float[1]"]},
        ],
    }
    for old, new in zip(before, expand_matrix(after), strict=True):
        if new.task_id == "internal:multi_param":
            assert new.params["trainable_params"] == ["float[1]"] and new.job_id != old.job_id
            selected = _apply_trainable_selection(
                load_task_bundle(new.task_id, ROOT, new.task.eval_kwargs), new.params
            )
            assert len(selected["trainable"]) == 1
        else:
            assert old.job_id == new.job_id and old.params == new.params
    preview = app._preview_run(str(tmp_path), ROOT, json.dumps(edited), None, "", "editor")
    assert preview["tasks"][1]["trainable_params"] == ["float[1]"]
    assert cfg == plan(tmp_path)


@pytest.mark.parametrize("names", [[], "float", [" "], [False], ["float", "float"]])
def test_bad_task_targets(names: Any) -> None:
    """Malformed overrides must never turn into a full search."""
    with pytest.raises(ValueError, match="trainable_params"):
        expand_matrix(RunConfig.from_dict({"tasks": [{"id": RAG, "trainable_params": names}]}))


@pytest.mark.parametrize("field", ["trainable_params", "frozen_params"])
def test_conflicting_trainer_targets(field: str) -> None:
    """A target edit must not implicitly remove a variant's restriction."""
    cfg = RunConfig.from_dict(
        {
            "tasks": [{"id": RAG, "trainable_params": ["writer_prompt"]}],
            "trainers": [{"id": "PrioritySearch", "params": {field: ["other"]}}],
        }
    )
    with pytest.raises(ValueError, match="trainer"):
        expand_matrix(cfg)


def test_stale_settings_and_invalid_selection(tmp_path: Path) -> None:
    """Fail before any launch or mutation, including a change to real mode."""

    cfg = plan(tmp_path)
    for index in (-1, True, 2):
        with pytest.raises(ValueError):
            load_view(cfg, ROOT, index)
    v = load_view(cfg, ROOT, 0)
    for names in ([], ["wrong"], ["float", "float"]):
        with pytest.raises(ValueError):
            v.apply(cfg, ROOT, names)
    for change in ({"mode": "real"}, {"tasks": list(reversed(cfg.tasks))}, {"llm": {"model": "other"}}):
        changed = deepcopy(cfg)
        vars(changed).update(change)
        with pytest.raises(ValueError, match="Reload"):
            v.apply(changed, ROOT, ["float"])
    with pytest.raises(ValueError, match="Reload"):
        v.apply(cfg, "other", ["float"])


def test_cancel_review_and_reuse_browser(tmp_path: Path) -> None:
    """Cancel mid-feedback with no proposal, then start with a fresh gate and decision log."""

    cfg = plan(tmp_path)
    v = load_view(cfg, ROOT, 0)
    owner = Session()
    other = deepcopy(owner)
    assert other.gate is not owner.gate
    options = {
        "targets": ["float"],
        "steps": 1,
        "batch_size": 1,
        "candidates": 1,
        "human_feedback": {"policy": "every_step"},
        "human_selection": {"policy": "each_step"},
    }
    with patch(
        "opto.optimizers.OptoPrimeV2.propose", side_effect=AssertionError("proposal after cancel")
    ) as propose:
        owner.start(v, cfg, ROOT, "", options)
        try:
            (request,) = owner.gate.wait_for_pending(timeout=8)
            assert not other.gate.pending()
            with pytest.raises(ValueError, match="running"):
                owner.start(v, cfg, ROOT, "", options)
            first = owner.gate.log.path
        finally:
            owner.cancel()
            owner.worker.join(10)
        assert not owner.worker.is_alive() and owner.result["stopped"] == "cancelled"
        propose.assert_not_called()

    def propose_change(optimizer: Any) -> dict[Any, float]:
        """Guarantee a second distinct candidate even with an empty offline model response."""
        return {optimizer.parameters[0]: 123.0}

    proposal = patch("opto.optimizers.OptoPrimeV2.propose", autospec=True, side_effect=propose_change)
    with proposal:
        owner.start(v, cfg, ROOT, "", options)
        assert first != owner.gate.log.path
        assert not owner.gate.respond(request.request_id, "stale")
        for kind in ("feedback", "selection"):
            (req,) = owner.gate.wait_for_pending(timeout=8)
            assert req.kind == kind
            if kind == "selection":
                assert "index" in answer_request(owner.gate, req.request_id, "-1")
            assert "Sent" in answer_request(owner.gate, req.request_id, None, True)
            if kind == "feedback":
                for _ in range(100):
                    if req not in owner.gate.pending():
                        break
                    time.sleep(0.01)
        owner.worker.join(10)
        owner.cancel()
    assert owner.result["decisions"]["answered"] == 2
    assert owner.gate.log.path.is_file()
    assert set(owner.result["final"]) == {"float"}


def test_failure_restores_environment_and_leaves_dspy_unconfigured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Do not surface raw provider exceptions or preserve the previous secret in the environment."""

    cfg = plan(tmp_path)
    cfg.mode = "real"
    cfg.llm = {"provider": "openai", "model": "test-model"}
    v = load_view(cfg, ROOT, 0)
    owner = Session()
    previous = os.getenv("OPENAI_API_KEY")
    dspy = Mock()
    monkeypatch.setitem(sys.modules, "dspy", dspy)
    with patch("trace_bench.hitl_loop.run_session", side_effect=RuntimeError("test-only-value")):
        owner.start(
            v,
            cfg,
            ROOT,
            "test-only-value",
            {"targets": ["float"], "steps": 1, "candidates": 1, "batch_size": 1},
        )
        owner.worker.join(10)
    dspy.configure.assert_not_called()
    assert "RuntimeError" in caplog.text and "test-only-value" not in caplog.text
    assert "failed" in owner.status.lower() and "test-only-value" not in owner.status
    assert not owner.worker.is_alive() and os.getenv("OPENAI_API_KEY") == previous
    assert not any(b"test-only-value" in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())


def test_notebook_and_recording_bind_without_global_registration() -> None:
    """App construction must not leak callbacks or replay an unrelated run."""
    root = Path(__file__).resolve().parents[2]
    notebook = json.loads((root / "notebooks/11_information_retrieval_with_HITL.ipynb").read_text())
    code = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    script = (root / "scripts/make_hitl_video.py").read_text()
    for source in (code, script):
        assert "register_ui_tab" not in source and "review_gate=" in source
    assert "ui_gate.log.path" in code
    assert 'get_by_label("Run for Browse, Inspector and Compare"' in script


def test_suite_expansion_and_snapshot_keep_selected_targets(tmp_path: Path) -> None:
    """BBEH suite expansion must preserve the targets, even on a second pass in BenchRunner."""
    from trace_bench.registry import expand_special_tasks

    task = {"id": "hf:bbeh_eight", "trainable_params": ["prompt_template"]}
    cfg, root, _, _ = app._prepare_launch(
        str(tmp_path), ROOT, json.dumps({"tasks": [task]}), None, "", "editor"
    )
    assert len(cfg.tasks) > 1
    assert all(t.trainable_params == ["prompt_template"] for t in expand_special_tasks(cfg.tasks, root))


def test_draft_reaches_job_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Runner expansion must neither discard restrictions nor deduplicate distinct target subsets."""
    monkeypatch.chdir(tmp_path)
    cfg = {
        "tasks": [{"id": "internal:multi_param", "trainable_params": [f"float[{i}]"]} for i in range(2)],
        "trainers": ["NoOpTrainer"],
        "seeds": [1],
        "job_timeout": 0,
        "mode": "stub",
        "run_id": "target-check",
    }
    log, run = app._unified_run(str(tmp_path), ROOT, json.dumps(cfg), None, "", "editor")
    assert run == "target-check", log
    jobs = [json.loads(path.read_text()) for path in (tmp_path / run / "jobs").glob("*/job_meta.json")]
    assert len(jobs) == 2
    assert {job["raw_params"]["trainable_params"][0] for job in jobs} == {"float[0]", "float[1]"}
    for job in jobs:
        selection = job["trainable_selection"]
        assert len(selection["trainable"]) == 1 and len(selection["frozen"]) == 2


def test_reject_partial_embedding(tmp_path: Path) -> None:
    """A notebook callback and a gate must be connected as a pair."""
    pytest.importorskip("gradio")
    with pytest.raises(ValueError, match="both"):
        app.build_ui(str(tmp_path), review_gate=HumanGate())


def test_error_before_review_rejects_stale_or_invalid_plan(tmp_path: Path) -> None:
    """No worker or provider call may start for invalid controls."""

    cfg = plan(tmp_path)
    owner = Session()
    v = load_view(cfg, ROOT, 0)
    options = {"targets": ["float"], "steps": 1, "batch_size": 1, "candidates": 1}
    for invalid in [
        {"steps": -1},
        {"targets": []},
        {"human_selection": {"policy": "each_step", "top_k": 0}},
        {"human_feedback": {"policy": "unrecognized"}},
    ]:
        with pytest.raises(ValueError):
            owner.start(v, cfg, ROOT, "", {**options, **invalid})
    cfg.mode = "real"
    with pytest.raises(ValueError, match="Reload"):
        owner.start(v, cfg, ROOT, "", options)
    assert not owner.worker.is_alive() and not (tmp_path / "hitl").exists()


@pytest.mark.parametrize("task", ["internal:numeric_param", "internal:multiobjective_convex"])
def test_local_live_optimizer_default_keeps_explicit_overrides(task: str) -> None:
    """Use JSON proposals with local Ollama while retaining explicit choices and offline defaults."""

    cfg = RunConfig.from_dict(
        {"mode": "real", "llm": {"provider": "ollama", "model": "ollama_chat/test"}, "tasks": [task]}
    )
    assert load_view(cfg, ROOT, 0).optimizer == "OptoPrime"
    cfg.trainers[0].optimizer = "OptoPrimeV2"
    assert load_view(cfg, ROOT, 0).optimizer == "OptoPrimeV2"
    cfg.trainers[0].optimizer = None
    cfg.mode = "stub"
    assert load_view(cfg, ROOT, 0).optimizer == ("OPROv2" if "convex" in task else "OptoPrimeV2")


def test_frozen_trainer_params_stay_frozen_in_live_setup(tmp_path: Path) -> None:
    """Live setup must not expand the intersection of trainer permissions."""

    cfg = plan(tmp_path)
    cfg.trainers[0].params_variants[0]["frozen_params"] = ["float[1]"]
    cfg.trainers[1].params_variants[0]["trainable_params"] = ["float[0]", "float[1]"]
    view = load_view(cfg, ROOT, 1)
    assert view.selectable == ["float[0]"]
    with pytest.raises(ValueError):
        view.validate(cfg, ROOT, ["float[1]"])
    cfg.trainers[1].params_variants[0]["trainable_params"] = ["float[1]"]
    with pytest.raises(ValueError, match="trainer"):
        load_view(cfg, ROOT, 1)


def test_generated_target_legacy_ambiguity_is_atomic() -> None:
    """Repeated generated aliases must never update multiple parameters or vanish silently."""
    from types import SimpleNamespace

    from trace_bench.hitl_loop import parameter_names, set_param_values

    a, b = [SimpleNamespace(name=f"__code4_copy:{i}", _data=i) for i in range(2)]
    assert parameter_names([a, b]) == ["__code[0]", "__code[1]"]
    for ambiguous in ("__code", "__code4_copy"):
        with pytest.raises(ValueError):
            set_param_values([a, b], {ambiguous: 2})
        assert [a._data, b._data] == [0, 1]
    set_param_values([a], {"__code4_copy": 3})
    assert a._data == 3


@pytest.mark.parametrize(
    "scores,pick,label",
    [
        ([-3.0], 0, "No distinct proposal"),
        ([-3.0, -3.0], 0, "Tied"),
        ([-3.0, -5.0], 0, "Kept current"),
        ([-3.0, 0.0], 1, "+3"),
        ([1.0, 0.25], 1, "-0.75"),
    ],
)
def test_review_score_evidence(scores: list[float], pick: int, label: str) -> None:
    """Distinguish no usable change, rejected proposals, ties and actual same-batch gains."""

    assert label in step_summary({"step": 0, "candidate_scores": scores, "chosen": pick})


def test_notebook_owns_both_tabs_despite_stale_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rerunning notebook setup in a kernel with old registered tabs must bind the current gate."""
    pytest.importorskip("gradio")
    old = Mock()
    monkeypatch.setattr(
        app, "_EXTRA_TABS", app.OrderedDict([("Optimisation setup", old), ("Human review", old)])
    )
    demo = app.build_ui(
        str(tmp_path), review_gate=HumanGate(), session_setup={"task_id": "internal:numeric_param"}
    )
    old.assert_not_called()
    assert demo.trace_bench_failed_tabs == []
    assert not {"Optimisation setup", "Human review"}.intersection(demo.trace_bench_extra_tabs)
