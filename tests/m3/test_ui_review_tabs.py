"""Optimisation setup and human review controls for embedded UI sessions."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from trace_bench.config import RunConfig
from trace_bench.hitl import DecisionLog, FeedbackPolicy, HumanFeedbackGuide, HumanGate
from trace_bench.ui import build_ui
from trace_bench.ui.human_tab import (
    answer_request,
    gate_tab_builder,
    pending_rows,
    request_detail,
)
from trace_bench.ui.setup_tab import (
    bench_config,
    default_session,
    preview_feedback,
    setup_tab_builder,
    task_parameters,
)


def _model() -> Any:
    """Create an agent with two selectable targets and one frozen value."""
    from opto import trace

    @trace.model
    class Agent:
        def __init__(self) -> None:
            self.prompt = trace.node(
                "Answer briefly.", trainable=True, name="prompt", description="system prompt"
            )
            self.k = trace.node(2, trainable=True, name="k")
            self.fixed = trace.node("not trainable", name="fixed")

        def forward(self, x: Any) -> Any:
            return self.prompt

    return Agent()


def test_targets_and_default_session() -> None:
    params = task_parameters(_model())
    assert [(p["name"], p["type"]) for p in params] == [("k", "int"), ("prompt", "str")]
    assert params[1]["description"] == "system prompt"
    s = default_session("internal:x", params, metrics=["acc", "words"])
    assert s["targets"] == ["k", "prompt"] and s["objective"]["weights"] == {"acc": 1.0, "words": 1.0}


def test_bench_config_variants_are_valid_runconfigs() -> None:
    s = default_session("internal:x", task_parameters(_model()), ["acc", "words"])
    s.update(
        targets=["prompt"],
        feedback_template="score_first",
        trainers=["PrioritySearch", "NoOpTrainer"],
        objective={"mode": "pareto", "weights": {"acc": 1}, "minimize": ["words"]},
        human_feedback={"policy": "first_k", "k": 2},
        trainer_params={"PrioritySearch": {"ps_steps": 2}},
    )
    auto_only = bench_config(s)
    assert [len(t["params_variants"]) for t in auto_only["trainers"]] == [1, 1]
    cfg = bench_config(s, replay="runs/decisions.jsonl", match="payload.info.id")
    ps = cfg["trainers"][0]["params_variants"]
    assert ps[0] == {
        "ps_steps": 2,
        "num_candidates": 3,
        "batch_size": 2,
        "trainable_params": ["prompt"],
        "feedback_template": "score_first",
    }
    assert ps[1]["human_feedback"] == {
        "policy": "first_k",
        "k": 2,
        "replay": "runs/decisions.jsonl",
        "match": "payload.info.id",
    }
    assert cfg["tasks"][0]["eval_kwargs"] == {
        "objective_mode": "pareto",
        "objective_weights": {"acc": 1},
        "objective_minimize": ["words"],
    }
    rc = RunConfig.from_dict(cfg)
    assert len(rc.trainers) == 2 and rc.seeds == [1, 2, 3]
    s["human_feedback"] = {"policy": "never"}
    assert len(bench_config(s, replay="x.jsonl")["trainers"][0]["params_variants"]) == 1


def test_preview_feedback() -> None:
    sample = {"task": "Q?", "response": "A.", "info": {"answer": "B"}, "score": 0.5, "feedback": "Wrong."}
    assert preview_feedback("raw", sample) == "Wrong."
    assert preview_feedback("contrastive", sample).startswith("Task: Q?\nYour answer: A.\nExpected: B")
    assert preview_feedback("{feedback} ({score})", sample) == "Wrong. (0.5)"
    assert "no sample" in preview_feedback("raw", None)


class _Guide:
    def get_feedback(self, task: str, response: str, info: Any = None, **kw: Any) -> tuple[float, str]:
        """Provide a deterministic draft for both reviewer actions."""
        return 0.0, "machine says: wrong year"


def test_reviewer_answers_running_optimiser(tmp_path: Path) -> None:
    gate = HumanGate(log=DecisionLog(tmp_path / "d.jsonl"), timeout=10)
    guide = HumanFeedbackGuide(_Guide(), gate, FeedbackPolicy("every_step"))
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", guide("q", "1901", "1900")))
    t.start()
    pend = gate.wait_for_pending()
    rows = pending_rows(gate)
    assert [r["request_id"] for r in rows] == [pend[0].request_id] and rows[0]["policy"] == "every_step"
    det = request_detail(gate, rows[0]["request_id"])
    assert det["draft"] == "machine says: wrong year" and det["payload"]["response"] == "1901"
    assert "Empty answer" in answer_request(gate, rows[0]["request_id"], "   ")
    assert answer_request(gate, rows[0]["request_id"], "Use the context date.") == "Sent."
    t.join(5)
    assert out["r"] == (0.0, "machine says: wrong year\n\nHuman feedback: Use the context date.")
    assert "No such pending" in answer_request(gate, rows[0]["request_id"], "late")
    assert gate.log.summary()["answered"] == 1


def test_accept_draft(tmp_path: Path) -> None:
    gate = HumanGate(timeout=10)
    guide = HumanFeedbackGuide(_Guide(), gate, FeedbackPolicy("every_step"), merge="replace")
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", guide("q", "a", "b")))
    t.start()
    rid = gate.wait_for_pending()[0].request_id
    assert answer_request(gate, rid, None, use_draft=True) == "Sent."
    t.join(5)
    assert out["r"][1] == "machine says: wrong year"
    rec = gate.log.records[0]
    assert rec["edited"] is False and rec["source"] == "human"


@pytest.mark.parametrize("title", ["Optimisation setup", "Human review"])
def test_tab_builds_with_gradio(tmp_path: Path, title: str) -> None:
    """Each tab can independently override its built-in builder."""
    pytest.importorskip("gradio")
    if title == "Optimisation setup":
        started = []
        builder = setup_tab_builder(
            "internal:x", _model(), metrics=["acc"], on_start=lambda s: started.append(s) or "ok"
        )
    else:
        builder = gate_tab_builder(HumanGate())
    demo = build_ui(str(tmp_path), extra_tabs=[(title, builder)], include_registered_tabs=False)
    assert demo.trace_bench_failed_tabs == []
    assert title in demo.trace_bench_extra_tabs
