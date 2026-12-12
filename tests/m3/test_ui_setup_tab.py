"""Optimisation setup tab: targets from any model, scoring, feedback, human policies -> session and BenchRunner config."""
from __future__ import annotations

import pytest

from trace_bench.config import RunConfig
from trace_bench.ui.setup_tab import bench_config, default_session, preview_feedback, setup_tab_builder, task_parameters


def _model():
    from opto import trace

    @trace.model
    class Agent:
        def __init__(self):
            self.prompt = trace.node("Answer briefly.", trainable=True, name="prompt", description="system prompt")
            self.k = trace.node(2, trainable=True, name="k")
            self.fixed = trace.node("not trainable", name="fixed")

        def forward(self, x):
            return self.prompt

    return Agent()


def test_targets_and_default_session():
    params = task_parameters(_model())
    assert [(p["name"], p["type"]) for p in params] == [("k", "int"), ("prompt", "str")]
    assert params[1]["description"] == "system prompt"
    s = default_session("internal:x", params, metrics=["acc", "words"])
    assert s["targets"] == ["k", "prompt"] and s["objective"]["weights"] == {"acc": 1.0, "words": 1.0}


def test_bench_config_variants_are_valid_runconfigs():
    s = default_session("internal:x", task_parameters(_model()), ["acc", "words"])
    s.update(targets=["prompt"], feedback_template="score_first", trainers=["PrioritySearch", "NoOpTrainer"],
             objective={"mode": "pareto", "weights": {"acc": 1}, "minimize": ["words"]},
             human_feedback={"policy": "first_k", "k": 2}, trainer_params={"PrioritySearch": {"ps_steps": 2}})
    auto_only = bench_config(s)
    assert [len(t["params_variants"]) for t in auto_only["trainers"]] == [1, 1]
    cfg = bench_config(s, replay="runs/decisions.jsonl", match="payload.info.id")
    ps = cfg["trainers"][0]["params_variants"]
    assert ps[0] == {"ps_steps": 2, "num_candidates": 3, "batch_size": 2,
                     "trainable_params": ["prompt"], "feedback_template": "score_first"}
    assert ps[1]["human_feedback"] == {"policy": "first_k", "k": 2, "replay": "runs/decisions.jsonl",
                                       "match": "payload.info.id"}
    assert cfg["tasks"][0]["eval_kwargs"] == {"objective_mode": "pareto", "objective_weights": {"acc": 1},
                                              "objective_minimize": ["words"]}
    rc = RunConfig.from_dict(cfg)
    assert len(rc.trainers) == 2 and rc.seeds == [1, 2, 3]
    s["human_feedback"] = {"policy": "never"}
    assert len(bench_config(s, replay="x.jsonl")["trainers"][0]["params_variants"]) == 1


def test_preview_feedback():
    sample = {"task": "Q?", "response": "A.", "info": {"answer": "B"}, "score": 0.5, "feedback": "Wrong."}
    assert preview_feedback("raw", sample) == "Wrong."
    assert preview_feedback("contrastive", sample).startswith("Task: Q?\nYour answer: A.\nExpected: B")
    assert preview_feedback("{feedback} ({score})", sample) == "Wrong. (0.5)"
    assert "no sample" in preview_feedback("raw", None)


def test_tab_builds_with_gradio(tmp_path):
    pytest.importorskip("gradio")
    from trace_bench.ui import build_ui

    started = []
    builder = setup_tab_builder("internal:x", _model(), metrics=["acc"], on_start=lambda s: started.append(s) or "ok")
    demo = build_ui(str(tmp_path), extra_tabs=[("Optimisation setup", builder)], include_registered_tabs=False)
    assert demo.trace_bench_failed_tabs == [] and "Optimisation setup" in demo.trace_bench_extra_tabs
