"""Per-example / per-metric evaluation and objective-aware best-state selection."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import pytest

import trace_bench.runner as R
from trace_bench.config import RunConfig

from . import _sweep

objectives = pytest.importorskip("opto.trainer.objectives")
ObjectiveConfig = objectives.ObjectiveConfig
REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("seed", range(40))
def test_scalar_rule_keeps_best_valid_candidate(seed: int) -> None:
    """Preserve scalar ordering and reject pairs with no valid measurement."""
    rng = random.Random(seed)
    pick = lambda: rng.choice([None, 0.1, 0.5, 0.5, 0.9, -3.0, "nan?"])  # noqa: E731
    si, sf = pick(), pick()
    init, fin = {"s": "init"}, {"s": "final"}
    for bundle in ({}, {"objective_config": ObjectiveConfig(mode="scalar")}):
        valid = [(score, i) for i, score in enumerate((si, sf)) if isinstance(score, float)]
        if not valid:
            with pytest.raises(ValueError):
                R._choose_best(bundle, {"score": si}, {"score": sf}, init, fin)
            continue
        expected, idx = max(valid)
        best, val, sel = R._choose_best(bundle, {"score": si}, {"score": sf}, init, fin)
        assert (best, val) == ((init, fin)[idx], expected)
        assert sel["rule"] == "scalar_max"


def _mo(mi, mf, cfg, si=0.0, sf=0.0):
    return R._choose_best({"objective_config": cfg}, {"score": si, "metrics": mi},
                          {"score": sf, "metrics": mf}, {"s": "init"}, {"s": "final"})


def test_weighted_with_minimize_overrides_scalar():
    cfg = ObjectiveConfig(mode="weighted", weights={"err": 1.0, "cost": 1.0}, minimize=frozenset({"err", "cost"}))
    # scalar says final is better, but final has higher error+cost
    best, val, sel = _mo({"err": 0.1, "cost": 0.1}, {"err": 0.5, "cost": 0.2}, cfg, si=0.2, sf=0.9)
    assert best == {"s": "init"} and val == 0.2 and sel == {
        "rule": "objective_config:weighted", "chosen": "initial",
        "metrics_initial": {"err": 0.1, "cost": 0.1}, "metrics_final": {"err": 0.5, "cost": 0.2}}


def test_pareto_dominance_and_tie_keeps_final():
    cfg = ObjectiveConfig(mode="pareto", weights={"a": 1.0, "b": 1.0})
    assert _mo({"a": 0.5, "b": 0.5}, {"a": 0.6, "b": 0.5}, cfg)[2]["chosen"] == "final"
    assert _mo({"a": 0.6, "b": 0.5}, {"a": 0.5, "b": 0.5}, cfg)[2]["chosen"] == "initial"
    # non-dominated pair, equal weighted sum -> tie -> final kept (historical preference)
    assert _mo({"a": 0.7, "b": 0.3}, {"a": 0.3, "b": 0.7}, cfg)[2]["chosen"] == "final"
    # identical metrics -> final
    assert _mo({"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}, cfg)[2]["chosen"] == "final"


@pytest.mark.parametrize("mi,mf", [(None, {"a": 1.0}), ({}, {"a": 1.0}), ({"a": 1.0}, None)])
def test_missing_metrics_fall_back_to_scalar(mi, mf):
    best, val, sel = _mo(mi, mf, ObjectiveConfig(mode="pareto"), si=0.4, sf=0.3)
    assert sel["rule"] == "scalar_max" and best == {"s": "init"} and val == 0.4


def test_objective_failure_is_reported_not_raised():
    cfg = ObjectiveConfig(mode="weighted", required_metrics=frozenset({"must"}))
    best, val, sel = _mo({"a": 1.0}, {"a": 2.0}, cfg, si=0.9, sf=0.1)
    assert sel["rule"] == "scalar_max" and "objective selection failed" in sel["note"]


class _MOGuide:
    def __call__(self, x, y, info):
        return float(y == info), "fb"

    def get_score_dict(self, x, y, info):
        return {"acc": float(y == info), "len": float(len(str(y)))}


class _BrokenMOGuide(_MOGuide):
    def get_score_dict(self, x, y, info):
        raise RuntimeError("no usage recorded")


def test_score_dataset_details_and_broken_score_dict():
    ds = {"inputs": ["a", "bb", "c"], "infos": ["a", "x", "c"]}
    out = R._score_dataset({"param": lambda x: x, "guide": _MOGuide()}, ds, "validate_dataset")
    assert out["score"] == pytest.approx(2 / 3) and out["per_example"] == [1.0, 0.0, 1.0]
    assert out["metrics"] == pytest.approx({"acc": 2 / 3, "len": 4 / 3})
    bad = R._score_dataset({"param": lambda x: x, "guide": _BrokenMOGuide()}, ds, "validate_dataset")
    assert bad["score"] == pytest.approx(2 / 3) and bad["metrics"] is None and "no usage" in bad["metrics_error"]


@pytest.mark.parametrize("task_id", _sweep.task_ids())
def test_score_dataset_on_every_task(task_id):
    """Scalar score unchanged (= mean of per_example); metrics only for guides that
    override get_score_dict, with the ObjectiveConfig metric names when set."""
    bundle = _sweep.load_bundle(task_id)
    if bundle is None:
        pytest.skip("task not loadable offline")
    name, ds = R._evaluation_dataset(bundle)
    n = min(len(ds["inputs"]), 3)
    small = {"inputs": ds["inputs"][:n], "infos": (ds.get("infos") or ds.get("info"))[:n]}
    with _sweep.time_limit(240):
        out = R._score_dataset(bundle, small, name)
    if out["score"] is None or "per_example" not in out:
        pytest.skip(f"evaluation error on this task: {out['feedback'][:80]}")
    assert out["n"] == n == len(out["per_example"])
    assert out["score"] == pytest.approx(sum(out["per_example"]) / n)
    has = R._guide_has_score_dict(bundle["guide"])
    assert ("metrics" in out) == has
    cfg = bundle.get("objective_config")
    if has and out.get("metrics") and cfg is not None and cfg.weights:
        assert set(cfg.weights) <= set(out["metrics"])


@pytest.mark.parametrize("task_id,mode", [("internal:multiobjective_convex", "weighted"),
                                          ("internal:multiobjective_convex", "pareto"),
                                          ("internal:multiobjective_bbeh", "pareto"),
                                          ("internal:numeric_param", None)])
def test_end_to_end_evaluation_artifact(tmp_path, task_id, mode):
    os.chdir(REPO_ROOT)
    task = {"id": task_id, "eval_kwargs": ({"objective_mode": mode} if mode else {})}
    cfg = RunConfig.from_dict({"runs_dir": str(tmp_path), "mode": "stub", "seeds": [1], "tasks": [task],
                               "trainers": [{"id": "NoOpTrainer"}]})
    summary = R.BenchRunner(cfg).run()
    job = next((tmp_path / summary.run_id / "jobs").iterdir())
    meta = json.loads((job / "job_meta.json").read_text())
    ev = json.loads((job / "artifacts" / "evaluation.json").read_text())
    res = json.loads((job / "results.json").read_text())
    assert meta["evaluation_file"].endswith("evaluation.json")
    assert ev["val_initial"]["n"] == len(ev["val_initial"]["per_example"])
    assert res["score_val_initial"] == pytest.approx(ev["val_initial"]["score"])
    if mode:
        assert ev["selection"]["rule"] == f"objective_config:{mode}"
        assert meta["metrics_val_final"]
        if "convex" in task_id:
            assert {"base_loss", "reg_loss"} <= set(meta["metrics_val_final"])
    else:
        assert ev["selection"]["rule"] == "scalar_max" and meta["metrics_val_final"] is None
    assert "val_final_vs_initial" in ev and ev["val_final_vs_initial"]["n"] == ev["val_initial"]["n"]


def test_test_split_metrics_on_best_state():
    """Synthetic bundle with val/test splits: test metrics recorded on the best state."""
    from opto import trace

    p = trace.node("a", trainable=True)
    bundle = {"param": p, "guide": _MOGuide(),
              "objective_config": ObjectiveConfig(mode="weighted", weights={"acc": 1.0})}
    init = R._score_dataset(bundle, {"inputs": ["q"], "infos": ["a"]}, "validate_dataset")
    p._data = "b"
    fin = R._score_dataset(bundle, {"inputs": ["q"], "infos": ["a"]}, "validate_dataset")
    best, val, sel = R._choose_best(bundle, init, fin, {"kind": "ParameterNode", "parameter": {"value": "a"}},
                                    {"kind": "ParameterNode", "parameter": {"value": "b"}})
    assert sel["chosen"] == "initial"
    R._apply_model_state(p, best)
    test = R._score_dataset(bundle, {"inputs": ["q", "r"], "infos": ["a", "a"]}, "test_dataset")
    rec = R._evaluation_record(init, fin, test, sel)
    assert rec["test"]["metrics"]["acc"] == 1.0 and rec["selection"]["chosen"] == "initial"
