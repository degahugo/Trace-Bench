"""A minimal optimisation loop with a human in it, for any Trace model.

One step: run the model on a minibatch, collect feedback (the human adds
theirs when the feedback policy fires), let the optimiser propose
``candidates`` updates, score each on the same minibatch, then keep the best
one, or the one a human picks when the selection policy fires. The current
parameters are always candidate 0, so a step can keep them.

Everything a human did is in the gate's :class:`~trace_bench.hitl.DecisionLog`;
the per-step history is returned, and ``ledger`` (``trace_bench.usage``)
counts model runs under ``run_role`` and stops at its limit.

It is a harness, not a trainer: for benchmarks over seeds and trainers use
BenchRunner, whose ``human_feedback`` variant replays this loop's log.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from trace_bench.hitl import (FeedbackPolicy, HumanFeedbackGuide, HumanGate, SelectionPolicy, choose_candidate)
from trace_bench.usage import BudgetExceeded, UsageLedger

__all__ = ["optimize_with_human", "run_session", "weighted_scalarizer", "param_values", "set_param_values"]


_GENERATED_CODE = re.compile(r"^__code\d+_copy$")


def _name(p: Any) -> str:
    return str(getattr(p, "name", "") or "").split(":", 1)[0]


def parameter_names(params: Sequence[Any]) -> List[str]:
    """Disambiguate repeated names by model order, independent of global Trace counters."""
    # Trace assigns a process-wide counter to generated code even before the ":N" suffix.
    bases = [_GENERATED_CODE.sub("__code", _name(p)) for p in params]
    counts = Counter(bases)
    seen: Counter[str] = Counter()
    keys = []
    for base in bases:
        keys.append(base if counts[base] == 1 else f"{base}[{seen[base]}]")
        seen[base] += 1
    if len(set(keys)) != len(keys):
        raise ValueError("Parameter names conflict with indexed parameter labels")
    return keys


def param_values(params: Sequence[Any], labels: Optional[Dict[int, str]] = None) -> Dict[str, Any]:
    """Snapshot each independently editable parameter."""
    keys = parameter_names(params) if labels is None else [labels[id(p)] for p in params]
    return {key: p.data for key, p in zip(keys, params)}


def set_param_values(params: Sequence[Any], values: Dict[str, Any], labels: Optional[Dict[int, str]] = None) -> None:
    """Apply a partial snapshot, refusing ambiguous legacy keys before any write."""
    keys = parameter_names(params) if labels is None else [labels[id(p)] for p in params]
    bases = Counter(_name(p) for p in params)
    for key, p in zip(keys, params):
        base = _name(p)
        if key != "__code" and key.startswith("__code[") and "__code" in values:
            raise ValueError("Repeated parameter name requires an indexed target")
        if key != base and base in values:
            if not _GENERATED_CODE.fullmatch(base) or bases[base] != 1 or key in values:
                raise ValueError("Repeated parameter name requires an indexed target")
            values = {**values, key: values[base]}
    for key, p in zip(keys, params):
        if key in values:
            p._data = values[key]


def optimize_with_human(
    model: Any,
    guide: Any,
    train: Sequence[Tuple[Any, Any]],
    optimizer: Any,
    *,
    steps: int = 4,
    candidates: int = 3,
    batch_size: int = 2,
    feedback_policy: FeedbackPolicy = FeedbackPolicy("never"),
    selection_policy: SelectionPolicy = SelectionPolicy("never"),
    gate: Optional[HumanGate] = None,
    ledger: Optional[UsageLedger] = None,
    run_role: str = "model_run",
    on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
    review_final: bool = False,
    labels: Optional[Dict[int, str]] = None,
    scalarize: Optional[Callable[[Dict[str, float]], float]] = None,
) -> Dict[str, Any]:
    """Optimise ``optimizer.parameters`` of ``model`` on ``train`` = [(input, info), ...].

    Candidates are compared on the guide's score, or on ``scalarize(guide.get_score_dict(...))``
    when given (several metrics, e.g. :func:`weighted_scalarizer`).
    """
    from opto.trainer.utils import batchify

    if steps < 0 or candidates < 0 or batch_size <= 0 or (steps and not train):
        raise ValueError("Expected non-negative steps and candidates, positive batch size and training data")
    gate = gate or HumanGate(responder=lambda d: None)
    hguide = HumanFeedbackGuide(guide, gate, feedback_policy, calls_per_step=batch_size)
    params = [p for p in optimizer.parameters if getattr(p, "trainable", False)]
    labels = labels or dict(zip(map(id, params), parameter_names(params)))
    ledger = ledger or UsageLedger()
    history: List[Dict[str, Any]] = []
    stopped = "steps"

    def check_cancelled() -> None:
        """Stop between calls, including when a waiting reviewer cancels."""
        if gate.closed:
            raise InterruptedError("Session cancelled")

    def run(x: Any) -> Any:
        check_cancelled()
        ledger.reserve(run_role)
        return model(x)

    def one_score(x: Any, out: Any, info: Any) -> float:
        check_cancelled()
        if scalarize is None:
            return float(hguide.metric(x, out, info))
        return float(scalarize(hguide.get_score_dict(x, out, info)))

    def batch_score(batch: Sequence[Tuple[Any, Any]]) -> float:
        with hguide.evaluation_context():
            return sum(one_score(x, run(x).data, info) for x, info in batch) / len(batch)

    for step in range(steps):
        t0 = time.time()
        batch = [train[(step * batch_size + j) % len(train)] for j in range(batch_size)]
        current = param_values(params, labels)
        try:
            outputs = [run(x) for x, _ in batch]
            fbs = []
            for (x, info), out in zip(batch, outputs):
                check_cancelled()
                fbs.append(hguide.get_feedback(x, out.data, info))
            check_cancelled()
            optimizer.zero_feedback()
            optimizer.backward(batchify(*outputs), batchify(*[f for _, f in fbs]).data)
            pool = [current]
            for _ in range(candidates):
                check_cancelled()
                update = optimizer.propose()
                optimizer.project(update)
                cand = {**current, **{labels[id(p)]: v for p, v in update.items() if id(p) in labels}}
                if cand not in pool:
                    pool.append(cand)
            if scalarize is None:
                scores = [sum(float(s) for s, _ in fbs) / len(fbs)]
            else:
                with hguide.evaluation_context():
                    scores = [sum(one_score(x, o.data, i) for (x, i), o in zip(batch, outputs)) / len(batch)]
            for cand in pool[1:]:
                set_param_values(params, cand, labels)
                scores.append(batch_score(batch))
        except InterruptedError:
            if not gate.closed:
                raise
            stopped = "cancelled"
            break
        except BudgetExceeded:
            stopped = "budget"
            break
        finally:
            set_param_values(params, current, labels)

        def describe(c: Dict[str, Any]) -> Dict[str, Any]:
            return {k: v for k, v in c.items() if v != current.get(k)} or {"(unchanged)": "keep current values"}

        index, decision = choose_candidate(gate, selection_policy, pool, scores, step=step, describe=describe,
                                           is_final=review_final and step == steps - 1)
        if gate.closed:
            stopped = "cancelled"
            break
        set_param_values(params, pool[index], labels)
        row = {
            "step": step,
            "batch": [str(info.get("id", i)) if isinstance(info, dict) else str(i) for i, (_, info) in enumerate(batch)],
            "score_before": scores[0],
            "candidate_scores": scores,
            "chosen": index,
            "chosen_by": "human" if decision is not None and decision.source == "human" else "auto",
            "human_feedback": any(r.get("kind") == "feedback" and r.get("step") == step and r.get("source") == "human"
                                  for r in gate.log.records),
            "changed": describe(pool[index]) if index else {},
            "candidates": [describe(c) if i else {} for i, c in enumerate(pool)],
            "seconds": round(time.time() - t0, 3),
        }
        history.append(row)
        if on_step:
            on_step(row)
    return {"history": history, "final": param_values(params, labels), "stopped": stopped,
            "decisions": gate.log.summary(), "usage": ledger.summary()}


def weighted_scalarizer(weights: Dict[str, float], minimize: Sequence[str] = ()) -> Callable[[Dict[str, float]], float]:
    """``sum(w * metric)``, with metrics in ``minimize`` counted negatively."""
    if (not isinstance(weights, dict) or not weights
            or any(not isinstance(k, str) or not k or type(v) not in (int, float)
                   or not math.isfinite(v) or v < 0 for k, v in weights.items())
            or not any(weights.values())):
        raise ValueError("Expected finite non-negative metric weights with a positive weight")
    if isinstance(minimize, str) or any(not isinstance(k, str) or not k for k in minimize):
        raise ValueError("minimize must list metric names")
    low = set(minimize)

    def scalar(metrics: Dict[str, float]) -> float:
        """Require a complete, finite score for the requested metrics."""
        if any(k not in metrics or not math.isfinite(float(metrics[k])) for k in weights):
            raise ValueError("Missing or non-finite weighted metric")
        return sum(float(w) * (-1.0 if k in low else 1.0) * float(metrics[k]) for k, w in weights.items())

    return scalar


def review_policies(session: Dict[str, Any]) -> Tuple[FeedbackPolicy, SelectionPolicy]:
    """Validate the review policies before dispatching a worker or building a model."""
    hf, hs = dict(session.get("human_feedback") or {}), dict(session.get("human_selection") or {})
    fpolicy = FeedbackPolicy(mode=hf.pop("policy", "never"), **{k: hf[k] for k in ("k", "patience", "min_delta", "threshold") if k in hf})
    spolicy = SelectionPolicy(mode=hs.pop("policy", "never"), **{k: hs[k] for k in ("top_k", "margin") if k in hs})
    return fpolicy, spolicy


def run_session(
    bundle: Dict[str, Any],
    session: Dict[str, Any],
    *,
    gate: Optional[HumanGate] = None,
    optimizer_llm: Any = None,
    optimizer: Any = None,
    ledger: Optional[UsageLedger] = None,
    on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run :func:`optimize_with_human` on a task bundle from a session config.

    ``session`` is the dict written by the 'Optimisation setup' tab
    (``trace_bench.ui.setup_tab``): architecture, targets, objective, feedback
    template, human feedback and selection policies, steps, candidates, batch size.
    Use the same single-node and model optimiser defaults as BenchRunner.
    """
    from trace_bench.architectures import apply_architecture
    from trace_bench.feedback import FeedbackTemplateGuide
    from opto import trace
    from opto.trace.nodes import ParameterNode
    from trace_bench.runner import _default_optimizer_name, _select_trainables, _stub_bundle, _stub_llm

    fpolicy, spolicy = review_policies(session)
    obj = session.get("objective") or {}
    mode = obj.get("mode", "scalar")
    if mode not in ("scalar", "weighted"):
        raise ValueError(f"Live selection does not support {mode!r}. Use scalar or weighted.")
    scalarize = weighted_scalarizer(obj.get("weights", {}), obj.get("minimize", [])) if mode == "weighted" else None
    architecture = session.get("architecture") or (session.get("architectures") or ["native"])[0]
    if "mode" in session and session["mode"] not in ("stub", "real"):
        raise ValueError("Session mode must be stub or real")
    native_names = []
    if architecture != "native" and "targets" in session:
        native = bundle["param"]
        nodes = [native] if isinstance(native, ParameterNode) else native.parameters()
        native_names = parameter_names([p for p in nodes if p.trainable])
    bundle = apply_architecture(bundle, architecture)
    model, guide = bundle["param"], bundle["guide"]
    if "mode" in session and hasattr(guide, "set_trace_bench_context"):
        context = {"mode": session["mode"], "task_id": session.get("task", "")}
        if session.get("artifacts_dir"):
            context["artifacts_dir"] = session["artifacts_dir"]
        guide.set_trace_bench_context(**context)
    optimizer_name = session.get("optimizer") or _default_optimizer_name(model)
    if optimizer_name not in {"OptoPrime", "OptoPrimeV2", "OPROv2"}:
        raise ValueError("Unsupported interactive optimizer")
    if isinstance(model, ParameterNode):
        # Match opto.trainer.train without copying the parameter or its graph identity.
        @trace.model
        class SingleNodeModel:
            def __init__(self, param: ParameterNode) -> None:
                """Expose the original node as a module parameter."""
                self.param = param

            def forward(self, x: Any) -> ParameterNode:
                """The node itself represents the candidate answer."""
                return self.param

        model = SingleNodeModel(model)
    trainable = [p for p in model.parameters() if getattr(p, "trainable", False)]
    names = parameter_names(trainable)
    labels = dict(zip(map(id, trainable), names))
    if "targets" in session:
        targets = session["targets"]
        if not isinstance(targets, (list, tuple)) or not targets:
            raise ValueError("Select one or more targets")
        if not all(isinstance(t, str) for t in targets) or len(set(targets)) != len(targets):
            raise ValueError(f"Select distinct targets. Available targets are {names}")
        if native_names and set(targets) == set(native_names):
            targets = names
        if not targets:
            raise ValueError("This architecture has no trainable parameters")
        _select_trainables(model, include=list(targets))
    trainable = [p for p in trainable if p.trainable]
    selected_ids = set(map(id, trainable))
    if optimizer is not None and any(id(p) not in selected_ids for p in optimizer.parameters if p.trainable):
        raise ValueError("Optimizer contains parameters outside the selected targets")
    template = session.get("feedback_template") or "raw"
    if template != "raw":
        guide = FeedbackTemplateGuide(guide, template)
    offline = session.get("mode") == "stub"
    if optimizer is None:
        from opto import optimizers

        if offline and optimizer_llm is None:
            optimizer_llm = _stub_llm(bundle, "stub_optimizer_llm")
        objective = (bundle.get("optimizer_kwargs") or {}).get("objective")
        kwargs = {"objective": objective} if objective else {}
        kwargs.update(session.get("optimizer_kwargs") or {})
        optimizer = getattr(optimizers, optimizer_name)(trainable, llm=optimizer_llm, **kwargs)
    ds = bundle["train_dataset"]
    restore_client = offline and hasattr(model, "llm")
    if restore_client:
        previous = model.llm
        _stub_bundle(bundle, "stub")
    try:
        return optimize_with_human(
            model, guide, list(zip(ds["inputs"], ds["infos"])), optimizer,
            steps=int(session.get("steps", 4)), candidates=int(session.get("candidates", 3)),
            batch_size=int(session.get("batch_size", 2)), feedback_policy=fpolicy, selection_policy=spolicy,
            gate=gate, ledger=ledger, run_role=str(session.get("run_role", "model_run")), on_step=on_step,
            scalarize=scalarize, review_final=True, labels=labels,
        )
    finally:
        if restore_client:
            object.__setattr__(model, "llm", previous)
