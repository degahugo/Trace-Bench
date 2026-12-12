"""Human-in-the-loop primitives for any Trace-Bench task.

WHY THIS EXISTS
---------------
Comparing "fully automatic" optimisation with "human-assisted" optimisation is
only meaningful if *when* the human intervenes, *what* they saw, and *what*
they changed are fixed in advance and recorded. This module provides the three
pieces every such experiment needs, independent of the task or the optimiser:

* policies that decide when to ask a human (feedback) and when to let a human
  pick a candidate (selection);
* a :class:`HumanGate` that hands a request to a UI or a callback and returns
  an answer, with a timeout and a default so an absent human never blocks a
  run forever;
* an append-only :class:`DecisionLog` (JSONL) recording every request with its
  draft, the final answer, who produced it, and how long it took.

:class:`HumanFeedbackGuide` combines them: it wraps any ``Guide`` and, when the
feedback policy fires, adds the human's text to the machine feedback. It never
changes the score, so the metric of a human-assisted run stays comparable with
an automatic one.
"""
from __future__ import annotations

import json
import math
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

try:  # OpenTrace is optional at import time (pure policies still work).
    from opto.trainer.guide import Guide as _GuideBase
except Exception:  # pragma: no cover
    _GuideBase = object  # type: ignore[assignment,misc]

__all__ = [
    "FeedbackPolicy",
    "SelectionPolicy",
    "Decision",
    "DecisionLog",
    "HumanGate",
    "HumanFeedbackGuide",
    "ReplayResponder",
    "choose_candidate",
]

_FEEDBACK_MODES = ("never", "every_step", "first_k", "on_stagnation", "low_score")
_SELECTION_MODES = ("never", "each_step", "close_scores", "final")


def _finite(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeedbackPolicy:
    """When to ask a human for feedback.

    Modes (``step`` is 0-based; ``history`` holds one score per past step):

    * ``never`` - fully automatic baseline;
    * ``every_step`` - ask at every step;
    * ``first_k`` - ask during the first ``k`` steps, then automatic
      ("at the beginning, then auto");
    * ``on_stagnation`` - ask when the best score of the last ``patience``
      steps did not beat the earlier best by more than ``min_delta``;
    * ``low_score`` - ask when the current score is below ``threshold``.
    """

    mode: str = "never"
    k: int = 1
    patience: int = 2
    min_delta: float = 0.0
    threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.mode not in _FEEDBACK_MODES:
            raise ValueError(f"mode must be one of {_FEEDBACK_MODES}, got {self.mode!r}")
        if self.k < 0 or self.patience < 1 or self.min_delta < 0:
            raise ValueError("k >= 0, patience >= 1 and min_delta >= 0 are required")

    def should_ask(self, step: int, history: Sequence[Any] = (), score: Any = None) -> bool:
        if self.mode == "never":
            return False
        if self.mode == "every_step":
            return True
        if self.mode == "first_k":
            return step < self.k
        if self.mode == "low_score":
            v = _finite(score)
            return v is not None and v < self.threshold
        # on_stagnation
        hist = [v for v in (_finite(h) for h in history) if v is not None]
        if len(hist) <= self.patience:
            return False
        before, recent = hist[: -self.patience], hist[-self.patience:]
        return max(recent) <= max(before) + self.min_delta


@dataclass(frozen=True)
class SelectionPolicy:
    """When a human picks among candidates, and how many they see.

    * ``never`` - the optimiser's own choice;
    * ``each_step`` - a human picks at every step;
    * ``close_scores`` - a human picks only when the best two candidates are
      within ``margin`` (the automatic choice would be a coin flip);
    * ``final`` - a human picks once, among the final ``top_k``.
    """

    mode: str = "never"
    top_k: int = 3
    margin: float = 0.02

    def __post_init__(self) -> None:
        if self.mode not in _SELECTION_MODES:
            raise ValueError(f"mode must be one of {_SELECTION_MODES}, got {self.mode!r}")
        if self.top_k < 1 or self.margin < 0:
            raise ValueError("top_k >= 1 and margin >= 0 are required")

    def shortlist(self, scores: Sequence[Any]) -> List[int]:
        """Indices of the ``top_k`` best finite scores, best first (stable)."""
        scored = [(i, _finite(s)) for i, s in enumerate(scores)]
        scored = [(i, s) for i, s in scored if s is not None]
        scored.sort(key=lambda t: (-t[1], t[0]))
        return [i for i, _ in scored[: self.top_k]]

    def should_ask(self, scores: Sequence[Any], is_final: bool = False) -> bool:
        short = self.shortlist(scores)
        if len(short) < 2 or self.mode == "never":
            return False
        if self.mode == "each_step":
            return True
        if self.mode == "final":
            return bool(is_final)
        s0, s1 = _finite(scores[short[0]]), _finite(scores[short[1]])
        return abs(s0 - s1) <= self.margin  # type: ignore[operator]


# ---------------------------------------------------------------------------
# Decision log
# ---------------------------------------------------------------------------

@dataclass
class Decision:
    request_id: str
    kind: str  # "feedback" | "selection" | any custom kind
    step: Optional[int]
    created_at: float
    payload: Dict[str, Any] = field(default_factory=dict)  # what the human saw
    draft: Any = None  # machine proposal shown to the human, if any
    final: Any = None  # what was applied
    source: str = "pending"  # "human" | "default" | "auto"
    status: str = "pending"  # "answered" | "timeout" | "cancelled"
    answered_at: Optional[float] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def latency_s(self) -> Optional[float]:
        return None if self.answered_at is None else self.answered_at - self.created_at

    @property
    def edited(self) -> Optional[bool]:
        if self.draft is None or self.final is None:
            return None
        return self.draft != self.final

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["latency_s"] = self.latency_s
        d["edited"] = self.edited
        return d


class DecisionLog:
    """Append-only JSONL log, safe to share between threads."""

    # Shared, not copied: trainers deep-copy guides and agents (one copy per
    # candidate or thread), but there is one human, one log and one budget.
    def __deepcopy__(self, memo: dict):
        return self

    def __copy__(self):
        return self

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self.records: List[Dict[str, Any]] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, decision: Decision) -> None:
        from trace_bench.artifacts import sanitize_for_json

        rec = sanitize_for_json(decision.to_dict())
        with self._lock:
            self.records.append(rec)
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    @staticmethod
    def read(path: str | Path) -> List[Dict[str, Any]]:
        out = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    def summary(self) -> Dict[str, Any]:
        recs = list(self.records)
        answered = [r for r in recs if r.get("status") == "answered"]
        humans = [r for r in answered if r.get("source", "human") == "human"]
        lat = [r["latency_s"] for r in humans if isinstance(r.get("latency_s"), (int, float))]
        return {
            "requests": len(recs),
            "answered": len(answered),
            "timeouts": sum(1 for r in recs if r.get("status") == "timeout"),
            "edited": sum(1 for r in humans if r.get("edited") is True),
            "human": len(humans),
            "replayed": sum(r.get("source") == "replay" for r in answered),
            "human_seconds": round(sum(lat), 3),
            "by_kind": {k: sum(1 for r in recs if r.get("kind") == k) for k in sorted({r.get("kind") for r in recs})},
        }


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------

class HumanGate:
    """Hand requests to a human and wait for the answer, with a timeout.

    Two ways to answer:

    * ``responder=callable(decision) -> answer``: answered synchronously
      (a notebook ``input()``, a scripted human in tests, an LLM stand-in);
    * no responder: :meth:`request` blocks; a UI polls :meth:`pending` and
      calls :meth:`respond`. After ``timeout`` seconds the ``default`` is used
      and the decision is logged as a timeout, so a run never hangs.

    Several requests may be pending at once (parallel workers).
    """

    # Shared, not copied: trainers deep-copy guides and agents (one copy per
    # candidate or thread), but there is one human, one log and one budget.
    def __deepcopy__(self, memo: dict):
        return self

    def __copy__(self):
        return self

    def __init__(
        self,
        responder: Optional[Callable[[Decision], Any]] = None,
        log: Optional[DecisionLog] = None,
        timeout: Optional[float] = 600.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.responder = responder
        self.log = log or DecisionLog()
        self.timeout = timeout
        self.clock = clock
        self._cond = threading.Condition()
        self._pending: Dict[str, Decision] = {}
        self._answers: Dict[str, Any] = {}
        self._closed = False

    def _apply_answer(self, d: Decision, answer: Any, default: Any) -> None:
        """Record the effective response before publishing a decision to the log."""
        if answer is None or (isinstance(answer, str) and not answer.strip()):
            d.final, d.source, d.status = default, "default", "missing"
            return
        if d.kind == "selection" and d.payload.get("options"):
            if isinstance(answer, str) and answer.strip().isdecimal():
                answer = int(answer)
            if type(answer) is not int or answer not in [o["index"] for o in d.payload["options"]]:
                d.final, d.source, d.status = default, "default", "invalid"
                return
        source = "replay" if isinstance(self.responder, ReplayResponder) else "human"
        d.final, d.source, d.status = answer, source, "answered"

    def request(
        self,
        kind: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        default: Any = None,
        draft: Any = None,
        step: Optional[int] = None,
        timeout: Optional[float] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Decision]:
        d = Decision(request_id=uuid.uuid4().hex, kind=kind, step=step, created_at=self.clock(),
                     payload=dict(payload or {}), draft=draft, meta=dict(meta or {}))
        if self.responder is not None:
            try:
                answer = self.responder(d)
                self._apply_answer(d, answer, default)
            except Exception as exc:
                d.final, d.source, d.status = default, "default", "error"
                d.meta["error"] = f"{type(exc).__name__}: {exc}"
            d.answered_at = self.clock()
            self.log.append(d)
            return d.final, d
        wait = self.timeout if timeout is None else timeout
        deadline = None if wait is None else time.monotonic() + wait
        with self._cond:
            if self._closed:
                d.final, d.source, d.status, d.answered_at = default, "default", "cancelled", self.clock()
                self.log.append(d)
                return d.final, d
            self._pending[d.request_id] = d
            self._cond.notify_all()
            while d.request_id not in self._answers and not self._closed:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    break
                self._cond.wait(remaining)
            self._pending.pop(d.request_id, None)
            if d.request_id in self._answers:
                self._apply_answer(d, self._answers.pop(d.request_id), default)
            else:
                d.final, d.source = default, "default"
                d.status = "cancelled" if self._closed else "timeout"
            d.answered_at = self.clock()
        self.log.append(d)
        return d.final, d

    def pending(self) -> List[Decision]:
        with self._cond:
            return sorted(self._pending.values(), key=lambda x: x.created_at)

    def wait_for_pending(self, timeout: float = 5.0) -> List[Decision]:
        deadline = time.monotonic() + timeout
        with self._cond:
            while not self._pending and time.monotonic() < deadline:
                self._cond.wait(max(0.0, deadline - time.monotonic()))
            return sorted(self._pending.values(), key=lambda x: x.created_at)

    def respond(self, request_id: str, answer: Any) -> bool:
        with self._cond:
            if self._closed or request_id not in self._pending or request_id in self._answers:
                return False
            self._answers[request_id] = answer
            self._cond.notify_all()
            return True

    @property
    def closed(self) -> bool:
        """Whether the session owner has cancelled outstanding and future requests."""
        with self._cond:
            return self._closed

    def close(self) -> None:
        """Release every waiting request with its default."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()


# ---------------------------------------------------------------------------
# Guide wrapper
# ---------------------------------------------------------------------------

def replay_policy(options: Dict[str, Any]) -> FeedbackPolicy:
    """Validate benchmark replay options before reading decisions or starting a job."""
    if not isinstance(options, dict) or not isinstance(options.get("replay"), str) or not options["replay"].strip():
        raise ValueError("human_feedback requires a replay path")
    if type(options.get("reuse", False)) is not bool or not isinstance(options.get("match", ""), str):
        raise ValueError("human_feedback requires boolean reuse and a string match path")
    calls = options.get("calls_per_step", 1)
    if type(calls) is not int or calls < 1 or options.get("merge", "append") not in ("append", "prepend", "replace"):
        raise ValueError("Invalid human_feedback merge strategy or calls_per_step")
    return FeedbackPolicy(mode=options.get("policy", "first_k"),
                          **{k: options[k] for k in ("k", "patience", "min_delta", "threshold") if k in options})


class HumanFeedbackGuide(_GuideBase):  # type: ignore[misc]
    """Wrap a guide; add human feedback when ``policy`` fires. Score is untouched.

    A *step* is ``calls_per_step`` consecutive guide calls (set it to the
    optimiser batch size); ``history`` is the mean score of each past step.
    During evaluation (``with guide.evaluation_context():``, used by the
    runner's scoring loop) the human is never asked.

    ``merge``: ``"append"`` (machine feedback, then the human's),
    ``"prepend"``, or ``"replace"``. An empty or ``None`` answer keeps the
    machine feedback unchanged.
    """

    # Shared, not copied: trainers deep-copy guides and agents (one copy per
    # candidate or thread), but there is one human, one log and one budget.
    def __deepcopy__(self, memo: dict):
        return self

    def __copy__(self):
        return self

    def __init__(
        self,
        base: Any,
        gate: HumanGate,
        policy: FeedbackPolicy = FeedbackPolicy("never"),
        *,
        calls_per_step: int = 1,
        merge: str = "append",
        header: str = "Human feedback:",
    ) -> None:
        if merge not in ("append", "prepend", "replace"):
            raise ValueError("merge must be append|prepend|replace")
        if calls_per_step < 1:
            raise ValueError("calls_per_step must be >= 1")
        self._base = base
        self.gate = gate
        self.policy = policy
        self.calls_per_step = calls_per_step
        self.merge = merge
        self.header = header
        self._lock = threading.Lock()
        self._calls = 0
        self._step_scores: List[float] = []
        self.history: List[float] = []
        self._eval_depth = 0

    # Delegate everything else (get_score_dict, set_trace_bench_context, ...).
    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "_base":
            raise AttributeError(name)
        return getattr(self._base, name)

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        with self._lock:
            self._eval_depth += 1
        inner = getattr(self._base, "evaluation_context", None)
        try:
            if callable(inner):
                with inner():
                    yield
            else:
                yield
        finally:
            with self._lock:
                self._eval_depth -= 1

    @property
    def step(self) -> int:
        return self._calls // self.calls_per_step

    def _base_feedback(self, task, response, info, **kwargs):
        fn = getattr(self._base, "get_feedback", None)
        if callable(fn):
            return fn(task, response, info, **kwargs)
        return self._base(task, response, info, **kwargs)

    def get_feedback(self, task, response, info=None, **kwargs):
        score, feedback = self._base_feedback(task, response, info, **kwargs)
        with self._lock:
            evaluating = self._eval_depth > 0
            step = self.step
            history = list(self.history)
            if not evaluating:
                v = _finite(score)
                if v is not None:
                    self._step_scores.append(v)
                self._calls += 1
                if self._calls % self.calls_per_step == 0 and self._step_scores:
                    self.history.append(sum(self._step_scores) / len(self._step_scores))
                    self._step_scores = []
        if evaluating or not self.policy.should_ask(step, history, score):
            return score, feedback
        answer, _ = self.gate.request(
            "feedback",
            {"task": task, "response": response, "info": info, "score": score, "feedback": feedback},
            default=None, draft=feedback, step=step, meta={"policy": self.policy.mode},
        )
        if answer is None or (isinstance(answer, str) and not answer.strip()):
            return score, feedback
        text = str(answer).strip()
        if self.merge == "replace":
            return score, text
        if self.merge == "prepend":
            return score, f"{self.header} {text}\n\n{feedback}"
        return score, f"{feedback}\n\n{self.header} {text}"

    def get_score_dict(self, task, response, info=None, **kwargs):
        fn = getattr(self._base, "get_score_dict", None)
        if callable(fn):
            return fn(task, response, info, **kwargs)
        with self.evaluation_context():
            score = self.get_feedback(task, response, info, **kwargs)[0]
        return score if isinstance(score, dict) else {"score": float(score)}

    def forward(self, task, response, info=None, **kwargs):
        return self.get_feedback(task, response, info, **kwargs)

    def __call__(self, task, response, info=None, **kwargs):
        return self.get_feedback(task, response, info, **kwargs)

    def metric(self, task, response, info=None, **kwargs):
        with self.evaluation_context():
            return self.get_feedback(task, response, info, **kwargs)[0]


# ---------------------------------------------------------------------------
# Replay and candidate choice
# ---------------------------------------------------------------------------

def _dig(obj: Any, path: str) -> Any:
    for part in path.split("."):
        if isinstance(obj, dict):
            obj = obj.get(part)
        else:
            obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


class ReplayResponder:
    """Answer requests with the answers of a recorded session (a DecisionLog).

    Replaying makes a human-assisted run repeatable: the same human answers
    can be applied over several seeds or trainers, and compared with the
    automatic run on equal terms. Only answered records of ``kind`` are used.

    ``match=None`` replays answers in order. ``match="payload.info.id"``
    (any dotted path into the decision) returns the first unused answer
    recorded for the same value, e.g. the same case; requests with no
    recorded answer get ``None``, which keeps the machine feedback.
    ``reuse=True`` (with ``match``) treats answers as annotations of their
    case: given again each time the case comes back.
    """

    def __init__(self, records: Sequence[Dict[str, Any]], kind: str = "feedback", match: Optional[str] = None,
                 reuse: bool = False) -> None:
        self.records = [r for r in records if r.get("kind") == kind and r.get("status") == "answered"
                        and r.get("source", "human") == "human" and r.get("final") not in (None, "")]
        self.match = match
        self.reuse = reuse
        self._used: set = set()
        self._lock = threading.Lock()

    def __call__(self, decision: Decision) -> Any:
        view = {"kind": decision.kind, "step": decision.step, "payload": decision.payload, "meta": decision.meta}
        key = _dig(view, self.match) if self.match else None
        with self._lock:
            for i, rec in enumerate(self.records):
                if i in self._used:
                    continue
                if self.match and (key is None or _dig(rec, self.match) != key):
                    continue
                if not self.reuse:
                    self._used.add(i)
                return rec["final"]
        return None

    @property
    def remaining(self) -> int:
        return len(self.records) - len(self._used)


def choose_candidate(
    gate: Optional[HumanGate],
    policy: SelectionPolicy,
    candidates: Sequence[Any],
    scores: Sequence[Any],
    *,
    step: Optional[int] = None,
    is_final: bool = False,
    describe: Callable[[Any], Any] = lambda c: c,
) -> Tuple[int, Optional[Decision]]:
    """Index of the candidate to keep, and the decision if a human was asked.

    The automatic choice is the best finite score (first on ties). When the
    policy fires, the human sees the shortlist (``describe(candidate)`` and its
    score) with the automatic choice as draft, and answers an index into
    ``candidates``; an invalid or missing answer keeps the automatic choice.
    """
    if len(candidates) != len(scores):
        raise ValueError("candidates and scores must have the same length")
    short = policy.shortlist(scores)
    auto = short[0] if short else 0
    if gate is None or not policy.should_ask(scores, is_final=is_final):
        return auto, None
    payload = {"options": [{"index": i, "score": scores[i], "candidate": describe(candidates[i])} for i in short]}
    answer, decision = gate.request("selection", payload, default=auto, draft=auto, step=step,
                                    meta={"policy": policy.mode})
    return answer, decision
