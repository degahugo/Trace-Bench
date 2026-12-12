"""Count and cap LLM usage per role (agent, optimiser, judge, ...).

WHY THIS EXISTS
---------------
Comparing optimisation strategies is only fair at equal cost, and assignments
fix a development budget ("48 calls, 3 proposals"). :class:`MeteredLLM` wraps
any LLM callable (OpenTrace ``LLM``, ``DummyLLM``, a plain function) and
records each call in a shared :class:`UsageLedger`: calls, tokens when the
response reports them, and wall time. A ledger with ``limits`` raises
:class:`BudgetExceeded` *before* the call that would exceed a limit, so a run
stops at the budget instead of silently spending more.

Example::

    ledger = UsageLedger(limits={"agent": 48})
    team.llm = MeteredLLM(team.llm, ledger, role="agent")
    ...
    ledger.summary()  # {"agent": {"calls": 48, "tokens": ..., "seconds": ...}}
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, Optional

__all__ = ["BudgetExceeded", "MeteredLLM", "UsageLedger", "token_counts"]


class BudgetExceeded(RuntimeError):
    """Raised before a call that would exceed a role's call limit."""


class UsageLedger:
    """Thread-safe per-role counters with optional call limits."""

    # Shared, not copied: trainers deep-copy guides and agents (one copy per
    # candidate or thread), but there is one human, one log and one budget.
    def __deepcopy__(self, memo: dict):
        return self

    def __copy__(self):
        return self

    def __init__(self, limits: Optional[Dict[str, int]] = None) -> None:
        self.limits = dict(limits or {})
        self._lock = threading.Lock()
        self._usage: Dict[str, Dict[str, float]] = {}

    def _row(self, role: str) -> Dict[str, float]:
        return self._usage.setdefault(role, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0})

    def reserve(self, role: str) -> None:
        with self._lock:
            row = self._row(role)
            limit = self.limits.get(role)
            if limit is not None and row["calls"] >= limit:
                raise BudgetExceeded(f"{role}: call budget of {limit} reached")
            row["calls"] += 1

    def record(self, role: str, seconds: float, prompt_tokens: int = 0, completion_tokens: int = 0,
               total_tokens: int = 0) -> None:
        with self._lock:
            row = self._row(role)
            row["seconds"] += seconds
            row["prompt_tokens"] += prompt_tokens
            row["completion_tokens"] += completion_tokens
            row["total_tokens"] = row.get("total_tokens", 0) + max(total_tokens, prompt_tokens + completion_tokens)

    def calls(self, role: Optional[str] = None) -> int:
        with self._lock:
            if role is not None:
                return int(self._usage.get(role, {}).get("calls", 0))
            return int(sum(r["calls"] for r in self._usage.values()))

    def remaining(self, role: str) -> Optional[int]:
        limit = self.limits.get(role)
        return None if limit is None else max(0, limit - self.calls(role))

    def summary(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            out = {}
            for role, r in sorted(self._usage.items()):
                out[role] = {**{k: int(v) for k, v in r.items() if k != "seconds"}, "seconds": round(r["seconds"], 3)}
                if role in self.limits:
                    out[role]["limit"] = self.limits[role]
            return out


def token_counts(usage: Any) -> tuple[int, int, int]:
    """Read optional chat or responses counters without invalidating a successful call."""
    def count(name: str) -> int:
        """Ignore invalid counters from third-party response objects."""
        try:
            value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
            if isinstance(value, (str, int, float)) and not isinstance(value, bool):
                return max(0, int(value))
        except (TypeError, ValueError, OverflowError, AttributeError):
            return 0
        return 0

    prompt = count("prompt_tokens") or count("input_tokens")
    completion = count("completion_tokens") or count("output_tokens")
    return prompt, completion, max(count("total_tokens"), prompt + completion)


class MeteredLLM:
    """Callable wrapper: ``MeteredLLM(llm, ledger, role)(*args, **kwargs)``.

    Every other attribute is delegated to the wrapped LLM, so it can replace
    the original wherever an LLM object is expected.
    """

    # Shared, not copied: trainers deep-copy guides and agents (one copy per
    # candidate or thread), but there is one human, one log and one budget.
    def __deepcopy__(self, memo: dict):
        return self

    def __copy__(self):
        return self

    def __init__(self, llm: Any, ledger: UsageLedger, role: str = "agent") -> None:
        self.llm = llm
        self.ledger = ledger
        self.role = role

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.ledger.reserve(self.role)
        start = time.perf_counter()
        response = self.llm(*args, **kwargs)
        try:
            usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
            counts = token_counts(usage)
        except Exception as exc:
            logging.getLogger(__name__).warning("Usage unavailable (%s)", type(exc).__name__)
            counts = (0, 0, 0)
        self.ledger.record(self.role, time.perf_counter() - start, *counts)
        return response

    def __getattr__(self, name: str) -> Any:
        if name == "llm":
            raise AttributeError(name)
        return getattr(self.llm, name)
