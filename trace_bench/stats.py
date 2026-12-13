"""Small, dependency-free statistics for comparing optimisation results.

WHY THIS EXISTS
---------------
Optimisation gains on LLM tasks are often of the same size as evaluation
noise (sampling temperature, stochastic environments, small validation sets).
Three questions recur for every dataset:

* How noisy is one evaluation of one candidate? -> :func:`noise_floor`
  (repeat the evaluation of the *same* state; uncached LLM calls).
* Is candidate B better than A on the *same* examples? -> :func:`paired_comparison`
  (paired t-test, exact sign test, bootstrap CI, effect size).
* What is the spread across seeds? -> :func:`describe`.

Pure Python (``math`` + ``random``) so it runs wherever Trace-Bench runs;
results match SciPy to 1e-9 (tested when SciPy is installed).
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Sequence

__all__ = [
    "describe",
    "noise_floor",
    "paired_comparison",
    "paired_evaluations",
    "student_t_sf",
    "student_t_ppf",
    "sign_test",
]


def _clean(xs: Sequence[Any]) -> List[float]:
    out = []
    for x in xs:
        try:
            v = float(x)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(v):
            out.append(v)
    return out


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _sd(xs: Sequence[float]) -> float:
    n = len(xs)
    if n < 2 or max(xs) == min(xs):  # exact 0 for identical values (no float residue)
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


# --------------------------------------------------------------- t distribution
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz)."""
    tiny, eps = 1e-300, 3e-16
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 10000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def student_t_sf(t: float, df: float) -> float:
    """P(T > t) for Student's t with ``df`` degrees of freedom."""
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    x = df / (df + t * t)
    tail = 0.5 * _betainc(df / 2.0, 0.5, x)
    return tail if t >= 0 else 1.0 - tail


def student_t_ppf(q: float, df: float) -> float:
    """Quantile of Student's t (bisection on :func:`student_t_sf`)."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must be in (0, 1)")
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if 1.0 - student_t_sf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test p-value (ties excluded)."""
    if any(type(n) is not int or n < 0 for n in (wins, losses)):
        raise ValueError("wins and losses must be non-negative integers")
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    if n - 2 * k <= 1:
        return 1.0
    term = total = 1
    for i in range(1, k + 1):
        term = term * (n - i + 1) // i
        total += term
    tail = total / (1 << n)
    return min(1.0, 2.0 * tail)


# --------------------------------------------------------------- public API
def describe(values: Sequence[Any], confidence: float = 0.95) -> Dict[str, Any]:
    """Mean, SD and t-based CI of finite values (e.g. one score per seed)."""
    xs = _clean(values)
    n = len(xs)
    out: Dict[str, Any] = {"n": n, "n_dropped": len(values) - n, "mean": None, "sd": None,
                           "min": None, "max": None, "ci_low": None, "ci_high": None}
    if n == 0:
        return out
    m = _mean(xs)
    sd = _sd(xs) if n >= 2 else None  # undefined for a single value
    out.update(mean=m, sd=sd, min=min(xs), max=max(xs))
    if n >= 2:
        half = student_t_ppf(0.5 + confidence / 2.0, n - 1) * sd / math.sqrt(n)
        out.update(ci_low=m - half, ci_high=m + half)
    return out


def noise_floor(repeated_scores: Sequence[Any], confidence: float = 0.95) -> Dict[str, Any]:
    """Noise of one evaluation, from repeated evaluations of the same state.

    ``repeated_scores``: the aggregate score of k >= 2 independent evaluations
    of one unchanged candidate (no response cache!). Returns the SD and the
    *minimum detectable difference* between two single evaluations,
    ``t_{conf, k-1} * sd * sqrt(2)``: a gain smaller than this is
    indistinguishable from re-running the same candidate.
    """
    xs = _clean(repeated_scores)
    k = len(xs)
    out: Dict[str, Any] = {"k": k, "mean": _mean(xs) if xs else None, "sd": None, "min_detectable_diff": None,
                           "all_identical": None}
    if k < 2:
        return out
    sd = _sd(xs)
    out["sd"] = sd
    out["all_identical"] = max(xs) == min(xs)
    out["min_detectable_diff"] = student_t_ppf(0.5 + confidence / 2.0, k - 1) * sd * math.sqrt(2.0)
    return out


def paired_evaluations(
    left: dict[str, Any], right: dict[str, Any], *, external: bool = False,
    include_cases: bool = False, **kwargs: Any,
) -> dict[str, Any]:
    """Align by split and unique ID. Only materialize individual gains for interactive views."""
    a, b = left.get("per_example"), right.get("per_example")
    if not isinstance(a, list) or not isinstance(b, list) or not a or not b:
        raise ValueError("no per-example scores for this split")
    if len(a) != len(b):
        raise ValueError(f"different example counts: {len(a)} vs {len(b)}")
    if any(part.get("n", len(a)) != len(a) for part in (left, right)):
        raise ValueError("inconsistent example counts")
    if left.get("dataset") != right.get("dataset"):
        raise ValueError("different evaluation splits")
    if external and "example_ids" not in left and "example_ids" not in right:
        # ExternalRunWriter historically accepts positionally paired vectors.
        positions = [str(i + 1) for i in range(len(a))] if include_cases else None
        return {**paired_comparison(a, b, case_ids=positions, **kwargs), "identity_verified": False,
                "warning": "External scores paired by position only. Example identity is unverified."}
    if not isinstance(left.get("dataset"), str) or not left["dataset"].strip():
        raise ValueError("missing evaluation split")
    x, y = left.get("example_ids"), right.get("example_ids")
    for ids in (x, y):
        if (not isinstance(ids, list) or len(ids) != len(a)
                or not all(isinstance(i, str) and i.strip() for i in ids) or len(set(ids)) != len(ids)):
            raise ValueError("missing, invalid or duplicate example IDs")
    if set(x) != set(y):
        raise ValueError("different example IDs")
    scores = dict(zip(y, b))
    return {**paired_comparison(a, [scores[i] for i in x], case_ids=x if include_cases else None, **kwargs),
            "identity_verified": True}


def paired_comparison(
    a: Sequence[Any],
    b: Sequence[Any],
    *,
    n_boot: int = 5000,
    seed: int = 0,
    confidence: float = 0.95,
    tie_tol: float = 0.0,
    case_ids: Sequence[str] | None = None,
    descriptive_only: bool = False,
) -> Dict[str, Any]:
    """Compare B against A on the same examples (``b[i] - a[i]``).

    Pairs with a missing value or non-finite score or change are dropped (reported
    in ``n_dropped``). Returns the mean difference, paired t-test, exact sign
    test, percentile-bootstrap CI and Cohen's d_z. Interactive summaries can
    skip inference and request rows with the same filtering as the statistics.
    """
    if len(a) != len(b):
        raise ValueError(f"paired_comparison needs equal lengths, got {len(a)} and {len(b)}")
    if case_ids is not None and len(case_ids) != len(a):
        raise ValueError("Expected one case ID per score pair")
    pairs = []
    cases = []
    for i, (x, y) in enumerate(zip(a, b)):
        cx, cy = _clean([x]), _clean([y])
        if cx and cy and math.isfinite(cy[0] - cx[0]):
            pairs.append((cx[0], cy[0]))
            if case_ids is not None:
                cases.append({"case": case_ids[i], "before": cx[0], "after": cy[0], "gain": cy[0] - cx[0]})
    n = len(pairs)
    d = [y - x for x, y in pairs]
    wins = sum(1 for v in d if v > tie_tol)
    losses = sum(1 for v in d if v < -tie_tol)
    out: Dict[str, Any] = {"n": n, "n_dropped": len(a) - n, "mean_a": None, "mean_b": None, "mean_diff": None,
                           "wins": wins, "losses": losses, "ties": n - wins - losses}
    if case_ids is not None:
        out["cases"] = cases
    if n:
        out.update(mean_a=_mean([x for x, _ in pairs]), mean_b=_mean([y for _, y in pairs]), mean_diff=_mean(d))
    if descriptive_only:
        return out
    out.update(sd_diff=None, t=None, df=None, p_t=None, p_sign=sign_test(wins, losses),
               ci_low=None, ci_high=None, d_z=None)
    if n < 2:
        return out
    sd = _sd(d)
    out["sd_diff"] = sd
    out["df"] = n - 1
    if sd == 0.0:
        md = out["mean_diff"]
        out.update(t=(0.0 if md == 0 else None), p_t=(1.0 if md == 0 else 0.0),
                   ci_low=md, ci_high=md, d_z=(0.0 if md == 0 else None))
        if md:
            out["undefined_reason"] = "zero variance in paired differences"
        return out
    t = out["mean_diff"] / (sd / math.sqrt(n))
    out.update(t=t, p_t=min(1.0, 2.0 * student_t_sf(abs(t), n - 1)), d_z=out["mean_diff"] / sd)
    rng = random.Random(seed)
    boots = sorted(_mean([d[rng.randrange(n)] for _ in range(n)]) for _ in range(max(1, n_boot)))
    lo_i = int(math.floor((1 - confidence) / 2 * (len(boots) - 1)))
    hi_i = int(math.ceil((1 + confidence) / 2 * (len(boots) - 1)))
    out.update(ci_low=boots[lo_i], ci_high=boots[hi_i])
    return out
