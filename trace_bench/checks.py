"""Task- and candidate-level sanity checks that apply to every Trace-Bench task.

WHY THIS EXISTS
---------------
Three failure modes recur whatever the dataset, and each can make an
optimisation result look better than it is:

* **Split leakage** - the same example in train and test (or validation)
  turns "generalisation" into recall. :func:`check_split_overlap`
  compares content fingerprints, not indices.
* **Bad candidates** - an optimiser's parsing glitch writes part of its own
  JSON (``"suggestion":``, another parameter's key) into a prompt, or a prompt
  memorises training answers. :func:`validate_candidate` flags both by
  comparing the candidate with the initial state.
* **Lenient metrics** - a guide that gives credit to an empty answer, to
  "I don't know" or to the question copied back rewards the wrong thing.
  :func:`metric_sanity_check` scores such degenerate answers and compares
  them with the score of the reference answer.

All checks are read-only, never raise on odd data shapes, and return plain
dicts (JSON-serialisable) so they can be stored next to run artifacts.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "fingerprint",
    "example_ids",
    "check_split_overlap",
    "reference_texts",
    "detect_parse_residue",
    "detect_answer_leakage",
    "validate_candidate",
    "metric_sanity_check",
    "DEFAULT_PROBES",
]

_SPLITS = (("train", "train_dataset"), ("validate", "validate_dataset"), ("test", "test_dataset"))
_WS = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Fingerprints and split overlap
# ---------------------------------------------------------------------------

def _canonical(x: Any, depth: int = 0) -> Any:
    if depth > 20:
        return repr(x)
    if x is None or isinstance(x, (bool, int)):
        return x
    if isinstance(x, float):
        return x if math.isfinite(x) else repr(x)
    if isinstance(x, str):
        return _WS.sub(" ", x).strip().casefold()
    if isinstance(x, bytes):
        return hashlib.sha1(x).hexdigest()
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: _canonical(getattr(x, f.name), depth + 1) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {str(k): _canonical(v, depth + 1) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        return [_canonical(v, depth + 1) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted((_canonical(v, depth + 1) for v in x), key=repr)
    tolist = getattr(x, "tolist", None)
    if callable(tolist):
        try:
            return _canonical(tolist(), depth + 1)
        except Exception:
            pass
    return _WS.sub(" ", repr(x)).strip()


def fingerprint(x: Any) -> str:
    """Content hash, insensitive to case, whitespace and dict key order."""
    blob = json.dumps(_canonical(x), sort_keys=True, ensure_ascii=False, default=repr)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def example_ids(inputs: Sequence[Any], infos: Sequence[Any]) -> list[str] | None:
    """Hash exact input/reference pairs, never approximate opaque data with repr."""
    def encode(value: Any) -> Any:
        """Keep types and whitespace significant, unlike the fuzzy overlap check."""
        if value is None or type(value) in (str, bool, int, float):
            return value
        if type(value) in (list, tuple):
            return type(value).__name__, [encode(v) for v in value]
        if type(value) is dict and all(isinstance(k, str) for k in value):
            return {k: encode(v) for k, v in value.items()}
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return (type(value).__module__, type(value).__qualname__,
                    {f.name: encode(getattr(value, f.name)) for f in dataclasses.fields(value)})
        raise TypeError("Example has no stable representation")

    if len(inputs) != len(infos):
        return None
    try:
        return [
            hashlib.sha256(json.dumps(encode(pair), sort_keys=True, allow_nan=False).encode()).hexdigest()
            for pair in zip(inputs, infos)
        ]
    except (TypeError, ValueError, RecursionError, AttributeError):
        return None


def check_split_overlap(
    bundle: Dict[str, Any],
    key: Optional[Callable[[Any], Any]] = None,
    max_examples: int = 20,
) -> Dict[str, Any]:
    """Examples whose input appears in two splits, or twice in one split.

    ``key(input)`` selects what identifies an example (default: the whole
    input). Returns ``{"ok", "sizes", "overlaps": {"train/test": [[i, j]...]},
    "duplicates": {"train": n_dupes}}`` with at most ``max_examples`` index
    pairs per entry.
    """
    key = key or (lambda x: x)
    prints: Dict[str, List[str]] = {}
    for short, name in _SPLITS:
        ds = bundle.get(name)
        if isinstance(ds, dict) and ds.get("inputs"):
            prints[short] = [fingerprint(key(x)) for x in ds["inputs"]]
    out: Dict[str, Any] = {"sizes": {k: len(v) for k, v in prints.items()}, "overlaps": {}, "duplicates": {}}
    for short, fps in prints.items():
        dup = len(fps) - len(set(fps))
        if dup:
            out["duplicates"][short] = dup
    names = list(prints)
    for a_i in range(len(names)):
        for b_i in range(a_i + 1, len(names)):
            a, b = names[a_i], names[b_i]
            index_b: Dict[str, List[int]] = {}
            for j, fp in enumerate(prints[b]):
                index_b.setdefault(fp, []).append(j)
            pairs = [[i, j] for i, fp in enumerate(prints[a]) for j in index_b.get(fp, [])]
            if pairs:
                out["overlaps"][f"{a}/{b}"] = {"count": len(pairs), "pairs": pairs[:max_examples]}
    out["ok"] = not out["overlaps"]
    return out


# ---------------------------------------------------------------------------
# Candidate validators
# ---------------------------------------------------------------------------

_OPTIMIZER_KEYS = ("suggestion", "reasoning", "answer", "variables", "feedback", "instruction")


def _state_values(state: Dict[str, Any]) -> Dict[str, Any]:
    """{param_name: value} from a runner snapshot or a plain mapping."""
    if not isinstance(state, dict):
        return {}
    if "parameter" in state:
        p = state.get("parameter") or {}
        return {str(p.get("name") or "param"): p.get("value")}
    if "parameters" in state:
        out = {}
        for i, p in enumerate(state.get("parameters") or []):
            out[str(p.get("name") or f"param{i}")] = p.get("value")
        return out
    return {str(k): v for k, v in state.items()}


def _name_variants(name: str) -> List[str]:
    base = name.split(":", 1)[0]
    out = {name, base}
    stripped = re.sub(r"\d+$", "", base)
    if len(stripped) >= 3:
        out.add(stripped)
    return sorted((n for n in out if len(n) >= 3), key=len, reverse=True)


def detect_parse_residue(initial: Dict[str, Any], candidate: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Fragments of optimiser output that ended up inside a parameter value.

    Flags, per string parameter, JSON-key patterns that are *new* compared
    with the initial value: another parameter's name used as a key
    (``"WRITER_PROMPT0":``) or an optimiser response key (``"suggestion":``).
    """
    init_vals, cand_vals = _state_values(initial), _state_values(candidate)
    names = list(cand_vals)
    issues: List[Dict[str, Any]] = []
    for name, value in cand_vals.items():
        if not isinstance(value, str):
            continue
        before = init_vals.get(name)
        before = before if isinstance(before, str) else ""
        found = []
        others = [v for n in names if n != name for v in _name_variants(n)]
        for token in others + list(_OPTIMIZER_KEYS):
            pat = re.compile(r"[\"']" + re.escape(token) + r"[\"']\s*:")
            if pat.search(value) and not pat.search(before):
                found.append(token)
        if found:
            issues.append({"check": "parse_residue", "param": name, "tokens": sorted(set(found))})
    return issues


def reference_texts(info: Any) -> List[str]:
    """Reference answers carried by an ``info`` object (str, dict, task object)."""
    out: List[Any] = []
    if info is None:
        return []
    if isinstance(info, (str, int, float)) and not isinstance(info, bool):
        out.append(info)
    elif isinstance(info, dict):
        for k in ("answer", "reference", "target", "label", "gold", "expected"):
            if k in info:
                out.append(info[k])
        for k in ("aliases", "answers"):
            v = info.get(k)
            if isinstance(v, (list, tuple)):
                out.extend(v)
    else:
        for k in ("answer", "reference", "target"):
            v = getattr(info, k, None)
            if v is not None:
                out.append(v)
        meta = getattr(info, "meta", None)
        if isinstance(meta, dict) and isinstance(meta.get("aliases"), (list, tuple)):
            out.extend(meta["aliases"])
    texts = []
    for v in out:
        if isinstance(v, (list, tuple)):
            texts.extend(str(x) for x in v)
        elif v is not None:
            texts.append(str(v))
    seen, uniq = set(), []
    for t in texts:
        t = t.strip()
        if t and t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


def _norm_text(s: str) -> str:
    return " " + _WS.sub(" ", re.sub(r"[^\w\s]", " ", s.casefold())).strip() + " "


def detect_answer_leakage(
    initial: Dict[str, Any],
    candidate: Dict[str, Any],
    references: Iterable[str],
    *,
    min_chars: int = 12,
    min_short_hits: int = 3,
) -> List[Dict[str, Any]]:
    """Training answers copied into parameters (new compared with the initial state).

    Long answers (``>= min_chars`` normalised characters) are flagged as soon
    as one appears as a whole-word substring. Short answers ("1900", "yes")
    occur by chance, so they are flagged only when at least
    ``min_short_hits`` distinct ones appear in the same parameter.
    """
    init_vals, cand_vals = _state_values(initial), _state_values(candidate)
    refs = sorted({_norm_text(r) for r in references if isinstance(r, str) and _norm_text(r).strip()})
    issues: List[Dict[str, Any]] = []
    for name, value in cand_vals.items():
        if not isinstance(value, str):
            continue
        cand = _norm_text(value)
        before = _norm_text(init_vals.get(name) if isinstance(init_vals.get(name), str) else "")
        long_hits = [r.strip() for r in refs if len(r.strip()) >= min_chars and r in cand and r not in before]
        short_hits = [r.strip() for r in refs if len(r.strip()) < min_chars and r in cand and r not in before]
        if long_hits or len(short_hits) >= min_short_hits:
            issues.append({"check": "answer_leakage", "param": name, "long_answers": long_hits[:10],
                           "short_answers": short_hits[:10] if len(short_hits) >= min_short_hits else []})
    return issues


def validate_candidate(
    bundle: Dict[str, Any], initial_state: Dict[str, Any], candidate_state: Dict[str, Any], **kwargs: Any,
) -> List[Dict[str, Any]]:
    """Parse residue + answer leakage (against training references)."""
    refs: List[str] = []
    ds = bundle.get("train_dataset") or {}
    for info in ds.get("infos") or ds.get("info") or []:
        refs.extend(reference_texts(info))
    issues = detect_parse_residue(initial_state, candidate_state)
    issues += detect_answer_leakage(initial_state, candidate_state, refs, **kwargs)
    return issues


# ---------------------------------------------------------------------------
# Metric sanity
# ---------------------------------------------------------------------------

DEFAULT_PROBES: Tuple[str, ...] = ("empty", "dont_know", "echo_input")


def _probe_response(kind: str, task: Any) -> str:
    if kind == "empty":
        return ""
    if kind == "dont_know":
        return "I don't know."
    if kind == "echo_input":
        q = getattr(task, "question", None)
        if q is None and isinstance(task, dict):
            q = task.get("question") or task.get("input")
        return str(q if q is not None else task)[:4000]
    raise ValueError(f"unknown probe {kind!r}")


def _score(guide: Any, task: Any, response: Any, info: Any) -> Tuple[Optional[float], Optional[str]]:
    try:
        s = guide(task, response, info)[0]
        v = float(s)
        return (v if math.isfinite(v) else None), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:120]}"


def metric_sanity_check(
    bundle: Dict[str, Any],
    *,
    n: int = 5,
    probes: Sequence[str] = DEFAULT_PROBES,
    flag_ratio: float = 0.5,
    split: Optional[str] = None,
) -> Dict[str, Any]:
    """Score degenerate answers and compare them with the reference answer.

    For up to ``n`` examples (validation split, else train) the guide scores
    the reference answer (when ``info`` carries one) and each probe. A probe
    is flagged when its mean score reaches ``flag_ratio`` of the way from the
    worst observed score to the reference score: a metric that pays half the
    maximum for an empty answer is suspicious on any dataset. Without
    references, raw probe scores are reported and nothing is flagged.
    """
    guide = bundle["guide"]
    ds_name = split or next((nm for nm in ("validate_dataset", "train_dataset")
                             if isinstance(bundle.get(nm), dict) and bundle[nm].get("inputs")), "train_dataset")
    ds = bundle.get(ds_name) or {}
    inputs = list(ds.get("inputs") or [])
    infos = list(ds.get("infos") or ds.get("info") or [None] * len(inputs))
    k = min(n, len(inputs), len(infos))
    ref_scores: List[float] = []
    probe_scores: Dict[str, List[float]] = {p: [] for p in probes}
    errors: Dict[str, List[str]] = {}
    ctx = getattr(guide, "evaluation_context", None)
    import contextlib

    with (ctx() if callable(ctx) else contextlib.nullcontext()):
        for i in range(k):
            task, info = inputs[i], infos[i]
            refs = reference_texts(info)
            if refs:
                v, err = _score(guide, task, refs[0], info)
                if v is not None:
                    ref_scores.append(v)
                elif err:
                    errors.setdefault("reference", []).append(err)
            for p in probes:
                v, err = _score(guide, task, _probe_response(p, task), info)
                if v is not None:
                    probe_scores[p].append(v)
                elif err:
                    errors.setdefault(p, []).append(err)
    mean = lambda xs: (sum(xs) / len(xs)) if xs else None  # noqa: E731
    ref_mean = mean(ref_scores)
    all_probe = [v for vs in probe_scores.values() for v in vs]
    floor = min(all_probe + ref_scores) if (all_probe or ref_scores) else None
    probes_out: Dict[str, Any] = {}
    flagged: List[str] = []
    # The reference must score above the degenerate answers for the check to
    # mean anything. If it does not, either the metric cannot separate a
    # correct answer from nothing, or ``info`` does not hold a usable answer
    # (e.g. a code task whose info is a function name): report it as
    # inconclusive instead of guessing which.
    separable = ref_mean is not None and floor is not None and ref_mean > floor
    for p, vs in probe_scores.items():
        m = mean(vs)
        rel = None
        if m is not None and separable:
            rel = (m - floor) / (ref_mean - floor)
            if rel >= flag_ratio:
                flagged.append(p)
        probes_out[p] = {"mean": m, "n": len(vs), "relative_to_reference": rel}
    return {
        "dataset": ds_name,
        "n_examples": k,
        "reference_mean": ref_mean,
        "n_reference": len(ref_scores),
        "probes": probes_out,
        "flagged": flagged,
        "inconclusive": not separable,
        "errors": {kk: vv[:3] for kk, vv in errors.items()},
        "ok": not flagged,
    }
