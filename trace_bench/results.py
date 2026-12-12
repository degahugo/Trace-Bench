from __future__ import annotations

from typing import Any, Dict, List, Optional
import json

from trace_bench.artifacts import sanitize_for_json


LEADERBOARD_COLUMNS = [
    "rank", "task_id", "suite", "job_id", "trainer_id", "resolved_trainer",
    "resolved_optimizer", "variant", "evaluation_split", "score_val", "score_test", "time_seconds",
]

RESULT_COLUMNS = [
    "variant",
    "evaluation_split",
    "resolved_trainer",
    "run_id",
    "job_id",
    "task_id",
    "suite",
    "trainer_id",
    "seed",
    "status",
    "score_val_initial",
    "score_val_final",
    "score_val",
    "score_test",
    "time_seconds",
    "resolved_optimizer",
    "resolved_guide",
    "resolved_logger",
    "resolved_trainer_kwargs",
    "resolved_optimizer_kwargs",
    "resolved_guide_kwargs",
    "resolved_logger_kwargs",
    "eval_kwargs",
    "feedback",
    "llm_provider",
    "llm_model",
    "llm_base_url",
    "token_scope",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "initial_state_path",
    "best_state_path",
    "final_state_path",
    "state_history_path",
    "tb_logdir",
]


def _json_cell(value: Any) -> str:
    return json.dumps(sanitize_for_json(value), sort_keys=True, ensure_ascii=False)


def build_results_row(
    run_id: str,
    job_id: str,
    task_id: str,
    suite: str,
    trainer_id: str,
    seed: int,
    status: str,
    score_val_initial: Any,
    score_val_final: Any,
    score_val: Any,
    score_test: Any,
    time_seconds: float,
    resolved_optimizer: Any,
    resolved_guide: Any,
    resolved_logger: Any,
    resolved_trainer_kwargs: Dict[str, Any],
    resolved_optimizer_kwargs: Dict[str, Any],
    resolved_guide_kwargs: Dict[str, Any],
    resolved_logger_kwargs: Dict[str, Any],
    eval_kwargs: Dict[str, Any],
    feedback: str | None,
    llm_provider: str,
    llm_model: str,
    llm_base_url: str,
    token_scope: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    total_tokens: int | None,
    initial_state_path: str,
    best_state_path: str,
    final_state_path: str,
    state_history_path: str,
    tb_logdir: str,
) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "job_id": job_id,
        "task_id": task_id,
        "suite": suite,
        "trainer_id": trainer_id,
        "seed": seed,
        "status": status,
        "score_val_initial": score_val_initial,
        "score_val_final": score_val_final,
        "score_val": score_val,
        "score_test": score_test,
        "time_seconds": round(time_seconds, 6),
        "resolved_optimizer": resolved_optimizer,
        "resolved_guide": resolved_guide,
        "resolved_logger": resolved_logger,
        "resolved_trainer_kwargs": resolved_trainer_kwargs,
        "resolved_optimizer_kwargs": resolved_optimizer_kwargs,
        "resolved_guide_kwargs": resolved_guide_kwargs,
        "resolved_logger_kwargs": resolved_logger_kwargs,
        "eval_kwargs": eval_kwargs,
        "feedback": feedback or "",
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "llm_base_url": llm_base_url,
        "token_scope": token_scope,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "initial_state_path": initial_state_path,
        "best_state_path": best_state_path,
        "final_state_path": final_state_path,
        "state_history_path": state_history_path,
        "tb_logdir": tb_logdir,
    }


def build_results_csv_row(row: Dict[str, Any]) -> Dict[str, Any]:
    csv_row = dict(row)
    csv_row["resolved_optimizer"] = str(row.get("resolved_optimizer"))
    csv_row["resolved_guide"] = str(row.get("resolved_guide"))
    csv_row["resolved_logger"] = str(row.get("resolved_logger"))
    csv_row["resolved_trainer_kwargs"] = _json_cell(row.get("resolved_trainer_kwargs"))
    csv_row["resolved_optimizer_kwargs"] = _json_cell(row.get("resolved_optimizer_kwargs"))
    csv_row["resolved_guide_kwargs"] = _json_cell(row.get("resolved_guide_kwargs"))
    csv_row["resolved_logger_kwargs"] = _json_cell(row.get("resolved_logger_kwargs"))
    csv_row["eval_kwargs"] = _json_cell(row.get("eval_kwargs"))
    csv_row["llm_provider"] = str(row.get("llm_provider") or "")
    csv_row["llm_model"] = str(row.get("llm_model") or "")
    csv_row["llm_base_url"] = str(row.get("llm_base_url") or "")
    csv_row["token_scope"] = str(row.get("token_scope") or "")
    csv_row["initial_state_path"] = str(row.get("initial_state_path") or "")
    csv_row["best_state_path"] = str(row.get("best_state_path") or "")
    csv_row["final_state_path"] = str(row.get("final_state_path") or "")
    csv_row["state_history_path"] = str(row.get("state_history_path") or "")
    return csv_row


def build_leaderboard_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep the best seed of each identified variant, breaking ties by job ID."""
    best_by_key: Dict[tuple, Dict[str, Any]] = {}
    for row in rows:
        score = _num(row.get("score_val", row.get("score_best")))
        if row.get("status") != "ok" or not row.get("task_id") or score is None:
            continue
        key = tuple(str(row.get(k) or "") for k in _GROUP_FIELDS)
        current = best_by_key.get(key)
        if current is None or (-score, str(row.get("job_id"))) < (
            -float(current["score_val"]), str(current.get("job_id"))
        ):
            best_by_key[key] = {**row, "score_val": score}
    sorted_rows = sorted(best_by_key.values(), key=lambda row: (
        str(row["task_id"]), str(row.get("evaluation_split")), -float(row["score_val"]), str(row.get("job_id"))
    ))
    out: List[Dict[str, Any]] = []
    for rank, row in enumerate(sorted_rows, start=1):
        out.append({**{k: row.get(k) for k in LEADERBOARD_COLUMNS}, "rank": rank})
    return out


def summarize_results(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    counts: Dict[str, int] = {"ok": 0, "failed": 0, "skipped": 0}
    token_totals: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for row in rows:
        status = row.get("status") or "ok"
        if status not in counts:
            counts[status] = 0
        counts[status] += 1
        for k in token_totals.keys():
            try:
                token_totals[k] += int(row.get(k) or 0)
            except Exception:
                pass
    ok_vals = [_num(r.get("score_val")) for r in rows if (r.get("status") or "ok") == "ok"]
    ok_vals = [v for v in ok_vals if v is not None]
    quality = {
        "scope": "status == ok only; other statuses are counted in 'counts' and excluded here",
        "n": len(ok_vals),
        "score_val_mean": (sum(ok_vals) / len(ok_vals)) if ok_vals else None,
    }
    return {"counts": counts, "total_jobs": len(rows), "token_totals": token_totals, "quality": quality}


def _num(v: Any) -> Any:
    """Finite float from a number or a CSV string, else None."""
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


_GROUP_FIELDS = ("task_id", "trainer_id", "resolved_trainer", "resolved_optimizer", "variant", "evaluation_split")

AGGREGATE_COLUMNS = [
    *_GROUP_FIELDS, "n_jobs", "n_ok", "n_not_ok", "statuses",
    "score_val_mean", "score_val_sd", "score_val_ci_low", "score_val_ci_high", "score_val_min", "score_val_max",
    "score_test_mean", "score_test_sd", "score_test_ci_low", "score_test_ci_high", "n_test",
    "gain_mean", "gain_sd", "time_seconds_mean", "total_tokens_sum",
]


def variant_label(params: Optional[Dict[str, Any]], eval_kwargs: Optional[Dict[str, Any]] = None) -> str:
    """Short, stable label of what tells two jobs of one task id and trainer apart.

    ``{"ps_steps": 2, "human_feedback": {...}}`` -> ``"human_feedback=1f3a9c2e;ps_steps=2"``
    (long values are replaced by a short hash). The task's ``eval_kwargs`` (e.g.
    ``architecture``, ``objective_mode``) are included as ``task.<key>``, except
    ``framework``, which the runner derives from the trainer.
    """
    import hashlib

    merged = dict(params or {})
    merged.update({f"task.{k}": v for k, v in (eval_kwargs or {}).items() if k != "framework"})
    parts = []
    for key in sorted(merged):
        value = merged[key]
        text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
        if len(text) > 32:
            text = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
        parts.append(f"{key}={text}")
    return ";".join(parts)


def aggregate_results(
    rows: List[Dict[str, Any]],
    group_by: tuple = _GROUP_FIELDS,
) -> List[Dict[str, Any]]:
    """Mean / SD / 95% CI over seeds, per group, from ``ok`` jobs only.

    The leaderboard keeps the *best* seed of each configuration, which is an
    optimistic summary when seeds differ. This table reports the spread across
    seeds instead. Jobs that did not finish (``failed``, ``skipped``,
    ``budget_exceeded``, ``timeout``, ...) are counted per status but never
    enter the quality means; their tokens still count in ``total_tokens_sum``.
    ``gain`` is ``score_val_final - score_val_initial`` per job. Accepts rows
    read back from ``results.csv`` (numbers as strings). ``variant`` (see
    :func:`variant_label`) keeps params variants of one trainer apart; rows
    without it form one group per trainer, as before.
    """
    from trace_bench.stats import describe

    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for row in rows or []:
        key = tuple(str(row.get(k) or "") for k in group_by)
        groups.setdefault(key, []).append(row)
    out: List[Dict[str, Any]] = []
    for key in sorted(groups):
        rs = groups[key]
        ok = [r for r in rs if str(r.get("status") or "") == "ok"]
        statuses: Dict[str, int] = {}
        for r in rs:
            st = str(r.get("status") or "unknown")
            statuses[st] = statuses.get(st, 0) + 1
        val = describe([_num(r.get("score_val")) for r in ok if _num(r.get("score_val")) is not None])
        test = describe([_num(r.get("score_test")) for r in ok if _num(r.get("score_test")) is not None])
        gains = []
        for r in ok:
            a, b = _num(r.get("score_val_initial")), _num(r.get("score_val_final"))
            if a is not None and b is not None:
                gains.append(b - a)
        gain = describe(gains)
        times = [_num(r.get("time_seconds")) for r in ok if _num(r.get("time_seconds")) is not None]
        tokens = sum(int(_num(r.get("total_tokens")) or 0) for r in rs)
        rec: Dict[str, Any] = dict(zip(group_by, key))
        rec.update({
            "n_jobs": len(rs), "n_ok": len(ok), "n_not_ok": len(rs) - len(ok),
            "statuses": json.dumps(statuses, sort_keys=True),
            "score_val_mean": val["mean"], "score_val_sd": val["sd"], "score_val_ci_low": val["ci_low"],
            "score_val_ci_high": val["ci_high"], "score_val_min": val["min"], "score_val_max": val["max"],
            "score_test_mean": test["mean"], "score_test_sd": test["sd"], "score_test_ci_low": test["ci_low"],
            "score_test_ci_high": test["ci_high"], "n_test": test["n"],
            "gain_mean": gain["mean"], "gain_sd": gain["sd"],
            "time_seconds_mean": (sum(times) / len(times)) if times else None,
            "total_tokens_sum": tokens,
        })
        out.append(rec)
    return out


def pareto_front(
    points: List[Dict[str, Any]],
    metrics: List[str],
    minimize: Any = (),
) -> List[int]:
    """Indices of the non-dominated points over ``metrics``.

    A point dominates another if it is at least as good on every metric and
    strictly better on one (``minimize`` lists lower-is-better metrics).
    Points missing a metric (or with a non-finite value) are excluded.
    Duplicates are all kept. Order of the input is preserved.
    """
    if not metrics:
        raise ValueError("pareto_front needs at least one metric")
    minimize = set(minimize or ())
    vecs: List[tuple] = []
    idx: List[int] = []
    for i, p in enumerate(points or []):
        vals = [_num((p or {}).get(m)) for m in metrics]
        if any(v is None for v in vals):
            continue
        vecs.append(tuple(-v if m in minimize else v for v, m in zip(vals, metrics)))
        idx.append(i)
    front: List[int] = []
    for a, va in zip(idx, vecs):
        dominated = False
        for vb in vecs:
            if all(x >= y for x, y in zip(vb, va)) and any(x > y for x, y in zip(vb, va)):
                dominated = True
                break
        if not dominated:
            front.append(a)
    return front


__all__ = [
    "AGGREGATE_COLUMNS",
    "variant_label",
    "RESULT_COLUMNS",
    "aggregate_results",
    "build_results_row",
    "build_results_csv_row",
    "build_leaderboard_rows",
    "pareto_front",
    "summarize_results",
]
