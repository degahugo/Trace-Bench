"""Exercise comparisons with shuffled examples, stale files, and mixed objectives."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trace_bench import runner
from trace_bench.external_run import ExternalRunWriter
from trace_bench.stats import paired_evaluations
from trace_bench.ui.compare import paired_jobs, pareto_rows


def score(xs: list[Any], refs: list[Any]) -> dict[str, Any]:
    """Score examples without echoing their contents to feedback."""
    bundle = {"param": lambda x: x, "guide": lambda x, y, z: (float(x == "Alpha"), "ok")}
    return runner._score_dataset(bundle, {"inputs": xs, "infos": refs}, "validate_dataset")


def write_job(root: Path, job: str, part: dict[str, Any]) -> None:
    """Write only the fields read by the comparison tab."""
    folder = root / "jobs" / job
    (folder / "artifacts").mkdir(parents=True)
    (folder / "job_meta.json").write_text(json.dumps({"task_id": "task"}))
    (folder / "artifacts" / "evaluation.json").write_text(json.dumps({"val_final": part}))


def test_35_digest_tracks_exact_input_and_reference(tmp_path: Path) -> None:
    """Dictionary order is irrelevant, but reference, casing and whitespace count."""
    initial = score(["Alpha", "Beta"], [{"ref": "private text", "z": 1}, 2])
    final = score(["Beta", "Alpha"], [2, {"z": 1, "ref": "private text"}])
    rec = runner._evaluation_record(initial, final, final, {})
    assert "private text" not in json.dumps(rec) and "Alpha" not in json.dumps(rec)
    assert rec["val_initial"]["example_ids"] == rec["test"]["example_ids"][::-1]
    assert rec["val_final_vs_initial"]["ties"] == 2
    for name, val in (("a", initial), ("b", final)):
        write_job(tmp_path, name, val)
    res = paired_jobs(tmp_path, "a", "b")
    assert res["ties"] == 2 and res["identity_verified"]
    ids = score(["A", "a", "A ", "A"], [1, 1, 1, 2])["example_ids"]
    assert len(set(ids)) == 4


def test_case_rows_share_the_statistical_sample() -> None:
    """Keep row identities through reordering, missing scores, ties and a hidden regression."""
    a = {"dataset": "val", "example_ids": list("abcde"), "per_example": [0, None, 1, 0.5, 0]}
    b = {"dataset": "val", "example_ids": list("edcba"), "per_example": [float("inf"), 0.5, 0.75, 1, 1]}
    original = paired_evaluations(a, b)
    assert "cases" not in original
    result = paired_evaluations(a, b, include_cases=True)
    rows = result.pop("cases")
    assert result == original and result["n_dropped"] == 2
    assert {r["case"]: r["gain"] for r in rows} == {"a": 1, "c": -0.25, "d": 0}
    assert (result["wins"], result["losses"], result["ties"]) == (1, 1, 1)
    assert result["mean_diff"] == sum(r["gain"] for r in rows) / len(rows) == 0.25
    quick = paired_evaluations(a, b, include_cases=True, descriptive_only=True)
    assert quick["cases"] == rows and quick["mean_diff"] == result["mean_diff"]
    assert quick.get("p_sign") is None and quick.get("ci_low") is None


def test_finite_score_pairs_require_a_finite_gain() -> None:
    """Unrepresentable changes must not turn a bar width or a summary into NaN."""
    from trace_bench.stats import paired_comparison

    scores = paired_comparison([0, -1e308, 0], [1, 1e308, 10**400], case_ids=["a", "b", "c"])
    assert scores["n_dropped"] == 2 and scores["mean_diff"] == 1
    assert [row["case"] for row in scores["cases"]] == ["a"]
    with pytest.raises(ValueError, match="case ID"):
        paired_comparison([0], [1], case_ids=[])


@pytest.mark.parametrize(
    "change",
    [
        {"dataset": "train_dataset"},
        {"dataset": None},
        {"example_ids": None},
        {"example_ids": ["x"]},
        {"example_ids": ["x", "x"]},
        {"example_ids": ["x", "z"]},
        {"example_ids": [{}, None]},
        {"example_ids": ["", "y"]},
        {"n": 3},
    ],
)
def test_35_equal_lengths_are_insufficient(tmp_path: Path, change: dict[str, Any]) -> None:
    """Missing, duplicate, malformed and disjoint identities must not yield statistics."""
    a = {"dataset": "validate_dataset", "per_example": [1, 0], "example_ids": ["x", "y"], "n": 2}
    b = a | change
    write_job(tmp_path, "a", a)
    write_job(tmp_path, "b", b)
    result = paired_jobs(tmp_path, "a", "b")
    assert "error" in result and "p_sign" not in result
    from trace_bench.ui.compare import initial_vs_final

    chart = initial_vs_final({"task_id": "hf:bbeh"}, {"val_initial": a, "val_final": b, "test": a})
    assert "unavailable" in chart and "<table" not in chart
    assert "val_final_vs_initial" not in runner._evaluation_record(a, b, None, {})


@pytest.mark.parametrize("x", [object(), float("nan"), {1: "x"}])
def test_35_opaque_inputs_still_score_without_claiming_identity(tmp_path: Path, x: Any) -> None:
    """Inputs without a stable encoding may be scored but cannot establish a pairing."""
    rec = score([x], [0])
    assert rec["score"] == 0
    write_job(tmp_path, "a", rec)
    write_job(tmp_path, "b", rec)
    assert "error" in paired_jobs(tmp_path, "a", "b")


def test_35_legacy_native_data_has_no_verified_pairs(tmp_path: Path) -> None:
    """Older native artifacts have no verifiable correspondence."""
    for name in ("a", "b"):
        write_job(tmp_path, name, {"per_example": [0, 1]})
    assert "error" in paired_jobs(tmp_path, "a", "b")


def test_35_external_legacy_and_explicit_ids(tmp_path: Path) -> None:
    """Preserve positional external comparisons with a visible qualification."""
    writer = ExternalRunWriter(tmp_path, run_id="external")
    ids = []
    for i, labels in enumerate(({}, {}, {"example_ids": ["a", "b"]}, {"example_ids": ["b", "a"]})):
        part = dict(dataset="validation", per_example=([1, 0] if i != 3 else [0, 1]), **labels)
        ids.append(
            writer.add_job(
                task_id="task",
                trainer_id=str(i),
                score_val_initial=0.5,
                score_val_final=0.5,
                evaluation={"val_final": part},
            )
        )
    writer.finalize()
    root = tmp_path / "external"
    legacy = paired_jobs(root, *ids[:2])
    assert legacy["ties"] == 2 and legacy["warning"] and not legacy["identity_verified"]
    from trace_bench.ui.compare import case_table

    details = paired_jobs(root, *ids[:2], include_cases=True)
    html = case_table("task", details, "B − A")
    assert "position only" in html and "Position" in html and "Example ID" not in html
    assert paired_jobs(root, *ids[2:])["ties"] == 2
    assert "error" in paired_jobs(root, ids[0], ids[2])


def test_35_pareto_compares_only_like_jobs() -> None:
    """An unrelated high score cannot dominate another task or split."""
    base = {
        "task_id": "task",
        "status": "ok",
        "evaluation_split": "val",
        "selection": "scalar",
        "score_val": 2,
    }
    rows = [
        base,
        base | {"score_val": 1},
        base | {"task_id": "other", "score_val": 5},
        base | {"evaluation_split": "train", "score_val": 10},
        base | {"selection": "weighted", "score_val": 20},
        base | {"status": "failed", "score_val": 99},
    ]
    result = pareto_rows([r | {"job_id": str(i)} for i, r in enumerate(rows)], ["score_val"])
    assert {r["job_id"] for r in result if r["on_front"]} == {"0", "2", "3", "4"}
    assert len(result) == 5


@pytest.mark.parametrize("filename", ["job_meta.json", "artifacts/evaluation.json"])
def test_35_unexpected_record_shape(tmp_path: Path, filename: str) -> None:
    """A malformed array in place of a record should produce a comparison error."""
    for name in ("a", "b"):
        write_job(tmp_path, name, score(["alpha"], [0]))
    (tmp_path / "jobs" / "b" / filename).write_text("[]")
    assert "error" in paired_jobs(tmp_path, "a", "b")
