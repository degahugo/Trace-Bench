"""Assignment workflow invariants at the provider boundary and the saved pair state."""

from __future__ import annotations

import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from opto.trace.errors import ExecutionError

from trace_bench.hitl import HumanGate
from trace_bench.student_lab import TRACES, StudentLab
from trace_bench.usage import BudgetExceeded

TASK = "dea:demo"


def test_reconnect_branch_review_and_freeze(tmp_path: Path) -> None:
    lab = StudentLab(tmp_path)
    base = lab.run(TASK, "single_llm")
    gate = HumanGate(responder=lambda request: "Cite the source." if request.kind == "feedback" else 1)
    first = lab.run(
        TASK,
        "harness",
        parent=base["id"],
        method="feedback search",
        targets=["memory"],
        hypothesis="Citations help.",
        trace="native",
        feedback="every_step",
        selection="each_step",
        gate=gate,
    )
    assert first["maximum"] == first["actual"] == {"optimizer": 1, "rag": 9}
    assert first["human_feedback"]["source"] == first["chosen_by"] == "human"
    assert first["state"]["memory"]
    again = StudentLab(tmp_path)
    for p in (first, base):
        child = again.run(TASK, p["architecture"], parent=p["id"], hypothesis="Measure the restored state")
        assert child["state"] == p["state"] and child["parent"] == p["id"]
    result = again.run(TASK, "harness", parent=first["id"], freeze=True)
    assert result["maximum"] == result["actual"] == {"test": 4}
    assert [v["case"] for v in result["baseline"]] == [v["case"] for v in result["scores"]] == ["demo-2"]
    assert result["scores"][0]["calls"] == 3
    with pytest.raises(ValueError, match="already frozen"):
        lab.run(TASK, "single_llm", parent=base["id"], freeze=True)
    report = json.loads(lab.export().read_text())
    assert len(report["trials"]) == 5 and report["budget"]["test"]["remaining"] == 20
    assert report["trials"][1]["optimizer_requests"] == lab.requests(first["id"])


@pytest.mark.parametrize("trace", TRACES)
def test_graph_reaches_optimizer_verbatim(tmp_path: Path, trace: str) -> None:
    lab = StudentLab(tmp_path)
    base = lab.run(TASK, "single_llm")
    step = lab.run(
        TASK,
        "single_llm",
        parent=base["id"],
        hypothesis="Compare representations",
        trace=trace,
        method="score search",
    )
    request = json.loads(lab.requests(step["id"])[0][-1]["content"])
    sample = request["observations"][0]
    assert "feedback" not in sample and sample["graph"] == step["training"][0][0]["graph"]
    assert set(sample["graph"]) == (set() if trace == "off" else set(trace.split("+")))
    assert all(sample["graph"].values())
    from trace_bench.ui.student_tab import _diagram

    rendered = _diagram(json.dumps(sample["graph"]))
    assert any(label in rendered for label in ("Trace off", "<svg", "<pre"))


def test_native_optimizer_and_modes(tmp_path: Path) -> None:
    lab = StudentLab(tmp_path)
    lab.run(TASK, "single_llm")
    kwargs = {
        "parent": 1,
        "hypothesis": "Improve the system prompt",
        "method": "OptoPrimeV2",
        "targets": ["system_prompt"],
    }
    with pytest.raises(ValueError, match="requires the native"):
        lab.run(TASK, "single_llm", **kwargs)
    result = lab.run(TASK, "single_llm", trace="native", **kwargs)
    assert len(lab.requests(result["id"])[0]) == 3
    assert result["actual"] == {"rag": 1, "optimizer": 1}
    assert result["validation_from"] == 1


def test_failed_dispatch_debited_and_limits_checked_before_sending(tmp_path: Path) -> None:
    received = []

    def fail(**kwargs: Any) -> None:
        """Simulate a transport timeout after the quota has been reserved."""
        received.append(kwargs)
        raise TimeoutError("test")

    lab = StudentLab(tmp_path, rag=5, reserve=4, rag_output=99, transport=fail)
    with pytest.raises(ExecutionError):
        lab.run(TASK, "single_llm")
    assert len(received) == 1 and received[0]["extra_body"]["reasoning"]["effort"] == "none"
    assert received[0]["max_tokens"] == 99 and lab.trials()[0]["actual"] == {"rag": 1}
    with pytest.raises(BudgetExceeded):
        lab.run(TASK, "single_llm")
    assert lab.balance()["test"]["remaining"] == 4 and len(received) == 1
    with pytest.raises(ValueError, match="different"):
        StudentLab(tmp_path)
    short = StudentLab(tmp_path / "short", rag_input=1, transport=fail)
    with pytest.raises(ExecutionError):
        short.run(TASK, "single_llm")
    assert short.trials()[0]["actual"] == {} and len(received) == 1


def test_atomic_reservations(tmp_path: Path) -> None:
    lab = StudentLab(tmp_path, optimizer=1)
    with lab.db() as db:
        db.execute("insert into trials values (1,?)", (json.dumps({"maximum": {"optimizer": 1}}),))

    def attempt(_: int) -> bool:
        """Try to reserve the only optimizer attempt from independent connections."""
        try:
            lab._call(
                1,
                "optimizer",
                [{"role": "system", "content": "Test"}, {"role": "user", "content": '{"targets":{}}'}],
            )
        except BudgetExceeded:
            return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(attempt, range(16))) == 1


def test_private_holdout_and_ui(tmp_path: Path) -> None:
    pytest.importorskip("gradio")
    from trace_bench.ui.student_tab import student_ui

    source = tmp_path / "private.csv"
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["task_id", "request_prompt", "gold_summary"])
        writer.writeheader()
        for i in range(9):
            writer.writerow(
                {"task_id": str(i), "request_prompt": f"Write note {i}", "gold_summary": f"private {i}"}
            )
    lab = StudentLab(tmp_path / "pair", dea_csv=source)
    base = lab.run("dea:custom", "single_llm")
    assert [r["case"] for r in base["scores"]] == ["3", "4", "5"]
    assert "test_dataset" not in lab.bundle("dea:custom")
    cfg = student_ui(lab).config
    labels = [c["props"].get("label") for c in cfg["components"]]
    assert {
        "Graph sent to optimizer",
        "Parent · best validation trial selected on load",
        "Batch length",
        "Trainable state",
        "Request human feedback",
        "Graphs transmitted to the optimizer",
    } <= set(labels)
    with source.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="dataset changed"):
        lab.run("dea:custom", "single_llm", parent=base["id"], freeze=True)


def test_common_baseline_is_measured_once_across_pairs(tmp_path: Path) -> None:
    instructor = StudentLab(tmp_path / "instructor")
    with pytest.raises(ValueError, match="Prepare only"):
        instructor.seed_pair(tmp_path / "pair")
    instructor.run(TASK, "single_llm")
    frozen = instructor.run(TASK, "single_llm", parent=1, freeze=True)
    assert frozen["scores"] == frozen["baseline"] and frozen["actual"] == {"test": 1}
    instructor.seed_pair(tmp_path / "pair")
    with pytest.raises(FileExistsError):
        instructor.seed_pair(tmp_path / "pair")
    pair = StudentLab(tmp_path / "pair")
    assert len(pair.trials()) == 1 and pair.balance() == instructor.balance()
    child = pair.run(TASK, "harness", parent=1, hypothesis="Try three roles")
    result = pair.run(TASK, "harness", parent=child["id"], freeze=True)
    assert result["baseline"] == frozen["baseline"] and result["actual"] == {"test": 3}


def test_memory_and_solver_transfer_to_harness(tmp_path: Path) -> None:
    lab = StudentLab(tmp_path)
    lab.run(TASK, "single_llm")
    learned = lab.run(
        TASK,
        "single_llm",
        parent=1,
        hypothesis="Remember the citations",
        method="feedback search",
        selection="each_step",
        gate=HumanGate(responder=lambda request: 1),
    )
    fork = lab.run(TASK, "harness", parent=learned["id"], hypothesis="Add planning and review to memory.")
    assert fork["state"]["memory"] == learned["state"]["memory"] != ""
    assert fork["state"]["solver_prompt"] == learned["state"]["system_prompt"]
    assert fork["restored_from_parent"] == {"memory": "memory", "solver_prompt": "system_prompt"}


def test_interrupted_worker_and_provider_receipt(tmp_path: Path) -> None:
    from types import SimpleNamespace

    sent = []

    def reply(**kwargs: Any) -> Any:
        """Return provider-reported token usage without making a network request."""
        sent.append(kwargs)
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=21, completion_tokens=8, cost=0.001))

    lab = StudentLab(tmp_path, transport=reply)
    with lab.db() as db:
        db.execute(
            "insert into trials values (1,?)",
            (json.dumps({"id": 1, "status": "started", "maximum": {"optimizer": 1}}),),
        )
    lab._call(1, "optimizer", [{"role": "user", "content": "Propose a change."}])
    assert sent[0]["extra_body"]["reasoning"] == {"effort": "high"}
    recovered = StudentLab(tmp_path)
    row = json.loads(recovered.export().read_text())["trials"][0]
    assert row["status"] == "interrupted" and row["actual"] == {"optimizer": 1}
    assert row["provider_usage"][0]["usage"]["prompt_tokens"] == 21


CUSTOM = "dea:custom"


def _documents(tmp_path: Path, count: int = 9) -> Path:
    """Create distinct numbered documents without private solutions."""
    source = tmp_path / "documents.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task_id", "request_prompt", "gold_summary"])
        for i in range(1, count + 1):
            writer.writerow([f"doc{i}", f"Summarize record {i}.", f"record {i}"])
    return source


def _baselines(lab: StudentLab) -> None:
    """Measure the three unmodified agents in a fresh assignment."""
    lab.run(CUSTOM, "single_llm")
    for arch in ("langgraph3", "harness"):
        lab.run(CUSTOM, arch, parent=1, hypothesis="Compare architectures")


def _change(lab: StudentLab, parent: int, **options: Any) -> dict:
    """Exercise an intervention and explicitly select a distinct candidate."""
    settings = {
        "hypothesis": "private experiment note",
        "method": "feedback search",
        "targets": ["memory"],
        "selection": "each_step",
        "gate": HumanGate(responder=lambda request: "Use citations." if request.kind == "feedback" else 1),
    }
    settings.update(options)
    return lab.run(CUSTOM, lab.trials()[parent - 1]["architecture"], parent=parent, **settings)


def test_j7_transfer_and_final(tmp_path: Path) -> None:
    """Isolate memory from mixed parents and evaluate the frozen harness against H0."""
    lab = StudentLab(tmp_path / "pair", j7=True, dea_csv=_documents(tmp_path))
    assert tuple(lab.tasks) == (CUSTOM,)
    with pytest.raises(ValueError):
        lab.run(TASK, "single_llm")
    _baselines(lab)
    assert lab.balance()["rag"] == {"used": 21, "remaining": 339, "total": 360}
    assert lab.balance()["optimizer"]["total"] == 30
    mixed = _change(lab, 1, targets=["memory", "system_prompt"])
    with pytest.raises(ValueError, match="harness"):
        lab.run(CUSTOM, "single_llm", parent=4, freeze=True)
    with pytest.raises(ValueError, match="transfer"):
        lab.run(CUSTOM, "harness", parent=4, hypothesis="Accidental cross-fork")
    moved = lab.run(CUSTOM, "harness", parent=4, transfer=True, hypothesis="Only memory")
    h0 = lab.trials()[2]
    assert moved["state"] == {**h0["state"], "memory": mixed["state"]["memory"]}
    assert moved["harness_base"] == h0["id"] and moved["state"]["memory"]
    with pytest.raises(ValueError, match="frozen"):
        _change(lab, moved["id"])
    final = _change(lab, moved["id"], targets=["reviewer_prompt"])
    assert final["state"]["memory"] == moved["state"]["memory"]
    assert lab.final_plan(CUSTOM, final["id"])["calls"] == 18
    test = lab.run(CUSTOM, "harness", parent=final["id"], freeze=True)
    assert test["baseline_id"] == 3 and test["actual"] == test["maximum"] == {"test": 18}
    assert [r["calls"] for r in test["baseline"]] == [3, 3, 3]
    assert [r["case"] for r in test["scores"]] == ["doc7", "doc8", "doc9"]
    with pytest.raises(ValueError, match="already frozen"):
        lab.run(CUSTOM, "harness", parent=3, freeze=True)


def test_j7_sealed_harness(tmp_path: Path) -> None:
    """Account for inherited debits while keeping reference scores private until submission."""
    src = _documents(tmp_path)
    teacher = StudentLab(tmp_path / "instructor", dea_csv=src, j7=True)
    _baselines(teacher)
    assert teacher.final_plan(CUSTOM, 3)["calls"] == 9
    ref = teacher.run(CUSTOM, "harness", parent=3, freeze=True)
    assert ref["actual"] == {"test": 9} and ref["scores"] == ref["baseline"]
    teacher.seed_pair(tmp_path / "pair")
    pair = StudentLab(tmp_path / "pair", dea_csv=src, j7=True)
    assert "doc7" not in pair.export().read_text()
    assert pair.final_plan(CUSTOM, 3)["calls"] == 0
    source = _change(pair, 3)
    with pytest.raises(ValueError, match="transfer"):
        pair.run(CUSTOM, "harness", parent=source["id"], freeze=True)
    moved = pair.run(CUSTOM, "harness", parent=source["id"], transfer=True, hypothesis="Measure Hm")
    result = pair.run(CUSTOM, "harness", parent=moved["id"], freeze=True)
    assert result["baseline"] == ref["baseline"] and result["actual"] == {"test": 9}
    report = json.loads(pair.export().read_text())
    for role, budget in report["budget"].items():
        assert budget["used"] == report["inherited_calls"].get(role, 0) + sum(
            row["actual"].get(role, 0) for row in report["trials"]
        )


@pytest.mark.parametrize("damage", ["short", "duplicate", "content", "long", "reference", "reserve"])
def test_j7_preflight(tmp_path: Path, damage: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject setup errors, including errors confined to the last row, before dispatch."""
    src = _documents(tmp_path, 8 if damage == "short" else 9)
    old = src.read_text()
    if damage == "duplicate":
        src.write_text(old.replace("doc9", "doc3"))
    if damage == "content":
        src.write_text(old.replace("record 9.", "record 2."))
    if damage == "long":
        src.write_text(old.replace("record 9.", "é" * 65000))
    monkeypatch.setenv("DEA_EMBEDDING_BACKEND", "hf")
    with pytest.raises(ValueError):
        StudentLab(
            tmp_path / "bad",
            dea_csv=src,
            j7=True,
            reserve=17 if damage == "reserve" else 24,
            mode="real" if damage == "reference" else "stub",
            transport=lambda **kw: pytest.fail("dispatch"),
        )


@pytest.mark.parametrize("method", ["feedback search", "score search", "OptoPrimeV2"])
def test_j7_effective_objective(tmp_path: Path, method: str) -> None:
    """Separate student overrides and notes from the grading function and inherited defaults."""
    lab = StudentLab(tmp_path / "pair", j7=True, dea_csv=_documents(tmp_path))
    base = lab.run(CUSTOM, "single_llm")
    default = lab.bundle(CUSTOM)["optimizer_kwargs"]["objective"]
    assert base["objective"] == default
    for invalid in ("   ", "é" * 5000):
        with pytest.raises(ValueError, match="objective"):
            _change(lab, 1, objective=invalid)
    row = _change(
        lab, 1, objective="Preserve quantities.", targets=["system_prompt"], method=method, trace="native"
    )
    payload = json.dumps(lab.requests(row["id"]))
    assert "Preserve quantities." in payload and "private experiment note" not in payload
    assert row["objective"] == "Preserve quantities."
    assert _change(lab, row["id"])["objective"] == row["objective"]
    assert _change(lab, row["id"], objective=default)["objective"] == default
    assert lab.trials()[0] == base


@pytest.mark.parametrize(
    "reply",
    [
        '{"targets":{"memory":"bad"}}',
        '{"memory":1}',
        '{"other":"wrong"}',
        '{"memory":"a","memory":"b"}',
        "not json",
        json.dumps({"memory": "x" * 9000}),
    ],
    ids=["nested", "type", "unknown", "duplicate", "syntax", "oversize"],
)
def test_j7_invalid_proposals(tmp_path: Path, reply: str) -> None:
    """Malformed proposals cost one attempt, never dispatch a candidate and never escape into state."""
    from types import SimpleNamespace

    def send(**kwargs: Any) -> Any:
        """Return the chosen adversarial response only to the proposer."""
        text = reply if "response_format" in kwargs else "record"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    lab = StudentLab(tmp_path / "pair", j7=True, dea_csv=_documents(tmp_path), transport=send)
    lab.run(CUSTOM, "single_llm")
    with pytest.raises(ValueError, match="target"):
        _change(lab, 1, targets=["memory", "memory"])
    with pytest.raises(ValueError):
        _change(lab, 1)
    assert lab.trials()[-1]["actual"] == {"optimizer": 1, "rag": 1}
    assert lab.trials()[-1]["state"]["memory"] == ""
    assert '{"memory":' in lab.requests(2)[0][0]["content"]


def test_j7_no_distinct_candidate(tmp_path: Path) -> None:
    """Keep receipts for duplicate proposals without inventing a human choice."""
    from types import SimpleNamespace

    def unchanged(**kwargs: Any) -> Any:
        """Emit an empty patch."""
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))])

    lab = StudentLab(tmp_path / "pair", dea_csv=_documents(tmp_path), j7=True, transport=unchanged)
    lab.run(CUSTOM, "single_llm")
    row = _change(lab, 1, candidates=2, gate=HumanGate(responder=lambda r: pytest.fail("no choices")))
    assert len(row["candidate_states"]) == 1 and row["chosen"] == 0
    assert row["duplicate_proposals"] == 2 and row["actual"] == {"rag": 1, "optimizer": 2}
    assert row["validation_from"] == 1


def test_j7_branches_and_training_only(tmp_path: Path) -> None:
    """Use optimization depth for matched batches and policies, independent of validation ancestry."""
    from trace_bench.hitl import FeedbackPolicy, SelectionPolicy

    lab = StudentLab(tmp_path / "pair", j7=True, dea_csv=_documents(tmp_path))
    _baselines(lab)
    for i, arch in enumerate(("single_llm", "langgraph3", "harness"), 1):
        parent = lab.run(CUSTOM, arch, parent=i, hypothesis="Check state", trace="native")
        assert parent["trace"] == "off" and not parent["targets"]
        first = _change(lab, parent["id"], feedback=FeedbackPolicy("first_k", k=1))
        assert first["human_feedback"]["source"] == "human"
        assert first["training"][0][0]["case"] == "doc1"
        assert first["training"][1][0]["memory_reads"] == first["training"][1][0]["calls"]
        assert first["training"][0][0]["memory_reads"] == 0
        assert first["training"][1][0]["output"]
        assert first["decisions"]["selection"]["status"] == "answered"
        for policy in ("first_k", "on_stagnation"):
            second = _change(lab, first["id"], feedback=policy)
            assert "human_feedback" not in second
            assert second["training"][0][0]["case"] == "doc2"
            assert "doc4" not in json.dumps(lab.requests(second["id"]))
    with pytest.raises(ValueError, match="final"):
        _change(lab, 1, selection="final")
    with pytest.raises(ValueError, match="shortlist"):
        _change(lab, 1, selection=SelectionPolicy("each_step", top_k=1))
    shuffled = [_change(lab, i, sampling="shuffle", batch=2) for i in [1, 2, 3]]
    assert len({tuple(x["case"] for x in t["training"][0]) for t in shuffled}) == 1
    assert "doc7" not in lab.export().read_text()


def test_j7_revision_and_final_outage(tmp_path: Path) -> None:
    """Reject cache drift and lock the original decision even after a partially billed outage."""
    src = _documents(tmp_path)
    lab = StudentLab(tmp_path / "pair", j7=True, dea_csv=src, revision="build1")
    _baselines(lab)
    with pytest.raises(ValueError, match="different"):
        StudentLab(tmp_path / "pair", j7=True, dea_csv=src, revision="build2")

    def fail(**kwargs: Any) -> Any:
        """Simulate an ambiguous timeout."""
        raise TimeoutError("do not export provider details")

    again = StudentLab(tmp_path / "pair", j7=True, dea_csv=src, revision="build1", transport=fail)
    with pytest.raises(ExecutionError):
        again.run(CUSTOM, "harness", parent=3, freeze=True)
    with pytest.raises(ValueError, match="dispatched"):
        again.run(CUSTOM, "harness", parent=3, freeze=True)
    assert again.balance()["test"]["used"] == 1
    assert "do not export" not in again.export().read_text()


def test_workshop_profile_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep arbitrary registered tabs, launchers and other pairs' runs out of the workshop."""
    pytest.importorskip("gradio")
    from trace_bench.ui import app
    from trace_bench.ui.student_tab import student_ui

    lab = StudentLab(tmp_path / "pair", j7=True, dea_csv=_documents(tmp_path))
    monkeypatch.setattr(app, "_resolve_extra_tabs", lambda *_: pytest.fail("No plugin discovery in J7"))
    for demo in (app.build_ui(workshop=lab), student_ui(lab)):
        components = demo.config["components"]
        tabs = [c["props"]["label"] for c in components if c["type"] == "tabitem"]
        assert tabs == ["Trial", "Human review", "Trial history and optimizer graphs"]
        assert [c["props"]["value"] for c in components if c["type"] == "button"
                and str(c["props"].get("value", "")).startswith("Compare ")] == ["Compare documents"]
        assert not any(c["props"].get("label") in ("runs_dir", "Config editor") for c in components)
    for options in ({"review_gate": HumanGate()}, {"session_setup": {}}, {"extra_tabs": [("Unsafe", print)]}):
        with pytest.raises(ValueError, match="workshop"):
            app.build_ui(workshop=lab, **options)


def test_j7_ui_and_comparison(tmp_path: Path) -> None:
    """Use case IDs for deltas, preserve a non-winning branch and pass a string to Gradio."""
    pytest.importorskip("gradio")
    from trace_bench.ui.student_tab import student_ui

    lab = StudentLab(tmp_path / "pair", j7=True, dea_csv=_documents(tmp_path))
    _baselines(lab)
    app = student_ui(lab)
    handlers = {fn.fn.__name__: fn.fn for fn in app.fns.values() if hasattr(fn.fn, "__name__")}
    assert handlers["parents"](CUSTOM, 3).value == 3
    assert handlers["refresh"](CUSTOM, None)[0].value == 1
    assert handlers["paired"](3, 0) == handlers["paired"](3, 1)
    assert handlers["methods"]("native", "OptoPrimeV2", ["memory"]).value == "feedback search"
    assert handlers["methods"]("native", "OptoPrimeV2", ["solver_prompt"]).value == "OptoPrimeV2"
    assert "doc1" in handlers["preview"](CUSTOM, "harness", "feedback search", 1, 1, 3, "sequential")
    assert isinstance(handlers["download"](), str)
    assert Path(handlers["download"]()) == lab.export()
    confirmation = handlers["confirm_parent"](CUSTOM, 3, True)
    new = _change(lab, 1)
    assert "doc2" in handlers["preview"](CUSTOM, "single_llm", "feedback search", 1, 1, new["id"], "sequential")
    comparison = handlers["paired"](new["id"], 1)
    assert comparison.count('class="tb-axis"') == 3
    assert all(name in comparison for name in ("Document", "Quality Δ", "Calls Δ", "doc4", "doc5", "doc6"))
    with pytest.raises(ValueError, match="different"):
        handlers["paired"](new["id"], new["id"])
    with pytest.raises(Exception, match="confirm|Confirm"):
        handlers["freeze"](CUSTOM, 3, True, confirmation)
    assert lab.balance()["test"]["used"] == 0
    assert new["comparison"]["reference"] == 1
    assert handlers["paired"](new["id"], 0) == handlers["paired"](new["id"], 1)
    assert [r["case"] for r in new["comparison"]["cases"]] == ["doc4", "doc5", "doc6"]
    assert sum(r["gain"] for r in new["comparison"]["cases"]) / 3 == pytest.approx(
        new["score"] - lab.trials()[0]["score"]
    )
    sealed = lab.run(CUSTOM, "harness", parent=3, freeze=True)
    assert sealed["actual"] == {"test": 9}
    balance = lab.balance()
    recorded = handlers["paired"](sealed["id"], 0)
    assert f"#{sealed['id']} vs #3" in recorded and "doc7" in recorded and "doc4" not in recorded
    with pytest.raises(ValueError, match="validation"):
        handlers["paired"](sealed["id"], 1)
    assert lab.balance() == balance


def test_j7_full_budget(tmp_path: Path) -> None:
    """Exercise all 21 interventions with distinct winners and no validation discounts."""
    from types import SimpleNamespace

    n = 0

    def send(**kwargs: Any) -> Any:
        """Force unique changes so every validation is billed."""
        nonlocal n
        text = "record"
        if "response_format" in kwargs:
            n += 1
            targets = json.loads(kwargs["messages"][-1]["content"])["targets"]
            text = json.dumps({k: f"proposal {n}" for k in targets})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    lab = StudentLab(tmp_path / "pair", j7=True, dea_csv=_documents(tmp_path), transport=send)
    _baselines(lab)
    for parent in (1, 2, 3):
        _change(lab, parent)
        fixed = _change(lab, parent, feedback="every_step")
        _change(lab, parent, feedback="low_score")
        _change(lab, fixed["id"], feedback="every_step")
        _change(lab, fixed["id"], feedback="low_score")
    moved = lab.run(CUSTOM, "harness", parent=4, transfer=True, hypothesis="Measure Hm")
    for _ in range(3):
        first = _change(lab, moved["id"], targets=["solver_prompt"])
        _change(lab, first["id"], targets=["reviewer_prompt"])
    assert lab.balance()["rag"]["used"] == 295 and lab.balance()["optimizer"]["used"] == 21
    assert lab.run(CUSTOM, "harness", parent=lab.trials()[-1]["id"], freeze=True)["actual"] == {"test": 18}


def test_j7_case_comparison() -> None:
    """Pair by document, including a regression hidden by a positive mean."""
    from trace_bench.student_lab import compare_cases

    before = [{"case": i, "quality": 0.4, "score": 0.39, "calls": 1} for i in ("a", "b")]
    after = [{**before[1], "score": 0.3}, {**before[0], "score": 0.6}]
    comparison = compare_cases(before, after)
    assert comparison["gain"] == pytest.approx(0.06)
    assert (comparison["wins"], comparison["losses"]) == (1, 1)
    assert comparison["cases"][0]["case"] == "b" and comparison["cases"][0]["gain"] < 0
    for invalid in [after[:1], after[:1] * 2, [], [after[0], {**after[1], "score": float("nan")}]]:
        with pytest.raises(ValueError, match="cases"):
            compare_cases(before, invalid)


def test_j7_training_evidence(tmp_path: Path) -> None:
    """Record actual reads and truncation without sending validation text to the optimizer."""
    from types import SimpleNamespace

    def send(**kwargs: Any) -> Any:
        """Force a visible truncation on each generated document."""
        reply = '{"memory":"Preserve source dates."}' if "response_format" in kwargs else "truncated text"
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=reply),
                    finish_reason="length" if "response_format" not in kwargs else "stop",
                )
            ]
        )

    lab = StudentLab(tmp_path / "pair", j7=True, dea_csv=_documents(tmp_path), transport=send)
    _baselines(lab)
    updated = _change(lab, 1)
    transferred = lab.run(CUSTOM, "harness", parent=updated["id"], hypothesis="Test memory", transfer=True)
    assert transferred["comparison"]["reference"] == 3 and transferred["changed"] == ["memory"]
    assert transferred["scores"][0]["memory_reads"] == 3
    assert transferred["scores"][0]["truncated"] and "output" not in transferred["scores"][0]
    assert updated["training"][0][0]["output"] == "truncated text"
    assert updated["training"][1][0]["generations"][0]["role"] == "single_llm"
    assert "doc7" not in lab.export().read_text()


def test_j7_offline_rehearsal(tmp_path: Path) -> None:
    """A public rehearsal cannot touch a private ledger, even when passed a different task."""
    lab = StudentLab(tmp_path, j7=True)
    assert lab.tasks == (TASK,)
    with pytest.raises(ValueError, match="different"):
        StudentLab(tmp_path, j7=True, dea_csv=_documents(tmp_path))
    lab.run(TASK, "single_llm")
    with pytest.raises(ValueError):
        lab.run(TASK, "harness", parent=1, transfer=True, hypothesis="Missing H0")
    assert lab.balance()["rag"]["used"] == 1


def test_j7_private_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Detect solution drift and broken private rows before any dispatch, without leaking IDs."""
    from trace_bench.dea import generation, runtime

    for module in (generation, runtime):
        monkeypatch.setattr(module, "resolve_root", lambda *args, **kwargs: tmp_path)
    monkeypatch.setenv("DEA_EMBEDDING_BACKEND", "hf")
    monkeypatch.setenv("DEA_EMBEDDING_MODEL", "fake-encoder")
    csv_path = tmp_path / "custom.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task_id", "request_prompt", "dea_solution_path"])
        for i in range(9):
            name = f"solution-{i}.json"
            writer.writerow([f"private-{i}", f"Report {i}.", name])
            (tmp_path / name).write_text(json.dumps({"plan": [{"section": "x", "content": str(i)}]}))
    opts = {
        "j7": True,
        "mode": "real",
        "dea_csv": csv_path,
        "transport": lambda **kw: pytest.fail("unexpected dispatch"),
    }
    lab = StudentLab(tmp_path / "private", **opts)
    last = tmp_path / "solution-8.json"
    last.write_text(last.read_text().replace('"8"', '"changed"'))
    with pytest.raises(ValueError, match="changed"):
        lab.run(CUSTOM, "single_llm")
    last.write_text('{"plan":[]}')
    with pytest.raises(ValueError, match="reference"):
        StudentLab(tmp_path / "invalid", **opts)
    csv_path.write_text(csv_path.read_text().replace("private-8", "private-7"))
    with pytest.raises(ValueError) as error:
        StudentLab(tmp_path / "duplicates", **opts)
    assert "private-7" not in str(error.value)
    assert lab.balance()["rag"]["used"] == 0


def test_j7_partial_final_does_not_publish_baseline(tmp_path: Path) -> None:
    """Even a crash in the second arm keeps the completed reference sealed."""
    from types import SimpleNamespace

    remaining = None

    def send(**kwargs: Any) -> Any:
        """Stop after the reference arm."""
        nonlocal remaining
        if remaining is not None:
            if remaining == 0:
                raise TimeoutError("provider")
            remaining -= 1
        reply = '{"memory":"Read me"}' if "response_format" in kwargs else "output"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    lab = StudentLab(tmp_path / "pair", j7=True, dea_csv=_documents(tmp_path), transport=send)
    _baselines(lab)
    memory = _change(lab, 1)
    moved = lab.run(CUSTOM, "harness", parent=memory["id"], transfer=True, hypothesis="Measure Hm")
    remaining = 9
    with pytest.raises(ExecutionError):
        lab.run(CUSTOM, "harness", parent=moved["id"], freeze=True)
    assert lab.balance()["test"]["used"] == 10
    assert "doc7" not in lab.export().read_text()
    with pytest.raises(ValueError, match="dispatched"):
        lab.run(CUSTOM, "harness", parent=moved["id"], freeze=True)


@pytest.mark.skipif(not os.getenv("TB_J7_OLLAMA_MODEL"), reason="opt-in local Ollama and real DEA evaluation")
def test_j7_real_optimization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Require a selected training improvement and a measured validation gain on public DEA data."""
    import requests
    from openai.types.chat import ChatCompletion

    monkeypatch.chdir(tmp_path)  # DEA creates a relative temp/ tree for each document.
    model = os.environ["TB_J7_OLLAMA_MODEL"]

    def local(**kwargs: Any) -> ChatCompletion:
        """Route both roles to Ollama without changing the workshop prompts or replies."""
        kwargs.pop("extra_body", None)
        kwargs.update(model=model, temperature=0)
        response = requests.post("http://127.0.0.1:11434/v1/chat/completions", json=kwargs, timeout=180)
        response.raise_for_status()
        return ChatCompletion.model_validate(response.json())

    lab = StudentLab(tmp_path, mode="real", j7=True, transport=local, revision=f"ollama/{model}")
    base = lab.run(TASK, "single_llm")
    for arch in ("langgraph3", "harness"):
        h0 = lab.run(TASK, arch, parent=1, hypothesis="Compare baseline orchestration.")
    gate = HumanGate(
        responder=lambda request: (
            "Prefer exact headings, a concise paragraph and verbatim source "
            "attribution. Do not copy document-specific facts."
        )
    )
    gains = []
    for objective in (
        (
            "A reusable editorial checklist should help. Return exactly one JSON field named memory, a single short "
            "string. Prompt the writer for specific markdown structure, exact facts and a source in each report. "
            "Never include specific data."
        ),
        "Improve factual fidelity. Preserve all facts and source attribution. Keep the memory short and reusable.",
        "Write concise reports. Use the supplied wording for each fact, avoid interpretation and respect headings.",
    ):
        result = lab.run(
            TASK,
            "single_llm",
            parent=1,
            hypothesis="Reusable instructions improve writing.",
            objective=objective,
            targets=["memory"],
            method="feedback search",
            trace="native",
            feedback="every_step",
            gate=gate,
        )
        scores = result["candidate_scores"]
        print("Training", scores, "validation", base["score"], result["score"])
        if result["chosen"] and scores[result["chosen"]] > scores[0]:
            gains.append(result)
            if result["score"] > base["score"]:
                break
    assert gains, "No distinct training improvement"
    best = max(gains, key=lambda row: row["score"])
    assert best["score"] > base["score"] and "validation_from" not in best
    from trace_bench.ui.compare import case_table

    assert best["comparison"]["gain"] == pytest.approx(best["score"] - base["score"])
    html = case_table(TASK, best["comparison"], "Validation")
    assert "Document" in html and f"{best['comparison']['gain']:+.5g}" in html
    moved = lab.run(TASK, "harness", parent=best["id"], transfer=True, hypothesis="Check portability.")
    assert moved["changed"] == ["memory"]
    print("Harness validation", h0["score"], moved["score"])
    tuned = lab.run(
        TASK,
        "harness",
        parent=moved["id"],
        method="feedback search",
        targets=["reviewer_prompt"],
        hypothesis="Improve review.",
        objective="Preserve all quantitative facts with source attribution.",
    )
    assert tuned["state"]["memory"] == moved["state"]["memory"]
    print("Reviewer", tuned["candidate_scores"], tuned["score"])
    winner = max((h0, moved, tuned), key=lambda row: row["score"])
    final = lab.run(TASK, "harness", parent=winner["id"], freeze=True)
    assert final["baseline_id"] == h0["id"] and final["actual"] == final["maximum"]
    assert f"{final['comparison']['gain']:+.5g}" in case_table(TASK, final["comparison"], "Test")
    print("Test", final["comparison"], "debits", lab.balance())
