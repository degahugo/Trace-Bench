"""internal:rag_research_team: metrics, offline stand-ins, Trace model, optimisation, BenchRunner.

Tests that need the kit's corpus skip when it is not available offline
(set TRACE_BENCH_RAG_DATA to the kit's data/ folder to run them).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from trace_bench.examples.rag_research_team import PROMPTS, load_cases
from trace_bench.examples.rag_research_team.metrics import citations, score_note, sentences
from trace_bench.examples.rag_research_team.sim import (AgentStub, OptimizerStub, candidate_edits, propose_edit,
                                                        scripted_reviewer)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeCorpus:
    def valid_citation(self, kind, ident):
        return (kind, ident.split(",")[0].strip()) in {("article", "survey"), ("patent", "EP1")}


CASE = {"facts": [{"text": "uses cuffs", "any": ["cuff", "cuffs"]}, {"text": "balloon", "any": ["balloon probe"]}],
        "sources": ["article:survey", "patent:EP1"]}


def test_sentences_keep_citations_whole():
    note = "Cuffs are common [article:survey, p. 3]. A balloon probe is used [patent:EP1]. Related [article:x, p. 1]."
    assert sentences(note) == ["Cuffs are common [article:survey, p. 3].", "A balloon probe is used [patent:EP1].",
                               "Related [article:x, p. 1]."]
    assert citations(sentences(note)[2]) == [("article", "x, p. 1")]


def test_score_note_support_and_invented_citations():
    good = "Most devices use cuffs [article:survey, p. 3]. A balloon probe goes in the esophagus [patent:EP1]."
    m = score_note(good, CASE, _FakeCorpus())
    assert m["score"] == 1.0 and m["source_recall"] == 1.0 and m["citation_validity"] == 1.0
    uncited = "Most devices use cuffs. A balloon probe goes in the esophagus [patent:EP1]."
    m = score_note(uncited, CASE, _FakeCorpus())
    assert m["score"] == 0.5 and m["unsupported_facts"] == ["uses cuffs"] and m["uncited_sentences"] == 1
    invented = good + " Same result elsewhere [patent:EP999]."
    m = score_note(invented, CASE, _FakeCorpus())
    assert m["score"] == 0.5 and m["invalid_citations"] == ["[patent:EP999]"]


def _ask(llm, system, user):
    return llm(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])


def test_agent_stub_reacts_to_directives():
    llm = AgentStub()
    plan = json.loads(_ask(llm, "Plan.", "Question: Which patent describes a strut?\nReturn the plan as JSON: ..."))
    assert [s["specialist"] for s in plan["steps"]] == ["patents"]
    plan = json.loads(_ask(llm, "Ask every specialist.", "Question: Which patent describes a strut?\nReturn the plan as JSON"))
    assert [s["specialist"] for s in plan["steps"]] == ["patents", "articles", "references"]
    obs = "Observations (each line starts with its citation tag):\n[patent:EP1] Strut (2000-01-01). Claim: A dual piston strut.\n"
    user = f"Question: Which patent describes a strut?\n\n{obs}\nWrite the note."
    assert "[patent:EP1]" not in _ask(llm, "Write a note.", user)
    with_tags = _ask(llm, "Write a note with citation tags.", user)
    assert "[patent:EP1]" in with_tags and "[patent:EP0600000]" in with_tags  # invents one without the constraint
    assert "EP0600000" not in _ask(llm, "Use citation tags. Never invent a citation.", user)
    review = _ask(llm, "Remove every sentence whose citation tag is not in the observations.",
                  f"Observations:\n[patent:EP1] x\n\nDraft note:\n{with_tags}\n\nReturn the final note only.")
    assert "EP0600000" not in review and "[patent:EP1]" in review
    assert llm.calls == {"planner": 2, "writer": 3, "reviewer": 1, "other": 0}


def test_optimizer_stand_ins():
    params = {"writer_prompt0": "Write.", "planner_prompt0": "Plan.", "top_k0": 2}
    fb = "Invalid citations (no such document): [patent:EP9].\nMissing facts: x.\n\nHuman feedback: [planner] Ask every specialist."
    edits = candidate_edits(params, fb)
    assert edits[0] == ({"planner_prompt0": "Plan. Ask every specialist."}, "human instruction")
    assert [r for _, r in edits[1:]] == ["never_invent", "more passages per query"]
    assert propose_edit(params, fb, rank=9) == {}
    prompt = ('# Variables\n<variable name="writer_prompt0" type="str">\n<value>\nWrite.\n</value>\n</variable>\n'
              '# Feedback\nInvalid citations (no such document): [patent:EP9].\n')
    stub = OptimizerStub()
    first, second = (stub(messages=[{"role": "user", "content": prompt}]) for _ in range(2))
    assert "<name>writer_prompt0</name>" in first and "never invent" in first
    assert first != second  # the same problem asked twice gives the next edit
    assert stub(messages=[{"role": "user", "content": "# Variables\n# Feedback\nAll good."}]) == "TERMINATE"


def test_scripted_reviewer():
    from trace_bench.hitl import Decision

    d = Decision("r", "feedback", 0, 0.0, draft="Score 0.1\nInvalid citations (no such document): [x:y].\nMissing facts: a.")
    assert scripted_reviewer(d).splitlines()[0].startswith("[writer] Never invent")
    opts = [{"index": 0, "score": 0.5}, {"index": 2, "score": 0.5}, {"index": 1, "score": 0.2}]
    assert scripted_reviewer(Decision("r", "selection", 0, 0.0, payload={"options": opts}, draft=0)) == 2


def test_cases_split_and_shape():
    cases = load_cases()
    assert [sum(c["split"] == s for c in cases) for s in ("train", "validate", "test")] == [6, 6, 6]
    assert len({c["id"] for c in cases}) == 18 and all(c["facts"] and c["sources"] for c in cases)


# --------------------------------------------------------------------------- with the corpus

def _corpus_or_skip():
    from trace_bench.examples.rag_research_team.corpus import load_corpus

    try:
        return load_corpus(download=False)
    except FileNotFoundError:
        pytest.skip("RAG corpus not available offline (set TRACE_BENCH_RAG_DATA)")


def test_cases_are_grounded_in_the_corpus():
    from trace_bench.examples.rag_research_team.metrics import verify_cases

    assert verify_cases(load_cases(), _corpus_or_skip()) == []


@pytest.mark.parametrize("strategy", ["fine", "coarse"])
def test_traced_team_optimised_offline(strategy):
    from opto.optimizers import OptoPrimeV2

    from trace_bench.examples.rag_research_team import build_trace_problem

    _corpus_or_skip()
    b = build_trace_problem(trace_strategy=strategy)
    team, guide, ds = b["param"], b["guide"], b["train_dataset"]
    team.llm = b["stub_llm"]
    assert sorted(p.name.split(":")[0] for p in team.parameters()) == [
        "planner_prompt", "reviewer_prompt", "top_k", "writer_prompt"]

    def mean_score():
        return sum(guide(q, team(q).data, i)[0] for q, i in zip(ds["inputs"], ds["infos"])) / len(ds["inputs"])

    before = mean_score()
    opt = OptoPrimeV2(team.parameters(), llm=b["stub_optimizer_llm"])
    for step in range(6):
        q, info = ds["inputs"][step], ds["infos"][step]
        out = team(q)
        opt.zero_feedback()
        opt.backward(out, guide(q, out.data, info)[1])
        opt.step()
    assert mean_score() > before + 0.3
    assert team.prompts() != {**PROMPTS, "top_k": 2}


def test_replayed_observations_and_objective_modes():
    from trace_bench.examples.rag_research_team import build_trace_problem

    _corpus_or_skip()
    b = build_trace_problem(replay_observations=True, objective_mode="pareto")
    assert len(b["param"].replay) == 12 and b["objective_config"].mode == "pareto"
    plain = build_trace_problem()
    assert "objective_config" not in plain and plain["test_dataset"]["inputs"] == []  # test sealed by default
    assert len(build_trace_problem(include_test=True)["test_dataset"]["inputs"]) == 6


def test_benchrunner_stub_run(tmp_path):
    import trace_bench.runner as R
    from trace_bench.config import RunConfig

    _corpus_or_skip()
    os.chdir(REPO_ROOT)
    cfg = RunConfig.from_dict({
        "runs_dir": str(tmp_path), "mode": "stub", "seeds": [1],
        "tasks": [{"id": "internal:rag_research_team"}],
        "trainers": [{"id": "PrioritySearch", "params_variants": [
            {"ps_steps": 2, "ps_batches": 1, "ps_candidates": 2, "ps_proposals": 2, "num_threads": 1,
             "trainable_params": ["writer_prompt", "planner_prompt"]}]},
            {"id": "OptimizeAnythingTrainer", "params_variants": [{"max_metric_calls": 20}]}],
    })
    s = R.BenchRunner(cfg).run()
    rows = {r["trainer_id"]: r for r in s.results}
    assert all(r["status"] == "ok" for r in rows.values())
    assert rows["PrioritySearch"]["score_val_final"] > rows["PrioritySearch"]["score_val_initial"]
    assert rows["OptimizeAnythingTrainer"]["score_val_final"] > rows["OptimizeAnythingTrainer"]["score_val_initial"]


def test_openrouter_reasoning_is_scoped_to_the_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """RAG and optimiser must send different reasoning options even on the same model."""
    from unittest.mock import Mock
    from opto.utils import llm as opto_llm
    from trace_bench.examples import rag_research_team as rag
    from trace_bench.llm import DEFAULT_OPENROUTER_MODEL, with_openrouter_reasoning
    from trace_bench.runner import _make_optimizer_litellm

    agent = Mock()
    monkeypatch.setattr(rag, "load_corpus", lambda _path: _FakeCorpus())
    monkeypatch.setattr(opto_llm, "LLM", lambda **kwargs: agent)
    client = rag.build_trace_problem(agent_model=DEFAULT_OPENROUTER_MODEL)["param"].llm
    client(messages=[])
    agent.assert_called_once_with(messages=[], extra_body={"reasoning": {"effort": "none"}})

    optimizer = Mock()
    _make_optimizer_litellm(lambda **kwargs: optimizer, DEFAULT_OPENROUTER_MODEL)(messages=[])
    optimizer.assert_called_once_with(messages=[], extra_body={"reasoning": {"effort": "high"}})
    assert with_openrouter_reasoning(agent, "local/model", "none") is agent
    with pytest.raises(ValueError, match="effort"):
        with_openrouter_reasoning(agent, DEFAULT_OPENROUTER_MODEL, "unknown")

@pytest.mark.parametrize("include", [False, True])
def test_registry_respects_rag_test_opt_in(include: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only opt-in RAG evaluations may ask the runner to score held-out examples."""
    from trace_bench import registry
    from trace_bench.examples import rag_research_team as rag

    monkeypatch.setattr(rag, "load_corpus", lambda _: _FakeCorpus())
    bundle = registry.load_task_bundle("internal:rag_research_team", tmp_path, {"include_test": include})
    assert bundle["validate_dataset"]["inputs"]
    if include:
        assert len(bundle["test_dataset"]["inputs"]) == 6
    else:
        assert bundle.get("test_dataset") is None
        assert rag.build_trace_problem()["test_dataset"] == {"inputs": [], "infos": []}


@pytest.mark.parametrize("flag", ["false", 1, None])
def test_rag_test_requires_boolean(flag: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A truthy string or a malformed flag must not unseal the test split."""
    from trace_bench import registry
    from trace_bench.examples import rag_research_team as rag

    monkeypatch.setattr(rag, "load_corpus", lambda _: _FakeCorpus())
    with pytest.raises(ValueError, match="include_test"):
        registry.load_task_bundle("internal:rag_research_team", tmp_path, {"include_test": flag})
