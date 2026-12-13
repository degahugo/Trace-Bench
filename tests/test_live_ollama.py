"""Opt-in real PrioritySearch and interactive smoke tests for the registered problem families.

Run in an isolated workspace with no credentials. LLM4AD executes generated
Python. Set TRACE_BENCH_LIVE_OLLAMA to the installed Ollama tag. See docs/ui-guide.md.
"""

from __future__ import annotations

import json
import math
import os
import time
import uuid
from pathlib import Path
from typing import Any

import pytest

from trace_bench.ui import app, compare

GAIN_CASES = {"numeric", "sum", "multi", "trace"}
TAG = os.getenv("TRACE_BENCH_LIVE_OLLAMA")
BASE = "http://127.0.0.1:11434"
CASES = {
    "numeric": ("internal:numeric_param", "float"),
    "sum": ("internal:multi_param", ""),
    "code": ("internal:code_param", "str"),
    "multi": ("internal:multiobjective_convex", "str"),
    "trace": ("trace_examples:opentrace_train_single_node", "int"),
    "bins": ("llm4ad:online_bin_packing_local", ""),
    "bbeh": ("hf:bbeh_eight/causal_understanding", "prompt_template"),
    "hotpot": ("hf:hotpot_qa", "meta_instructions"),
    "arc": ("hf:arc_challenge", "prompt_template"),
    "gsm": ("hf:gsm8k", "prompt_template"),
    "veri": ("veribench:binary_search", "str"),
    "dea": ("dea:demo", "system_prompt"),
    "rag": ("internal:rag_research_team", "writer_prompt"),
    "terminal": ("terminal_bench:local-check", "str"),
}


@pytest.mark.skipif(not TAG, reason="Set TRACE_BENCH_LIVE_OLLAMA for local real inference")
@pytest.mark.parametrize(
    "case,pathway",
    [(case, path) for case in CASES for path in ("benchmark", "interactive")]
    + [("numeric", "default"), ("multi", "default")],
)
def test_local_optimization(pathway: str, case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check actual optimizer calls, candidate validation and saved evaluations in one step."""
    import litellm

    task, target = CASES[case]
    model = f"ollama_chat/{TAG}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRACE_DEFAULT_LLM_BACKEND", "LiteLLM")
    monkeypatch.setenv("OLLAMA_API_BASE", BASE)
    monkeypatch.setenv("TRACE_LITELLM_MODEL", model)
    options: dict[str, Any] = {}
    if task.startswith(("hf:", "dea:")):
        options.update(num_train=1, num_validate=1, num_test=1)
    optimizer: dict[str, Any] = {"max_tokens": 1300 if case in {"bins", "terminal"} else 2048}
    if case in {"terminal", "dea", "veri", "rag"}:
        optimizer["highlight_variables"] = True
    if case == "sum":
        optimizer["objective"] = (
            "Revise both numeric variables so their sum matches the target in the feedback. "
            "Return both variables under their exact names."
        )
    elif case == "multi":
        options["objective_mode"] = "weighted"
    elif case == "veri":
        options["allow_heuristic"] = True
    elif case == "rag":
        from trace_bench.examples import rag_research_team as rag

        load = rag.load_cases
        monkeypatch.setattr(rag, "load_cases", lambda split: load(split)[:1])
        options["replay_observations"] = True
    elif case == "dea":
        from trace_bench.dea import generation

        # Use the OpenAI-compatible loopback endpoint for the generator as well.
        monkeypatch.setattr(generation, "OPENROUTER", BASE + "/v1")
        monkeypatch.setenv("OPENROUTER_API_KEY", uuid.uuid4().hex)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("DEA_EMBEDDING_BACKEND", "hf")
        optimizer["objective"] = (
            "Rewrite the system_prompt to improve the document score using the evaluation feedback. "
            "Propose a different, more specific instruction for the summarizer. Keep the /no_think suffix."
        )
        options.update(
            auto_clone=False,
            generation_backend="openrouter",
            target_model_id=TAG,
            initial_system_prompt="Summarize in concise English. /no_think",
            initial_model_params={"generation_temperature": 0, "generation_max_tokens": 384},
            max_generation_tokens=384,
            timeout_seconds=90,
        )
    elif case == "terminal":
        path = os.getenv("TRACE_BENCH_HARBOR_TASK")
        if not path:
            pytest.skip("Set TRACE_BENCH_HARBOR_TASK to a local Harbor task directory")
        task = f"terminal_bench:{Path(path).name}"
        options.update(
            harbor_task_path=path,
            harbor_env="docker",
            harbor_model=model,
            harbor_agent_kwargs={"max_turns": 2, "record_terminal_session": False, "temperature": 0.0},
            harbor_cli_timeout_seconds=170,
        )
        optimizer["objective"] = (
            "Improve the terminal prompt template. Suggest a short plain text prompt with {instruction} and {terminal_state}. "
            "Use exactly those two placeholders and NO other braces. Describe the response schema in words. "
            "For file content tasks remind the agent to use printf for newlines, avoid echo -n and verify output."
        )
    params: dict[str, Any] = {
        "ps_steps": 1,
        "ps_candidates": 1,
        "ps_proposals": 1,
        "ps_batches": 1,
        "num_threads": 1,
    }
    from trace_bench.ui.interactive import Session, load_view

    config = {
        "mode": "real",
        "run_id": case,
        "seeds": [123],
        "max_workers": 1,
        "job_timeout": 0,
        "llm": {"provider": "ollama", "model": model, "base_url": BASE},
        "tasks": [{"id": task, "eval_kwargs": options}],
        "trainers": [
            {
                "id": "PrioritySearch",
                "optimizer": None if pathway == "default" else "OptoPrime",
                "logger": "none",
                "optimizer_kwargs": optimizer,
                "params_variants": [params],
            }
        ],
    }
    client = litellm.completion
    calls: list[int] = []

    def measured(*args: Any, **kwargs: Any) -> Any:
        """Count nonempty real responses, without recording prompts or model output."""
        assert (args[0] if args else kwargs.get("model")) == model
        kwargs.setdefault("temperature", 0)
        kwargs.setdefault("timeout", 100)
        kwargs.setdefault("max_tokens", 180 if case == "rag" else 320)
        if (
            pathway != "default"
            and case in {"code", "dea", "veri", "rag", "multi", "terminal"}
            and kwargs.get("response_format")
        ):
            # Constrain only the JSON shape. The local model supplies the new parameter value.
            suggestion = {"type": "object", "properties": {target: {"type": "string"}}, "required": [target]}
            schema = {"type": "object", "properties": {"suggestion": suggestion}, "required": ["suggestion"]}
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "proposal", "schema": schema},
            }
        result = client(*args, **kwargs)
        if result.choices[0].message.content:
            calls.append(result.usage.total_tokens)
        return result

    monkeypatch.setattr(litellm, "completion", measured)
    cfg, root, _, key = app._prepare_launch(
        str(tmp_path), app._default_tasks_root(), json.dumps(config), None, "", "editor"
    )
    view = load_view(cfg, root, 0)
    targets = [target] if target else ["float[0]", "float[1]"] if case == "sum" else view.names
    if pathway != "benchmark":
        session = Session()
        session.start(
            view,
            cfg,
            root,
            key,
            {
                "targets": targets,
                "steps": 1,
                "batch_size": 1,
                "candidates": 1,
                "human_feedback": {"policy": "every_step"},
                "human_selection": {"policy": "each_step"},
            },
        )
        deadline = time.monotonic() + 600
        try:
            while session.worker.is_alive():
                assert time.monotonic() < deadline, "Live review timed out"
                for request in session.gate.wait_for_pending(timeout=0.25):
                    session.gate.respond(request.request_id, request.draft)
                session.worker.join(0.1)
        finally:
            session.cancel()
        assert session.result, session.status
        (step,) = session.result["history"]
        assert session.result["decisions"]["answered"] >= 1
        assert session.result["usage"]["optimizer"]["calls"] > 0 and calls
        assert set(session.result["final"]) == set(targets)
        scores = step["candidate_scores"]
        assert all(math.isfinite(x) for x in scores)
        assert scores[step["chosen"]] == max(scores)
        if case in GAIN_CASES:
            assert step["changed"] and max(scores) > scores[0], "No measurable improvement retained"
            assert all(session.result["final"][name] == value for name, value in step["changed"].items())
        assert len(scores) > 1, f"{case} produced no distinct scored candidate"
        assert step["chosen_by"] == "human" and session.result["decisions"]["answered"] == 2
        assert session.gate.log.path.is_file() and (session.gate.log.path.parent / "result.json").is_file()
        if case == "dea":
            assert list(session.gate.log.path.parent.rglob("metrics.json"))
        if case == "bins":
            assert min(scores) > -1_000_000
        if case == "terminal":
            trials = list(session.gate.log.path.parent.rglob("*.trial_result.json"))
            assert len(trials) == len(scores)
            assert all(json.loads(p.read_text()).get("verifier_result") for p in trials)
        print(case, pathway, step["candidate_scores"], len(calls), sum(calls))
        return
    from opto.optimizers import OptoPrime

    changed = []
    step_optimizer = OptoPrime.step

    def track_proposal(self: Any, *args: Any, **kwargs: Any) -> Any:
        """Observe projected changes before PrioritySearch decides whether to keep them."""
        update = step_optimizer(self, *args, **kwargs)
        changed.append(any(node.data != value for node, value in update.items()))
        return update

    monkeypatch.setattr(OptoPrime, "step", track_proposal)
    config = view.apply(cfg, root, targets)
    log, run = app._unified_run(
        str(tmp_path), app._default_tasks_root(), json.dumps(config), None, "", "editor"
    )
    assert run == case, log
    (row,) = compare.load_job_rows(tmp_path / run)
    assert row["status"] == "ok" and row["task_id"] == task
    assert int(row["total_tokens"]) > 0 and calls
    assert all(math.isfinite(float(row[k])) for k in ("score_val_initial", "score_val_final", "score_val"))
    job = tmp_path / run / "jobs" / row["job_id"]
    evaluation = json.loads((job / "artifacts/evaluation.json").read_text())
    assert evaluation["val_final"]["n"] and evaluation["val_final"]["dataset"] == row["evaluation_split"]
    if task.startswith(("hf:", "dea:")):
        assert row["evaluation_split"] == "validate_dataset" and math.isfinite(float(row["score_test"]))
    metadata = json.loads((job / "job_meta.json").read_text())
    chart = compare.initial_vs_final(metadata, evaluation)
    if "val_final_vs_initial" in evaluation or case in {"bins", "bbeh", "rag", "dea", "numeric"}:
        paired = evaluation["val_final_vs_initial"]
        assert chart.count('class="tb-axis"') == paired["n"] > 0
        assert f"mean gain {paired['mean_diff']:+.5g}" in chart
        assert paired["mean_diff"] == pytest.approx(float(row["score_val_final"]) - float(row["score_val_initial"]))
    else:
        assert "unavailable" in chart
    assert metadata["raw_params"]["trainable_params"] == targets
    assert len(metadata["trainable_selection"]["trainable"]) == len(targets)
    assert any(changed), f"{case} generated no changed parameter"
    if case in GAIN_CASES:
        assert float(row["score_val"]) > float(row["score_val_initial"]), "No measured gain"
        assert evaluation["selection"]["chosen"] == "final"
    if case == "dea":
        assert list((job / "artifacts/dea").glob("*/metrics.json"))
    if case == "bins":
        assert float(row["score_val"]) > -1_000_000
    if case == "terminal":
        trials = list((job / "artifacts/terminal_bench").glob("*.trial_result.json"))
        assert len(trials) >= 2 and all(json.loads(p.read_text()).get("verifier_result") for p in trials)
    print(
        case,
        row["evaluation_split"],
        row["score_val_initial"],
        row["score_val_final"],
        row["score_val"],
        row["score_test"],
        row["total_tokens"],
        len(calls),
    )
    assert "Validating newly proposed candidates: Sampling 1 agents" in (job / "stdout.log").read_text(), (
        "Optimizer called but no candidate reached validation"
    )
