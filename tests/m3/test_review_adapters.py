"""Offline benchmark boundary tests, including the code inside task templates."""

from __future__ import annotations

import ast
import json
import symtable
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from benchmarks.hf_qa import hf_qa_loader as hf
from trace_bench import cli, registry, runner, veribench_adapter
from trace_bench.dea import task as dea
from trace_bench.examples import multiobjective_bbeh as bbeh
from trace_bench.terminal_bench import harbor_runner as harbor
from trace_bench.terminal_bench import task as terminal

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "benchmarks/LLM4AD/benchmark_tasks"


def test_07_offline_check(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A configured Harbor model must not trigger dispatch through sanity checks."""
    monkeypatch.setenv("TRACE_BENCH_MODE", "real")
    monkeypatch.setenv("HARBOR_MODEL", "fake")
    monkeypatch.chdir(tmp_path)
    with patch.object(terminal, "run_harbor_eval") as run:
        cli.cmd_check(["terminal_bench:regex-log"], ".", checks="metric")
        run.assert_not_called()


def test_24_missing_objective_capability() -> None:
    """Give a usable compatibility error without silently dropping required metrics."""
    with patch.object(dea, "ObjectiveConfig", object):
        with pytest.raises(RuntimeError, match="OpenTrace.*required_metrics"):
            dea.build_trace_problem(task_id="demo")


def test_30_31_single_execution_and_validation() -> None:
    """Each BBEH validation example produces both scores in one invocation."""
    b = bbeh.build_trace_problem(n_train=3, n_val=2)
    assert len(b["validate_dataset"]["inputs"]) == 2
    assert not set(b["validate_dataset"]["inputs"]) & set(b["train_dataset"]["inputs"])
    with patch.object(bbeh, "_execute_pal_code", return_value=("True", 0.1, None)) as execute:
        result = runner._evaluate_bundle(b)
    assert execute.call_count == result["n"] == 2
    assert result["metrics"]["accuracy"] == result["score"]


def test_30_short_hf() -> None:
    """A short source must not quietly eliminate validation and test."""
    with patch.object(hf, "_load_hf_data", return_value=[object()]):
        with pytest.raises(ValueError, match="split"):
            hf._load_hf_partitions({}, [("train", "s", 1), ("validate", "s", 2)])


@pytest.mark.parametrize("error,code", [("timeout", 124), ("authentication failed", 1), ("bad task", 2)])
def test_38_harbor_retries(tmp_path: Path, error: str, code: int) -> None:
    """Compatibility retries must not repeat runtime failures."""
    with (
        patch.object(harbor, "harbor_available", return_value=True),
        patch.object(
            harbor,
            "_run_harbor_subprocess",
            return_value=SimpleNamespace(returncode=code, stdout="", stderr=error),
        ) as invoke,
    ):
        result = harbor.run_harbor_eval(
            job_name="n",
            jobs_dir=tmp_path,
            model_name="fake",
            env_type="fake",
            task_name="t",
            dataset="fake",
            timeout_seconds=1,
        )
    assert result.status == "failed" and invoke.call_count == 1


def test_39_distinct_templates(tmp_path: Path) -> None:
    """A reset evaluation counter cannot overwrite the previous prompt."""
    response = harbor.HarborEvalResult(1, "ok", tmp_path, None, {}, {}, None, "", "", [])
    with patch.object(terminal, "run_harbor_eval", return_value=response) as invoke:
        for prompt in ("first", "second"):
            guide = terminal.TerminalBenchGuide(eval_kwargs={"harbor_model": "fake"})
            guide.set_trace_bench_context(mode="real", artifacts_dir=tmp_path)
            guide.get_feedback("t", prompt, None)
    paths = [Path(c.kwargs["agent_kwargs"]["prompt_template_path"]) for c in invoke.call_args_list]
    assert [p.read_text() for p in paths] == ["first", "second"]
    assert len({c.kwargs["job_name"] for c in invoke.call_args_list}) == 2


@pytest.mark.parametrize(
    "name,kw",
    [("unknown:demo", {}), ("hf:bbeh/task", {"task_id": "other"}), ("hf:bbeh/task", {"subtask": "other"})],
)
def test_40_conflicting_tasks(name: str, kw: dict[str, str]) -> None:
    """Reject mislabeled datasets before attempting a download."""
    with patch.object(hf, "build_trace_problem", side_effect=AssertionError("unexpected load")):
        with pytest.raises(ValueError):
            registry.load_task_bundle(name, TASKS, kw)


@pytest.mark.parametrize("count", [0, -1, 2, True, 1.5])
def test_41_repeat_policy(count: float) -> None:
    """Only a single HF evaluation pass is currently supported."""
    with patch.object(hf, "_load_hf_data", side_effect=AssertionError("unexpected load")):
        with pytest.raises(ValueError, match="num_eval_repeats"):
            hf.build_trace_problem("bbeh", num_eval_repeats=count)


def test_42_heuristic_requires_opt_in() -> None:
    """Heuristic fallback cannot masquerade as formal verification."""
    with (
        patch.object(veribench_adapter, "_build_from_entrypoint", side_effect=NotImplementedError),
        patch.object(veribench_adapter, "_find_task_row", return_value={"code": "pass", "filename": "t.py"}),
    ):
        with pytest.raises(NotImplementedError, match="heuristic"):
            registry.load_task_bundle("veribench:t", ".")
        b = registry.load_task_bundle("veribench:t", ".", {"allow_heuristic": True})
        assert b["metadata"]["evaluator"] == "lean_heuristic"


def test_44_filtered_validation(tmp_path: Path) -> None:
    """Filtering excludes broken tasks before the manifest and validation pass."""
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"tasks": ["internal:missing", "terminal_bench:regex-log"]}))
    assert cli._task_in_bench("terminal_bench:regex-log", "terminal_bench")
    assert cli.cmd_validate(str(path), ".", "terminal_bench", True, str(tmp_path)) == 0
    data = json.loads(next(tmp_path.glob("*/meta/manifest.json")).read_text())
    assert [j["task_id"] for j in data["jobs"]] == ["terminal_bench:regex-log"]
    assert cli.cmd_validate(str(path), ".", "dea", False, str(tmp_path)) != 0


def test_45_absent_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """An importable wrapper is insufficient to run a missing framework."""
    monkeypatch.setitem(sys.modules, "dspy", None)
    assert not next(t for t in registry.discover_trainers() if t.id == "DSPyTrainer").available


@pytest.mark.parametrize("path", sorted(TASKS.glob("*/__init__.py")), ids=lambda p: p.parent.name)
def test_54_template_names(path: Path) -> None:
    """Inspect starter names without executing arbitrary candidate code."""
    import builtins

    const = {
        n.targets[0].id: n.value.value
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and isinstance(n.value, ast.Constant)
        and isinstance(n.value.value, str)
    }
    if "TEMPLATE_FUNCTION" not in const:
        return
    code = const.get("IMPORT_HEADER", "") + "\n" + const["TEMPLATE_FUNCTION"]
    table = symtable.symtable(code, str(path), "exec")
    defined = {s.get_name() for s in table.get_symbols() if s.is_assigned() or s.is_imported()}
    assert const["ENTRY_NAME"] in defined
    scopes = [table]
    while scopes:
        scope = scopes.pop()
        scopes.extend(scope.get_children())
        missing = {s.get_name() for s in scope.get_symbols() if s.is_global() and s.is_referenced()}
        assert not missing - defined - set(vars(builtins))


def test_55_routing_loader() -> None:
    """Every valid customer reaches the period routing evaluator."""
    mod = registry.load_task_module("llm4ad:optimization_vehicle_routing_period_routing", TASKS)
    cls = getattr(mod, mod.EVAL_CLASS_NAME)
    obj = cls.__new__(cls)
    obj._datasets = {"small": "1 1\n1\n5\n0 0 0 0\n1 1 1 1 [[1]]"}
    candidate = Mock(return_value={"selected_schedules": {1: [1]}, "tours": {1: [[0, 1, 0]]}})
    assert obj.evaluate(candidate) is not None
    candidate.assert_called_once()


def test_56_wheel_assets() -> None:
    """Distribution metadata must include the offline datasets and HF loader."""
    with patch("setuptools.setup") as setup:
        import runpy

        runpy.run_path(str(ROOT / "setup.py"))
    kw = setup.call_args.kwargs
    assert "benchmarks.hf_qa" in kw["packages"]
    assert "cases.json" in str(kw["package_data"]) and "hf_tasks.yaml" in str(kw["package_data"])


def test_59_60_documented_schema() -> None:
    """Examples use the real schema and installation instructions."""
    readme = (ROOT / "README.md").read_text()
    assert "gradio" in readme and "40f4596" in readme
    assert "score_best" not in (ROOT / "docs/result-analysis.md").read_text()
    for name in (
        "02_api_walkthrough",
        "05_full_benchmark",
        "06_multiobjective_convex",
        "07_multiobjective_bbeh",
        "08_multiobjective_gsm8k",
    ):
        cells = json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text())["cells"]
        assert not any("score_best" in "".join(c["source"]) for c in cells)


def test_61_alternate_knapsack_text() -> None:
    """Feed the secondary parser one instance, with no dataset loading."""
    mod = registry.load_task_module("llm4ad:optimization_multidimensional_knapsack_problem", TASKS)
    cls = getattr(mod, mod.EVAL_CLASS_NAME)
    parser = cls.__new__(cls)
    assert parser.load_data2("1 2\n4 5\n9\n1 2\n")[0]["n"] == 2


def test_62_guide_import() -> None:
    """Standalone script must bind the guide before any paid requests."""
    src = ROOT / "benchmarks/Veribench/my_processing_agents/solution_opt.py"
    assert any(
        isinstance(n, ast.ImportFrom)
        and n.module == "guide.guide"
        and any(a.name == "VeribenchGuide" for a in n.names)
        for n in ast.walk(ast.parse(src.read_text()))
    )


def test_31_wrapped_evaluation() -> None:
    """A feedback template must not cause another execution to compute the metrics."""
    from trace_bench.feedback import FeedbackTemplateGuide
    from trace_bench.hitl import FeedbackPolicy, HumanFeedbackGuide, HumanGate

    b = bbeh.build_trace_problem(n_train=2, n_val=1)
    guide = FeedbackTemplateGuide(b["guide"], "Accuracy {metric_accuracy}")
    gate = HumanGate(responder=Mock(return_value="unexpected"))
    b["guide"] = HumanFeedbackGuide(guide, gate, FeedbackPolicy("every_step"))
    with patch.object(bbeh, "_execute_pal_code", return_value=("True", 0.1, None)) as execute:
        result = runner._evaluate_bundle(b)
    assert "Accuracy " in result["feedback"] and execute.call_count == 1
    assert not gate.log.records


def test_38_compatibility_deadline(tmp_path: Path) -> None:
    """A known flag rejection may retry within the original time limit."""
    replies = [
        SimpleNamespace(returncode=2, stdout="", stderr="No such option: --task-name"),
        SimpleNamespace(returncode=0, stdout="", stderr=""),
    ]
    with (
        patch.object(harbor, "harbor_available", return_value=True),
        patch.object(harbor.time, "monotonic", side_effect=[100, 103, 105]),
        patch.object(harbor, "_run_harbor_subprocess", side_effect=replies) as invoke,
    ):
        result = harbor.run_harbor_eval(
            job_name="n",
            jobs_dir=tmp_path,
            model_name="fake",
            env_type="fake",
            task_name="t",
            dataset="fake",
            timeout_seconds=10,
        )
    assert [c.kwargs["timeout_seconds"] for c in invoke.call_args_list] == [10, 7]
    assert "--include-task-name" in result.cmd and "No such option" in result.stderr


def test_45_absent_optimize_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    """The adapter needs an actual backend even for offline proposal generation."""
    monkeypatch.setitem(sys.modules, "gepa.optimize_anything", None)
    monkeypatch.setitem(sys.modules, "opto.features.optimize_anything", None)
    assert not next(t for t in registry.discover_trainers() if t.id == "OptimizeAnythingTrainer").available


@pytest.mark.parametrize("literal", ['{"commands":[{"duration":0.1}]}', '{"answer":{}}', '{}'])
def test_terminal_prompt_preserves_json_examples(literal: str, tmp_path: Path) -> None:
    """Terminus formats the task and state once. Raw JSON in real proposals must stay literal."""
    guide = terminal.TerminalBenchGuide(eval_kwargs={"harbor_model": "local-check"})
    guide.set_trace_bench_context(mode="real", artifacts_dir=tmp_path)
    response = SimpleNamespace(status="ok", score=1.0, cmd=[], stdout="", stderr="", job_result={},
                               trial_result=None, trajectory_path=None)
    with patch.object(terminal, "run_harbor_eval", return_value=response) as invoke:
        for text in (literal, literal.replace("{", "{{").replace("}", "}}")):
            template = "{instruction} {terminal_state} " + text
            guide.get_feedback("t", template, None)
            path = Path(invoke.call_args.kwargs["agent_kwargs"]["prompt_template_path"])
            assert path.read_text().format(instruction="a", terminal_state="b") == "a b " + literal


@pytest.mark.parametrize("bad", ["{typo}", "{instruction", "bad }", "{terminal_state.__class__}"])
def test_terminal_bad_proposal_gets_feedback_without_dispatch(bad: str) -> None:
    """Give the optimizer actionable feedback before attempting an invalid Harbor rollout."""
    guide = terminal.TerminalBenchGuide(eval_kwargs={"harbor_model": "local-check"})
    guide.set_trace_bench_context(mode="real")
    with patch.object(terminal, "run_harbor_eval", side_effect=AssertionError("invalid dispatch")):
        score, feedback = guide.get_feedback("t", bad, None)
    assert score < 0 and "instruction" in feedback and "terminal_state" in feedback


def test_terminal_valid_prompt_templates_unchanged() -> None:
    """Escaped JSON, ordinary string conversions and the stock prompt already render correctly."""
    for prompt in (terminal._DEFAULT_PROMPT_TEMPLATE, "{instruction!r} {terminal_state:s}", "plain"):
        assert terminal._harbor_template(prompt) == prompt
