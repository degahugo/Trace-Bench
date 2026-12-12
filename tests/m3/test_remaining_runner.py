"""Adversarial checks for runner behavior across trainer and process boundaries."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from trace_bench import runner
from trace_bench.config import TrainerConfig
from trace_bench.matrix import expand_matrix
from trace_bench.usage import MeteredLLM, UsageLedger

from .test_review_runner import config, read


def bundle(model: Any) -> dict[str, Any]:
    """Build a minimal selection problem with a held-out split."""
    return {
        "param": model,
        "guide": lambda x, y, z: (float(y), "ok"),
        "train_dataset": {"inputs": ["train"], "infos": [1]},
        "test_dataset": {"inputs": ["test"], "infos": [1]},
    }


@pytest.mark.parametrize(
    ("mode", "requested", "expected"),
    [("stub", "real", "stub"), ("stub", "stub", "stub"), ("real", "real", "real"), ("real", "stub", "stub")],
)
def test_06_external_can_only_opt_down(mode: str, requested: str, expected: str) -> None:
    """Explicit offline training must stay offline in either direction."""
    trainer = Mock(USES_TRACE_OPTIMIZER=False, FRAMEWORK="trace")
    trainer.return_value.train.return_value = {}
    params = {"mode": requested}
    with patch.object(runner, "_resolve_algorithm", return_value=trainer):
        result = runner._train_bundle(bundle(lambda x: 1), TrainerConfig(id="Fake"), params, mode)
    assert result["status"] == "ok"
    assert trainer.return_value.train.call_args.kwargs["mode"] == expected
    assert result["resolved_trainer_kwargs"]["mode"] == expected
    assert params == {"mode": requested}


@pytest.mark.parametrize("provider", ["ollama", "custom", "gemini"])
def test_08_explicit_provider_wins_over_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    """The configured provider survives compatible endpoints and serialization."""
    for key in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "TRACE_LITELLM_MODEL", "TRACE_BENCH_MODE"):
        monkeypatch.delenv(key, raising=False)
    llm = {"provider": provider, "model": "test-model", "base_url": "http://localhost:11434/v1"}
    row = runner.BenchRunner(config(tmp_path, llm=llm)).run().results[0]
    meta = read(tmp_path / "audit" / "jobs" / row["job_id"] / "job_meta.json")
    assert row["llm_provider"] == meta["llm"]["llm_provider"] == provider
    assert row["llm_model"] == llm["model"]


@pytest.mark.parametrize(("elapsed", "left"), [(0.25, 0.75), (2, 0)])
def test_09_one_deadline_and_no_parent_load(tmp_path: Path, elapsed: float, left: float) -> None:
    """Only the child may initialize an expensive task, even on timeout."""
    bench = runner.BenchRunner(config(tmp_path))
    job = expand_matrix(bench.config)[0]
    process = Mock()
    process.is_alive.side_effect = [True, False]
    with (
        patch.object(bench, "_get_bundle", return_value=("failed", None, "unexpected")) as load,
        patch.object(runner.multiprocessing, "get_context") as ctx,
        patch.object(runner, "time") as clock,
    ):
        clock.monotonic.side_effect = [0, elapsed, elapsed + 1]
        ctx.return_value.Process.return_value = process
        payload = bench._run_job_subprocess(job, 1, str(tmp_path / "job.log"))
    load.assert_not_called()
    assert process.join.call_args_list[0].kwargs["timeout"] == left
    assert payload["status"] == "failed" and "job_timeout" in payload["feedback"]
    process.terminate.assert_called_once()


def test_09_spawn_failure_cleanup(tmp_path: Path) -> None:
    """A process start error should leave no temporary result behind."""
    bench = runner.BenchRunner(config(tmp_path))
    job = expand_matrix(bench.config)[0]
    with (
        patch.object(runner.tempfile, "tempdir", str(tmp_path)),
        patch.object(runner.multiprocessing, "get_context") as ctx,
    ):
        ctx.return_value.Process.return_value.start.side_effect = OSError("spawn failed")
        with pytest.raises(OSError, match="spawn failed"):
            bench._run_job_subprocess(job, 1, str(tmp_path / "job.log"))
    assert not list(tmp_path.glob("tb_job_*"))


def test_26_nested_clients_shared_references_and_cycles() -> None:
    """Count independent clients once and prefer cumulative over last usage."""
    client = SimpleNamespace(
        usage={"prompt_tokens": 20, "completion_tokens": 5},
        last_usage={"prompt_tokens": 4, "completion_tokens": 1},
    )
    other = SimpleNamespace(usage=SimpleNamespace(input_tokens=2, output_tokens=1))
    items = [{"llm": client}, {"llm": client}, {"llm": other}]
    items.append({"llm": items})
    assert runner._extract_token_usage(items) == {
        "prompt_tokens": 22,
        "completion_tokens": 6,
        "total_tokens": 28,
    }


def test_26_shared_ledger_separates_roles() -> None:
    """Two wrappers recording to one optimizer role must not double bill it."""
    ledger = UsageLedger()
    ledger.record("optimizer", 0.0, 12, 4)
    ledger.record("judge", 0.0, 33, 1)
    clients = [{"llm": MeteredLLM(Mock(), ledger, "optimizer")} for _ in range(2)]
    assert runner._extract_token_usage(clients)["total_tokens"] == 16


@pytest.mark.parametrize(
    "usage", [None, {}, {"prompt_tokens": -20, "completion_tokens": "broken", "total_tokens": float("inf")}]
)
def test_26_invalid_counters(usage: Any) -> None:
    """Invalid optional telemetry may not fail evaluation or reduce totals."""
    assert runner._extract_token_usage({"llm": {"usage": usage}})["total_tokens"] == 0


def test_26_default_optimizer_counts_actual_calls() -> None:
    """A real-mode client with usage on each response and no stored totals."""
    reply = {"usage": {"prompt_tokens": 5, "completion_tokens": 2}}
    client = Mock(return_value=reply, spec=[])

    def train(**kwargs: Any) -> dict[str, Any]:
        """Simulate two optimizer dispatches without a network connection."""
        for _ in range(2):
            assert kwargs["optimizer_kwargs"]["llm"]() is reply
        return {}

    with (
        patch.object(runner, "_resolve_algorithm", return_value=SimpleNamespace(USES_TRACE_OPTIMIZER=True)),
        patch.object(runner, "_make_optimizer_litellm", return_value=client),
        patch("opto.trainer.train", side_effect=train),
    ):
        result = runner._train_and_evaluate(bundle(lambda x: 1), TrainerConfig(id="Fake"), {}, "real")
    assert result["status"] == "ok" and client.call_count == 2
    assert result["total_tokens"] == 14 and result["prompt_tokens"] == 10


def test_29_snapshot_does_not_alias_restored_mutables() -> None:
    """Protect the saved state from writes both before and after restoring."""
    p = SimpleNamespace(name="p", data={"items": [1]})
    q = SimpleNamespace(name="q", data=None)
    model = SimpleNamespace(parameters=lambda: [p, q])
    state = runner._snapshot_model_state(model)
    p.data["items"].append(2)
    q.data = "changed"
    assert state["parameters"][0]["value"] == {"items": [1]}
    assert runner._apply_model_state(model, state) == 2
    assert p.data == {"items": [1]} and q.data is None
    p.data["items"].append(3)
    assert state["parameters"][0]["value"] == {"items": [1]}


@pytest.mark.parametrize("replacement", [True, False])
def test_29_external_program_winner(replacement: bool) -> None:
    """Held-out scoring must see the selected program even when compile replaced it."""
    original = Mock(return_value=1, spec=[])
    compiled = Mock(return_value=0 if replacement else 2, spec=[])
    task = bundle(original)

    def train(*args: Any) -> dict[str, Any]:
        """Mimic a trainer that returns a newly compiled program."""
        task["param"] = compiled
        return {}

    with patch.object(runner, "_train_bundle", side_effect=train):
        result = runner._train_and_evaluate(task, TrainerConfig(id="Fake"), {}, "stub")
    assert result["score_test"] == result["score_val"] == (1 if replacement else 2)
    assert task["param"] is (original if replacement else compiled)


@pytest.mark.parametrize("failure", ["lost", "renamed", "read_only"])
def test_29_refuse_incomplete_initial_restore(failure: str) -> None:
    """Losing a parameter must stop the run before the first held-out call."""
    p = SimpleNamespace(name="prompt", data=1)
    params = [p]
    model = Mock(side_effect=lambda x: p.data)
    model.parameters.return_value = params
    task = bundle(model)

    def train(*args: Any) -> dict[str, Any]:
        """Invalidate the initial snapshot during optimization."""
        p.data = 0
        if failure == "lost":
            params.clear()
        if failure == "renamed":
            p.name = "different"
        return {}

    with (
        patch.object(runner, "_train_bundle", side_effect=train),
        patch.object(runner, "_set_param_value", return_value=failure != "read_only"),
        pytest.raises(ValueError, match="restore"),
    ):
        runner._train_and_evaluate(task, TrainerConfig(id="Fake"), {}, "stub")
    assert [call.args[0] for call in model.call_args_list] == ["train", "train"]


@pytest.mark.parametrize("raise_error", [True, False])
def test_06_stub_session_scopes_agent_and_optimizer(raise_error: bool) -> None:
    """Offline sessions must avoid the default client and return the caller's model intact."""
    from trace_bench.hitl_loop import run_session

    previous, agent, optimizer = object(), object(), object()
    model = SimpleNamespace(parameters=list, llm=previous)
    task = bundle(model) | {"stub_llm": agent, "stub_optimizer_llm": optimizer}

    def check(*args: Any, **kwargs: Any) -> dict[str, Any]:
        """Inspect the clients during execution, including the exception path."""
        assert args[0].llm is agent
        if raise_error:
            raise ValueError("interrupted")
        return {"ok": True}

    with (
        patch("opto.optimizers.OptoPrimeV2") as create,
        patch("trace_bench.hitl_loop.optimize_with_human", side_effect=check),
    ):
        if raise_error:
            with pytest.raises(ValueError, match="interrupted"):
                run_session(task, {"mode": "stub"})
        else:
            assert run_session(task, {"mode": "stub"})["ok"]
        assert create.call_args.kwargs["llm"] is optimizer
    assert model.llm is previous


def test_06_preserve_offline_optimizer_injection() -> None:
    """Caller-supplied offline model clients take precedence over automatic defaults."""
    from trace_bench.hitl_loop import run_session

    supplied = object()
    task = bundle(SimpleNamespace(parameters=list))
    with patch("opto.optimizers.OptoPrimeV2") as create, patch("trace_bench.hitl_loop.optimize_with_human"):
        run_session(task, {"mode": "stub"}, optimizer_llm=supplied)
        assert create.call_args.kwargs["llm"] is supplied
        run_session(task, {"mode": "stub"})
        assert create.call_args.kwargs["llm"] is not None
        run_session(task, {"mode": "real"})
        assert create.call_args.kwargs["llm"] is None


def test_06_dspy_stub_does_not_initialize_live_lm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Even a configured provider should not initialize a live DSPy LM during a stub run."""
    import sys

    dspy = Mock()
    monkeypatch.setitem(sys.modules, "dspy", dspy)
    monkeypatch.delenv("TRACE_LITELLM_MODEL", raising=False)
    runner.BenchRunner(config(tmp_path, llm={"model": "demo"})).run()
    dspy.LM.assert_not_called()
    dspy.configure.assert_not_called()


def test_06_dspy_stub_scopes_all_scoring_and_compilation() -> None:
    """Check baseline, training, post-training, and test with an actual DSPy module."""
    dspy = pytest.importorskip("dspy")
    from dspy.utils import DummyLM

    from trace_bench.trainers.dspy_trainer import DSPyTrainer

    seen: list[tuple[str, Any]] = []

    class Program(dspy.Module):
        """Record the active backend at each evaluation."""

        def forward(self, query: str) -> int:
            """Return a known score without invoking any remote client."""
            seen.append((query, dspy.settings.lm))
            return 1

    def compile_program(**kwargs: Any) -> dict[str, str]:
        """Replace the model like a DSPy optimizer."""
        seen.append(("compile", dspy.settings.lm))
        return {"status": "ok"}

    ambient = object()
    with dspy.context(lm=ambient), patch.object(DSPyTrainer, "_train_inner", side_effect=compile_program):
        result = runner._train_and_evaluate(bundle(Program()), TrainerConfig(id="DSPyTrainer"), {}, "stub")
        assert result["status"] == "ok"
        assert dspy.settings.lm is ambient
    assert [name for name, _ in seen] == ["train", "compile", "train", "test"]
    assert all(isinstance(lm, DummyLM) for _, lm in seen)


def test_08_dspy_concurrent_compilers_restore_after_failure() -> None:
    """Each training thread gets its own LM, with no change to the caller's settings."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    dspy = pytest.importorskip("dspy")
    from trace_bench.trainers.dspy_trainer import DSPyTrainer

    previous = dspy.settings.lm
    barrier = Barrier(2, timeout=5)

    def worker(should_fail: bool) -> bool:
        """Hold both model overrides open and raise in one of them."""
        trainer = DSPyTrainer(object())
        client = object()

        def compile_program(**kwargs: Any) -> dict[str, str]:
            """Observe overlaps before returning or raising."""
            barrier.wait()
            assert dspy.settings.lm is client
            if should_fail:
                raise ValueError("compile interrupted")
            return {"status": "ok"}

        with patch.object(trainer, "_train_inner", side_effect=compile_program):
            try:
                trainer.train(guide=None, train_dataset={}, dspy_lm=client)
            except ValueError as exc:
                assert should_fail and str(exc) == "compile interrupted"
        return dspy.settings.lm is previous

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert all(pool.map(worker, [True, False]))
    assert dspy.settings.lm is previous


def test_26_unavailable_telemetry_does_not_break_a_successful_call() -> None:
    """Remote adapters can expose a usage property that raises or reports only a total."""

    class Result:
        """Represent a streaming response before usage is available."""

        @property
        def usage(self) -> None:
            """Simulate an unavailable optional counter."""
            raise RuntimeError("waiting for final chunk")

    result = Result()
    ledger = UsageLedger()
    client = MeteredLLM(Mock(side_effect=[result, {"usage": {"total_tokens": 19}}]), ledger, "optimizer")
    assert client() is result
    assert client()["usage"]["total_tokens"] == 19
    assert runner._extract_token_usage({"llm": client})["total_tokens"] == 19
    assert ledger.calls() == 2


def test_29_snapshot_preserves_parameter_index() -> None:
    """Serialized entries may be listed in a different order than model.parameters()."""
    first, second = SimpleNamespace(data=1), SimpleNamespace(data=2)
    model = SimpleNamespace(parameters=lambda: [first, second])
    state = runner._snapshot_model_state(model)
    state["parameters"].reverse()
    first.data, second.data = 0, 0
    assert runner._apply_model_state(model, state) == 2
    assert (first.data, second.data) == (1, 2)


def test_29_changed_parameter_order_cannot_cross_assign_values() -> None:
    """Reject a changed model layout before writing either named value."""
    first, second = SimpleNamespace(data=1, name="a"), SimpleNamespace(data=2, name="b")
    params = [first, second]
    model = SimpleNamespace(parameters=lambda: params)
    state = runner._snapshot_model_state(model)
    params.reverse()
    with pytest.raises(ValueError, match="restore"):
        runner._apply_model_state(model, state)
    assert (first.data, second.data) == (1, 2)


def test_26_broken_client_stats_are_optional(caplog: pytest.LogCaptureFixture) -> None:
    """Unavailable provider statistics cannot break a completed training job."""

    class Client:
        """Expose an unsupported counter on a custom client."""

        @property
        def prompt_tokens(self) -> int:
            """Raise to model a backend that does not expose billing."""
            raise RuntimeError("private billing failure")

    usage = runner._extract_token_usage([{"llm": Client()}, {"usage": {"total_tokens": 8}}])
    assert usage["total_tokens"] == 8
    assert "private billing failure" not in caplog.text


def test_29_noncopyable_state_only_blocks_unsafe_restoration() -> None:
    """A native handle in a container cannot be copied but scoring the final model still works."""
    from threading import Lock

    param = SimpleNamespace(name="state", data={"lock": Lock()})
    model = Mock(return_value=1)
    model.parameters.return_value = [param]
    with patch.object(runner, "_train_bundle", return_value={}):
        result = runner._train_and_evaluate(bundle(model), TrainerConfig(id="Fake"), {}, "stub")
    assert result["score_test"] == 1
    with pytest.raises(ValueError, match="restore"):
        runner._apply_model_state(model, result["initial_state"])


@pytest.mark.parametrize("contents", ["[]", "{", None])
def test_09_incomplete_worker_payloads(tmp_path: Path, contents: str | None) -> None:
    """Preserve diagnostics and fallback metadata when the worker dies before publishing a valid result."""
    bench = runner.BenchRunner(config(tmp_path))
    job = expand_matrix(bench.config)[0]

    def process(*, target: Any, args: tuple[Any, ...]) -> Mock:
        """Publish a malformed result or leave the output absent."""
        if contents is not None:
            Path(args[6]).write_text(contents)
        worker = Mock(exitcode=1)
        worker.is_alive.return_value = False
        return worker

    with patch.object(runner.multiprocessing, "get_context") as ctx:
        ctx.return_value.Process.side_effect = process
        payload = bench._run_job_subprocess(job, 1, str(tmp_path / "job.log"))
    assert payload["status"] == "failed" and payload["score_val"] is None
    assert "subprocess" in payload["feedback"] and "resolved_trainer_kwargs" in payload
