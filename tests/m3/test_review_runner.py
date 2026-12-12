"""Adversarial runner, artifact, configuration and comparison contracts."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

import trace_bench.runner as runner
from trace_bench import cli
from trace_bench.artifacts import init_job_dir, init_run_dir, sanitize_for_json, write_config_snapshot
from trace_bench.config import RunConfig, load_config
from trace_bench.external_run import ExternalRunWriter
from trace_bench.matrix import expand_matrix
from trace_bench.results import build_leaderboard_rows
from trace_bench.stats import paired_comparison, sign_test
from trace_bench.ui.compare import load_job_rows


def config(root: Path, **options: Any) -> RunConfig:
    """Build a cheap offline job with a predictable run directory."""
    return RunConfig.from_dict(
        dict(runs_dir=str(root), run_id="audit", tasks=["internal:numeric_param"], trainers=["NoOpTrainer"])
        | options
    )


def read(path: Path) -> dict[str, Any]:
    """Decode a persisted record."""
    return json.loads(path.read_text())


@pytest.mark.parametrize("key", ["api_key", "access_token", "Authorization", "password"])
def test_03_25_sensitive_values_and_usage(tmp_path: Path, key: str) -> None:
    """Keep usage numeric, even inside a summary, without storing credentials."""
    opts = {
        "trainer": [{key: "synthetic-canary", "api_key_env": "MODEL_KEY"}],
        "token_totals": {"total_tokens": 25},
        "max_tokens": 12,
        "tokens_in": 4,
        "token_scope": "agent",
        "secret_token": "synthetic-canary",
    }
    dest = tmp_path / "snapshot.yaml"
    write_config_snapshot(dest, opts)
    assert "synthetic-canary" not in dest.read_text() and "MODEL_KEY" in dest.read_text()
    clean = sanitize_for_json(opts)
    assert "synthetic-canary" not in json.dumps(clean)
    for k in ("token_totals", "max_tokens", "tokens_in", "token_scope"):
        assert clean[k] == opts[k]


def test_03_inline_key_rejected_before_launch(tmp_path: Path) -> None:
    """Inline credentials cannot reach variant labels or log files."""
    with pytest.raises(ValueError, match="credential|api_key") as exc:
        runner.BenchRunner(config(tmp_path, trainer_kwargs={"api_key": "synthetic-canary"})).run()
    assert "synthetic-canary" not in str(exc.value)
    assert not list(tmp_path.rglob("*.yaml"))


@pytest.mark.parametrize("bad", ["..", ".", "a/b", r"a\b", "../other"])
def test_04_path_components(tmp_path: Path, bad: str) -> None:
    """Reject ambiguous run and job IDs at the shared boundary."""
    with pytest.raises(ValueError):
        init_run_dir(str(tmp_path), bad)
    with pytest.raises(ValueError):
        init_job_dir(init_run_dir(str(tmp_path), "valid"), bad)


def test_04_symlink_destination(tmp_path: Path) -> None:
    """Refuse to follow a job symlink out of its root."""
    run = init_run_dir(str(tmp_path), "valid")
    (run.jobs_dir / "elsewhere").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        init_job_dir(run, "elsewhere")


@pytest.mark.parametrize("change", [{"llm": {"model": "b"}}, {"mode": "real"}])
def test_11_resume_identity(tmp_path: Path, change: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """An incompatible resume must leave the previous experiment intact."""
    monkeypatch.delenv("TRACE_LITELLM_MODEL", raising=False)
    runner.BenchRunner(config(tmp_path, llm={"model": "a"})).run()
    meta = tmp_path / "audit/meta"
    old = (meta / "config.snapshot.yaml").read_bytes()
    with pytest.raises(ValueError, match="incompatible|identity"):
        runner.BenchRunner(config(tmp_path, **({"llm": {"model": "a"}} | change))).run()
    assert old == (meta / "config.snapshot.yaml").read_bytes()
    assert read(meta / "manifest.json")["config_hash"]


def test_11_changed_input_and_extension(tmp_path: Path) -> None:
    """Adding a seed is safe, changing input at a stable path is not."""
    data = tmp_path / "input.csv"
    data.write_text("a")
    cfg = config(tmp_path, eval_kwargs={"input_csv": str(data)})
    runner.BenchRunner(cfg).run()
    cfg.seeds.append(42)
    runner.BenchRunner(cfg).run()
    manifest = read(tmp_path / "audit/meta/manifest.json")
    assert [j["status"] for j in manifest["jobs"]] == ["reused", "ok"]
    data.write_text("b")
    with pytest.raises(ValueError, match="incompatible|identity"):
        runner.BenchRunner(cfg).run()


@pytest.mark.parametrize("damage", ["truncated", "missing", "foreign", "evaluation", "state"])
def test_12_13_resume_requires_consistent_files(tmp_path: Path, damage: str) -> None:
    """Auto recovery checks identity and required outputs, not just status."""
    cfg = config(tmp_path)
    row = runner.BenchRunner(cfg).run().results[0]
    job = tmp_path / "audit/jobs" / row["job_id"]
    result = job / "results.json"
    if damage == "truncated":
        result.write_text("{")
    elif damage == "missing":
        result.unlink()
    elif damage == "foreign":
        result.write_text(json.dumps({**read(result), "job_id": "wrong"}))
    else:
        (job / "artifacts" / ("evaluation.json" if damage == "evaluation" else "best_state.json")).unlink()
    second = runner.BenchRunner(cfg).run()
    assert len(second.results) == 1 and second.results[0]["job_id"] == row["job_id"]
    assert read(tmp_path / "audit/meta/manifest.json")["jobs"][0]["status"] == "ok"
    assert len((job / "events.jsonl").read_text().splitlines()) == 2


def test_13_18_failed_retry(tmp_path: Path) -> None:
    """A failed retry must not leave the old winner or its state in current outputs."""
    cfg = config(tmp_path)
    runner.BenchRunner(cfg).run()
    with patch.object(runner.BenchRunner, "_run_job_inprocess", side_effect=ValueError("broken agent")):
        row = runner.BenchRunner(cfg).run(force=True).results[0]
    assert row["status"] == "failed" and "broken agent" in row["feedback"]
    root = tmp_path / "audit"
    assert not (root / "jobs" / row["job_id"] / "artifacts/best_state.json").exists()
    for name, count in (("results", 1), ("leaderboard", 0), ("aggregate", 1)):
        with (root / f"{name}.csv").open() as f:
            assert len(list(csv.DictReader(f))) == count
    runner.BenchRunner(cfg).run()
    with (root / "results.csv").open() as f:
        assert [r["status"] for r in csv.DictReader(f)] == ["ok"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"seeds": [1, 1]},
        {"seeds": [True]},
        {"seeds": "12"},
        {"seeds": []},
        {"max_workers": 0},
        {"max_workers": 1.5},
        {"job_timeout": -1},
        {"job_timeout": math.nan},
        {"job_timeout": math.inf},
        {"fail_fast": "false"},
        {"tasks": "broken"},
        {"trainers": "broken"},
        {"tags": "abc"},
        {"seed": True},
    ],
)
def test_15_23_invalid_settings(tmp_path: Path, overrides: dict[str, Any]) -> None:
    """Reject coercions which would change the experiment."""
    with pytest.raises(ValueError):
        config(tmp_path, **overrides)


def test_15_16_duplicate_aliases_and_nested_settings(tmp_path: Path) -> None:
    """Only supported locations can change job identity."""
    trainers = [{"id": "PrioritySearch", "params_variants": [{"ps_steps": 1}, {"num_steps": 1}]}]
    with pytest.raises(ValueError, match="duplicate"):
        expand_matrix(config(tmp_path, trainers=trainers))
    for k in ("optimizer_kwargs", "eval_kwargs"):
        with pytest.raises(ValueError, match=k):
            expand_matrix(config(tmp_path, trainers=[{"id": "PrioritySearch", "params": {k: {"a": 1}}}]))
    cfg = config(
        tmp_path, optimizer_kwargs={"a": 1}, trainers=[{"id": "NoOpTrainer", "optimizer_kwargs": {"b": 2}}]
    )
    assert expand_matrix(cfg)[0].trainer.optimizer_kwargs == {"a": 1, "b": 2}


def test_18_19_failed_training_skips_test(tmp_path: Path) -> None:
    """A failing adapter must never spend a held-out evaluation."""
    bundle = runner.load_task_bundle("internal:numeric_param", ".")
    bundle["test_dataset"] = bundle["train_dataset"]
    trainer = Mock(USES_TRACE_OPTIMIZER=False, FRAMEWORK=None)
    trainer.return_value.train.return_value = {"status": "failed", "error": "failed on purpose"}
    with patch.object(runner, "_resolve_algorithm", return_value=trainer):
        result = runner._train_bundle(bundle, config(tmp_path).trainers[0], {}, "stub")
    assert result["status"] == "failed"
    with (
        patch.object(runner, "load_task_bundle", return_value=bundle),
        patch.object(runner, "_train_bundle", return_value=result),
        patch.object(runner, "_score_dataset", wraps=runner._score_dataset) as score,
    ):
        row = runner.BenchRunner(config(tmp_path)).run().results[0]
    assert row["status"] == "failed" and row["score_test"] is None and score.call_count == 1


@pytest.mark.parametrize(
    "tasks,success",
    [
        ([], False),
        (["internal:non_trainable"], False),
        (["internal:non_trainable", "internal:numeric_param"], False),
        (["internal:numeric_param"], True),
    ],
)
def test_20_cli_outcome(tmp_path: Path, tasks: list[str], success: bool) -> None:
    """Batch pipelines need an actionable exit status."""
    path = tmp_path / "run.json"
    path.write_text(json.dumps(config(tmp_path, tasks=tasks).snapshot()))
    assert (cli.cmd_run(str(path), ".") == 0) is success


def test_21_failed_only_no_loader(tmp_path: Path) -> None:
    """A never-run job has no reason to initialize a task."""
    with patch.object(runner, "load_task_bundle") as loader:
        runner.BenchRunner(config(tmp_path, resume="failed")).run()
    loader.assert_not_called()
    job = read(tmp_path / "audit/meta/manifest.json")["jobs"][0]
    assert job["skip_reason"] == "not_previously_failed"


def test_22_collision(tmp_path: Path) -> None:
    """Automatic IDs must never share storage even under a frozen clock."""
    with patch.object(runner, "compute_run_id", return_value="same"):
        ids = {runner.BenchRunner(config(tmp_path, run_id=None)).run().run_id for _ in range(2)}
    assert len(ids) == 2


def test_23_yaml_errors(tmp_path: Path) -> None:
    """Report the original mapping error rather than a JSON parser failure."""
    path = tmp_path / "bad.yaml"
    path.write_text("- item")
    with pytest.raises(ValueError, match="mapping"):
        load_config(path)


@pytest.mark.parametrize("score", [None, "bad", math.nan, math.inf, True])
def test_27_invalid_scores(tmp_path: Path, score: Any) -> None:
    """Reject invalid scalars both at evaluation and when reading old results."""
    b = runner.load_task_bundle("internal:numeric_param", ".")
    b["guide"] = lambda *a: (score, "invalid")
    with patch.object(runner, "load_task_bundle", return_value=b):
        assert runner.BenchRunner(config(tmp_path)).run().results[0]["status"] == "failed"
    assert not build_leaderboard_rows([{"task_id": "t", "status": "ok", "score_val": score}])


@pytest.mark.parametrize("infos", [[], [0], [1, 2, 3]])
def test_27_split_lengths(infos: list[int]) -> None:
    """Missing and surplus references cannot be silently truncated."""
    with pytest.raises(ValueError, match="test"):
        runner._score_dataset(
            {"param": 1, "guide": lambda *a: (1, "")}, {"inputs": [1, 2], "infos": infos}, "test"
        )


@pytest.mark.parametrize(
    "a,b,chosen",
    [
        (None, 2, "final"),
        (2, None, "initial"),
        (math.nan, 0, "final"),
        (0, math.inf, "initial"),
        (0, 0, "final"),
    ],
)
def test_28_score_matches_state(a: Any, b: Any, chosen: str) -> None:
    """Choose one complete valid candidate, including on ties."""
    state, score, detail = runner._choose_best(
        {}, {"score": a}, {"score": b}, {"x": "initial"}, {"x": "final"}
    )
    assert state["x"] == detail["chosen"] == chosen
    assert score == (b if chosen == "final" else a)


def test_28_neither_valid() -> None:
    """No valid scores means no winner."""
    with pytest.raises(ValueError):
        runner._choose_best({}, {"score": None}, {"score": None}, {}, {})


def test_32_gepa_opt_in(tmp_path: Path) -> None:
    """A missing GEPA implementation cannot win under that name."""
    with patch.object(
        runner,
        "_trainer_resolution",
        return_value={
            "requested": "GEPA-Base",
            "resolved": "opto.ParetobasedPS",
            "compat_fallback": True,
        },
    ):
        row = runner.BenchRunner(config(tmp_path, trainers=["GEPA-Base"])).run().results[0]
    assert row["status"] != "ok" and row["resolved_trainer"] == "opto.ParetobasedPS"


def test_33_distinct_variants_and_ties(tmp_path: Path) -> None:
    """Guide settings survive the CSV round trip and tie breaking is stable."""
    trainers = [{"id": "NoOpTrainer", "guide_kwargs": {"a": i}} for i in [1, 2]]
    runner.BenchRunner(config(tmp_path, trainers=trainers)).run()
    for name in ("results", "aggregate", "leaderboard"):
        with (tmp_path / f"audit/{name}.csv").open() as f:
            assert len({r["variant"] for r in csv.DictReader(f)}) == 2
    rows = [{"task_id": "t", "status": "ok", "job_id": k, "score_val": 0} for k in ("a", "b")]
    assert build_leaderboard_rows(rows) == build_leaderboard_rows(rows[::-1])


def test_34_initial_metrics(tmp_path: Path) -> None:
    """Use metrics belonging to the selected state."""
    with ExternalRunWriter(tmp_path) as run:
        run.add_job(
            task_id="t",
            trainer_id="a",
            score_val=1,
            evaluation={
                "val_initial": {"metrics": {"q": 1}},
                "val_final": {"metrics": {"q": 0}},
                "selection": {"chosen": "initial"},
            },
        )
    assert load_job_rows(run.run_dir)[0]["metric:q"] == 1


def test_36_large_and_constant() -> None:
    """Large balanced sign tests and constant gains remain serializable."""
    assert sign_test(512, 512) == pytest.approx(1.0)
    assert sign_test(2000, 0) == 0
    json.dumps(paired_comparison([0, 0], [1, 1]), allow_nan=False)


def test_33_distinguish_splits_and_frameworks(tmp_path: Path) -> None:
    """Train and validation results cannot compete even with identical variant labels."""
    from trace_bench.results import aggregate_results

    rows = [
        dict(task_id="t", status="ok", job_id=str(i), score_val=i, evaluation_split=name)
        for i, name in enumerate(("train_dataset", "validate_dataset"))
    ]
    assert len(aggregate_results(rows)) == len(build_leaderboard_rows(rows)) == 2
    tasks = [dict(id="internal:numeric_param", eval_kwargs={"framework": f}) for f in ("a", "b")]
    result = runner.BenchRunner(config(tmp_path, tasks=tasks)).run()
    assert len({r["variant"] for r in result.results}) == 2


def test_34_external_inferred_selection(tmp_path: Path) -> None:
    """A writer choosing the higher initial score should expose its metrics too."""
    with ExternalRunWriter(tmp_path) as run:
        run.add_job(
            task_id="t",
            trainer_id="a",
            score_val_initial=1,
            score_val_final=0,
            evaluation={"val_initial": {"metrics": {"q": 1}}, "val_final": {"metrics": {"q": 0}}},
        )
    assert load_job_rows(run.run_dir)[0]["metric:q"] == 1


@pytest.mark.parametrize("name", ["events.jsonl", "stdout.log"])
def test_04_reject_linked_logs(tmp_path: Path, name: str) -> None:
    """Pre-existing per-job append destinations cannot redirect a writer."""
    run = init_run_dir(str(tmp_path), "run")
    job = init_job_dir(run, "job")
    (job.job_dir / name).symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError):
        init_job_dir(run, "job")


def test_03_env_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Authentication headers and cookies in allowlisted environments are still private."""
    from trace_bench.artifacts import write_env_json

    monkeypatch.setenv("TRACE_AUTHORIZATION", "synthetic-canary")
    monkeypatch.setenv("TRACE_COOKIE", "synthetic-canary")
    write_env_json(tmp_path / "env.json")
    assert "synthetic-canary" not in (tmp_path / "env.json").read_text()


def test_27_failed_external_score(tmp_path: Path) -> None:
    """Invalid imported scores may be saved for diagnostics but never count as a success."""
    with ExternalRunWriter(tmp_path) as run:
        run.add_job(task_id="t", trainer_id="a", score_val=math.inf)
    assert read(run.run_dir / "summary.json")["counts"]["failed"] == 1


def test_27_52_missing_weighted_metric(tmp_path: Path) -> None:
    """A missing objective must not silently change a weighted experiment into a scalar run."""
    task = {
        "id": "internal:multiobjective_convex",
        "eval_kwargs": {"objective_mode": "weighted", "objective_weights": {"unknown_metric": 1}},
    }
    row = runner.BenchRunner(config(tmp_path, tasks=[task])).run().results[0]
    assert row["status"] == "failed" and "metric" in row["feedback"].lower()


@pytest.mark.parametrize(
    "bad", [{"reuse": "false"}, {"policy": "other"}, {"calls_per_step": 0}, {"match": 12}]
)
def test_43_invalid_replay_options(tmp_path: Path, bad: dict) -> None:
    """Invalid replay settings should fail before dispatch or loading any dataset."""
    trainer = {"id": "NoOpTrainer", "params": {"human_feedback": {"replay": "data.jsonl", **bad}}}
    errors: list[str] = []
    cli._validate_trainer_params(config(tmp_path, trainers=[trainer]).trainers[0], errors)
    assert errors and "human_feedback" in errors[0]


def test_19_failure_in_native_trainer(tmp_path: Path) -> None:
    """Actual return statuses from the OpenTrace path and external path are both honored."""
    from opto import trainer

    bundle = runner.load_task_bundle("internal:numeric_param", ".")
    cfg = config(tmp_path, trainers=["PrioritySearch"])
    with patch.object(trainer, "train", return_value={"status": "failed", "error": "no update"}):
        result = runner._train_bundle(bundle, cfg.trainers[0], {}, "stub")
    assert result["status"] == "failed" and result["error"] == "no update"


@pytest.mark.parametrize(
    "text",
    [
        "a: [1, } # synthetic-canary",
        "tasks: [{api_key: synthetic-canary}]",
        "trainers: [{token: synthetic-canary}]",
    ],
)
def test_03_23_bad_config_cannot_echo_secrets(tmp_path: Path, text: str) -> None:
    """Even invalid input must avoid reflecting raw YAML and option values in errors."""
    file = tmp_path / "cfg.yaml"
    file.write_text(text)
    with pytest.raises(ValueError) as error:
        load_config(file)
    assert "synthetic-canary" not in str(error.value)


def test_11_resume_changed_replay(tmp_path: Path) -> None:
    """The replay file contents contribute to job provenance, even at a stable path."""
    file = tmp_path / "human.jsonl"
    file.write_text("")
    cfg = config(tmp_path, trainer_kwargs={"human_feedback": {"replay": str(file)}})
    runner.BenchRunner(cfg).run()
    file.write_text(json.dumps({"kind": "feedback", "status": "answered", "final": "changed"}) + "\n")
    with pytest.raises(ValueError, match="identity"):
        runner.BenchRunner(cfg).run()


def test_18_21_fail_fast_no_load(tmp_path: Path) -> None:
    """A later job should have no side effects when the first job stops the run."""
    cfg = config(tmp_path, tasks=["internal:numeric_param", "internal:code_param"], fail_fast=True)
    with patch.object(runner, "load_task_bundle", side_effect=ValueError("broken model")) as loader:
        result = runner.BenchRunner(cfg).run()
    assert loader.call_count == len(result.results) == 1
    assert result.outcome()[1] == 1
    jobs = read(tmp_path / "audit/meta/manifest.json")["jobs"]
    assert jobs[1]["skip_reason"] == "fail_fast_stopped"
