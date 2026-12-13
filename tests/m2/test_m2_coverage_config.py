"""Check the task inventory and suite coverage of the M2 configurations."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from trace_bench._paths import REPO_ROOT
from trace_bench.config import load_config
from trace_bench.runner import BenchRunner
from trace_bench.veribench_adapter import _clear_caches


@pytest.fixture
def coverage_tasks() -> list[str]:
    """Read the explicit task IDs before any suite expansion."""
    config = yaml.safe_load((REPO_ROOT / "configs/m2_coverage.yaml").read_text(encoding="utf-8"))
    return [task["id"] for task in config["tasks"]]


def test_m2_coverage_config_includes_tsp_gls_2o(coverage_tasks: list[str]) -> None:
    assert "llm4ad:optimization/tsp_gls_2O" in coverage_tasks


def test_m2_coverage_config_task_count(coverage_tasks: list[str]) -> None:
    assert len(coverage_tasks) == 29


@pytest.mark.parametrize(
    "filename, expected",
    [
        ("m2_crossbench_smoke.yaml", {"internal", "trace_examples", "llm4ad", "veribench"}),
        ("m2_veribench_smoke.yaml", {"internal", "trace_examples", "veribench"}),
    ],
)
def test_smoke_config_suites(
    filename: str, expected: set[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that the matrix includes each suite even if optional datasets are unavailable."""
    monkeypatch.chdir(REPO_ROOT)
    _clear_caches()
    cfg = load_config(REPO_ROOT / "configs" / filename)
    cfg.runs_dir = str(tmp_path / "runs")
    assert expected <= {row.get("suite") for row in BenchRunner(cfg).run().results}
