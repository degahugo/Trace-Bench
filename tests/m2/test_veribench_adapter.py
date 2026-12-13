"""VeriBench module discovery, matrix expansion and offline dataset fallback."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from trace_bench import veribench_adapter as adapter
from trace_bench._paths import DEFAULT_TASKS_ROOT
from trace_bench.config import TaskConfig
from trace_bench.registry import expand_special_tasks, load_task_bundle


def _agent_modules() -> list[str]:
    """Find imports that could shadow a temporary VeriBench checkout."""
    return [name for name in sys.modules if name.split(".", 1)[0] == "my_processing_agents"]


@pytest.fixture(autouse=True)
def isolated_adapter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Keep local checkouts, imported agents and cached dataset rows isolated per test."""
    root = tmp_path / "Veribench"
    monkeypatch.setenv("TRACE_BENCH_VERIBENCH_ROOT", str(root))
    monkeypatch.delenv("TRACE_BENCH_VERIBENCH_ENTRYPOINT", raising=False)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if not (Path(p) / "my_processing_agents").is_dir()])
    for name in _agent_modules():
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(adapter, "_DATASET_CACHE", None)
    monkeypatch.setattr(adapter, "_NAME_INDEX", None)
    try:
        yield root
    finally:
        for name in _agent_modules():
            sys.modules.pop(name)


def _write_entrypoint(root: Path, source: str) -> None:
    """Expose the supplied provider through the default module path."""
    pkg = root / "my_processing_agents"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "optimize_veribench_agent.py").write_text(source, encoding="utf-8")


_BUILDER = """
def build_trace_problem(task_name: str = "", **kwargs: object) -> dict:
    '''Identify the requested task in a minimal loadable bundle.'''
    return {
        'param': object(),
        'guide': object(),
        'train_dataset': {'inputs': [None], 'infos': [task_name]},
        'optimizer_kwargs': {'objective': 'solve task', 'memory_size': 5},
        'metadata': {'task': task_name},
    }
"""


def test_veribench_adapter_discovers_tasks(isolated_adapter: Path) -> None:
    _write_entrypoint(
        isolated_adapter,
        "def list_tasks() -> list[str]:\n    return ['lean_intro', 'lean_structures', 'lean_intro']\n",
    )
    assert adapter.discover_task_names() == ["lean_intro", "lean_structures"]


def test_expand_veribench_all_into_discovered_tasks(isolated_adapter: Path) -> None:
    _write_entrypoint(isolated_adapter, "TASK_LIST = ['task_alpha', 'task_beta']\n" + _BUILDER)
    tasks = [
        TaskConfig(id="veribench:all", eval_kwargs={"timeout_seconds": 7}),
        TaskConfig(id="internal:numeric_param", eval_kwargs={}),
    ]
    expanded = expand_special_tasks(tasks, DEFAULT_TASKS_ROOT)
    assert {task.id for task in expanded} == {
        "veribench:task_alpha",
        "veribench:task_beta",
        "internal:numeric_param",
    }
    for task in expanded:
        if task.id.startswith("veribench:"):
            assert task.eval_kwargs == {"timeout_seconds": 7}


def test_expand_veribench_all_falls_back_to_placeholder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        adapter, "_discover_from_dataset", Mock(side_effect=NotImplementedError("no dataset"))
    )
    expanded = expand_special_tasks([TaskConfig(id="veribench:all")], DEFAULT_TASKS_ROOT)
    assert [task.id for task in expanded] == ["veribench:smoke_placeholder"]


def test_veribench_load_task_bundle_via_adapter(isolated_adapter: Path) -> None:
    _write_entrypoint(
        isolated_adapter, "def list_tasks() -> list[str]:\n    return ['logic_task']\n" + _BUILDER
    )
    bundle = load_task_bundle("veribench:logic_task", DEFAULT_TASKS_ROOT)
    assert {"param", "guide", "train_dataset", "optimizer_kwargs", "metadata"} <= bundle.keys()
    assert bundle["metadata"]["task"] == "logic_task"


def test_veribench_placeholder_still_skips() -> None:
    with pytest.raises(NotImplementedError):
        load_task_bundle("veribench:smoke_placeholder", DEFAULT_TASKS_ROOT)


@pytest.fixture
def dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the real name index with a small local dataset."""
    rows = [
        {
            "filename": f"{name}.py",
            "category": "cs_set",
            "code": f"def {name}(arr): pass",
            "user_query": f"Translate {name} to Lean 4",
            "system_prompt": "You are a Lean 4 expert.",
        }
        for name in ("binary_search", "bubble_sort", "insertion_sort")
    ]
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=Mock(return_value=rows)))


def test_task_name_from_row_uses_filename() -> None:
    assert adapter._task_name_from_row({"filename": "binary_search.py"}, 0) == "binary_search"


def test_task_name_from_row_fallback_to_index() -> None:
    assert adapter._task_name_from_row({"filename": None}, 7) == "task_7"


@pytest.mark.usefixtures("dataset")
def test_discover_from_dataset_returns_names() -> None:
    assert adapter._discover_from_dataset() == ["binary_search", "bubble_sort", "insertion_sort"]


@pytest.mark.usefixtures("dataset")
def test_discover_task_names_falls_back_to_dataset() -> None:
    assert adapter.discover_task_names() == ["binary_search", "bubble_sort", "insertion_sort"]


@pytest.mark.usefixtures("dataset")
def test_find_task_row_by_name() -> None:
    row = adapter._find_task_row("bubble_sort")
    assert row["filename"] == "bubble_sort.py"
    assert "code" in row


@pytest.mark.usefixtures("dataset")
def test_find_task_row_by_index() -> None:
    assert adapter._find_task_row("task_1")["filename"] == "bubble_sort.py"


@pytest.mark.usefixtures("dataset")
def test_find_task_row_unknown_raises() -> None:
    with pytest.raises(NotImplementedError, match="not found"):
        adapter._find_task_row("nonexistent_task")


@pytest.mark.usefixtures("dataset")
def test_build_bundle_from_dataset() -> None:
    """Require explicit heuristic scoring when no Lean entry point is available."""
    pytest.importorskip("opto", reason="opto (OpenTrace) required for bundle building")
    with pytest.raises(NotImplementedError, match="heuristic"):
        adapter.build_bundle("binary_search")
    bundle = adapter.build_bundle("binary_search", {"allow_heuristic": True})
    required = {"param", "guide", "train_dataset", "optimizer_kwargs", "metadata"}
    assert required.issubset(bundle.keys())
    assert bundle["metadata"]["benchmark"] == "veribench"
    assert bundle["metadata"]["task_name"] == "binary_search"
    assert "inputs" in bundle["train_dataset"]
    assert "infos" in bundle["train_dataset"]
    assert bundle["train_dataset"]["inputs"]
    assert bundle["train_dataset"]["infos"]
