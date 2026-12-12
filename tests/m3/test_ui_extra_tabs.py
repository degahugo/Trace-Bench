"""Extra-tab plugin API of the Gradio UI (register_ui_tab / build_ui)."""
from __future__ import annotations

from pathlib import Path

import pytest

import trace_bench.ui.app as app_mod
from trace_bench.ui import build_ui, register_ui_tab, registered_ui_tabs, unregister_ui_tab

gr = pytest.importorskip("gradio")


def _tab_labels(demo) -> list:
    cfg = demo.config
    return [
        c.get("props", {}).get("label")
        for c in cfg.get("components", [])
        if c.get("type") in {"tabitem", "tab"}
    ]


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    monkeypatch.setattr(app_mod, "_EXTRA_TABS", app_mod.OrderedDict())
    monkeypatch.setattr(app_mod, "_entry_point_tabs", lambda: [])
    yield


def test_register_decorator_and_direct_call():
    @register_ui_tab("A")
    def build_a(gr, ctx):
        gr.Markdown("a")

    register_ui_tab("B", lambda gr: gr.Markdown("b"))
    assert [t for t, _ in registered_ui_tabs()] == ["A", "B"]
    # Re-registering replaces (re-running a notebook cell is safe).
    register_ui_tab("A", lambda gr: gr.Markdown("a2"))
    assert [t for t, _ in registered_ui_tabs()] == ["A", "B"]
    assert unregister_ui_tab("A") is True
    assert unregister_ui_tab("A") is False


@pytest.mark.parametrize("bad", ["", "   ", None, 3])
def test_register_rejects_bad_title(bad):
    with pytest.raises(ValueError):
        register_ui_tab(bad, lambda gr: None)


def test_register_rejects_non_callable():
    with pytest.raises(TypeError):
        register_ui_tab("X", "not callable")


def test_build_ui_adds_tabs_after_builtins(tmp_path):
    seen = {}

    def two_args(gr, ctx):
        seen["ctx"] = ctx
        gr.Markdown("two")

    def one_arg(gr):  # signature used by the student patch (G1)
        gr.Markdown("one")

    register_ui_tab("Registered", two_args)
    demo = build_ui(str(tmp_path), tasks_root=str(tmp_path), extra_tabs=[("Passed", one_arg)])
    labels = _tab_labels(demo)
    assert labels[:4] == ["Launch Run", "Browse Runs", "Job Inspector", "Compare"]
    assert labels[4:] == ["Optimisation setup", "Human review", "Registered", "Passed"]
    assert seen["ctx"].runs_dir == str(tmp_path)
    assert seen["ctx"].tasks_root == str(tmp_path)
    assert demo.trace_bench_failed_tabs == []


def test_failing_builder_is_isolated(tmp_path):
    def boom(gr, ctx):
        gr.Markdown("partial")
        raise RuntimeError("kaboom")

    demo = build_ui(str(tmp_path), extra_tabs=[("Broken", boom), ("Fine", lambda gr: gr.Markdown("ok"))])
    assert demo is not None
    assert _tab_labels(demo)[-2:] == ["Broken", "Fine"]
    assert demo.trace_bench_failed_tabs == ["Broken"]


def test_entry_point_tabs_are_included_and_overridable(monkeypatch, tmp_path):
    monkeypatch.setattr(app_mod, "_entry_point_tabs", lambda: [("FromEP", lambda gr: gr.Markdown("ep"))])
    demo = build_ui(str(tmp_path))
    assert "FromEP" in _tab_labels(demo)
    demo2 = build_ui(str(tmp_path), include_registered_tabs=False)
    assert "FromEP" not in _tab_labels(demo2)


def test_real_entry_point_lookup_never_raises():
    # Uses the real importlib.metadata lookup (no monkeypatch).
    tabs = app_mod.__dict__["_resolve_extra_tabs"]
    assert isinstance(app_mod.UI_TABS_ENTRY_POINT_GROUP, str)
    assert isinstance(tabs([], include_registered=False), list)


def test_build_ui_without_gradio_returns_none(monkeypatch):
    monkeypatch.setattr(app_mod, "_import_gradio", lambda: None)
    assert build_ui("runs") is None
    assert app_mod.launch_ui("runs") == 1


@pytest.mark.parametrize("discovery", [True, False])
def test_standard_tabs_are_lazy(tmp_path: Path, discovery: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """No registration, inference or task loading is required to build the standard application."""
    from unittest.mock import Mock

    load = Mock(side_effect=AssertionError("Premature dataset load"))
    monkeypatch.setattr("trace_bench.registry.load_task_bundle", load)
    demo = build_ui(str(tmp_path), include_registered_tabs=discovery)
    assert _tab_labels(demo) == ["Launch Run", "Browse Runs", "Job Inspector", "Compare",
                                 "Optimisation setup", "Human review"]
    assert demo.trace_bench_failed_tabs == []
    load.assert_not_called()
    # Gradio duplicates a tab in the browser when a hidden state is a direct sibling of tab items.
    kinds = {c["id"]: c["type"] for c in demo.config["components"]}
    layout = next(item for item in demo.config["layout"]["children"] if kinds[item["id"]] == "tabs")
    assert all(kinds[child["id"]] in {"tabitem", "tab"} for child in layout["children"])
    buttons = [c["props"]["value"] for c in demo.config["components"] if c["type"] == "button"]
    assert {"Load targets", "Apply targets to draft", "Start session", "Cancel session"} <= set(buttons)
