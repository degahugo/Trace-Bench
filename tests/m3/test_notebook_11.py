"""notebooks/11_information_retrieval_with_HITL.ipynb runs end to end offline (stub mode, scripted reviewer).

Skips when the RAG corpus is not available offline (set TRACE_BENCH_RAG_DATA) or nbclient is missing.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO_ROOT / "notebooks" / "11_information_retrieval_with_HITL.ipynb"


@pytest.mark.parametrize("compact", [False, True])
def test_notebook_11_runs_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compact: bool) -> None:
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    from trace_bench.examples.rag_research_team.corpus import load_corpus

    try:
        load_corpus(download=False)
    except FileNotFoundError:
        pytest.skip("RAG corpus not available offline (set TRACE_BENCH_RAG_DATA)")
    monkeypatch.setenv("TB_COMPACT_FINISH", "1" if compact else "0")
    for key, value in {"TB_MODE": "stub", "TB_HUMAN": "scripted", "TB_LAUNCH_UI": "0", "TB_MAKE_VIDEO": "0",
                       "TB_RUNS_DIR": str(tmp_path / "runs"), "GRADIO_ANALYTICS_ENABLED": "False"}.items():
        monkeypatch.setenv(key, value)
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbclient.NotebookClient(nb, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()
    res = json.loads((tmp_path / "runs" / "results.json").read_text())
    assert res["mode"] == "stub" and res["splits"] == {"train": 6, "validate": 6, "test": 6}
    assert res["benchmark"]["jobs"] == (2 if compact else 12) and len(res["test"]["per_case"]) == 6
    assert all(row["n"] == (1 if compact or row["trainer"] == "PrioritySearch" else 3) for row in res["benchmark"]["summary"])
    assert res["compact_finish"] == compact
    if compact:
        assert set(res["test"]["mean"]) == {"baseline", res["frozen"]["name"]}
        assert all("val" not in row for row in res["trace_strategy"])
    assert res["sessions"]["human"]["decisions"]["requests"] > 0
    assert res["sessions"]["auto"]["decisions"]["requests"] == 0
    for name in ("slide1_sessions.png", "slide2_benchmark.png", "slide3_test.png"):
        assert (tmp_path / "runs" / "figures" / name).stat().st_size > 10_000


def test_j7_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The student entry point and the slides agree and the rehearsal never needs a credential."""
    import runpy
    from xml.etree import ElementTree
    from zipfile import ZipFile

    cells = json.loads(NOTEBOOK.read_text())["cells"]
    source = ["".join(c["source"]) for c in cells]
    assert "J7" in source[0] and "§11" in source[0]
    assert "build_ui(workshop=workshop)" in source[38] and "student_ui(" not in source[38]
    assert "360" in source[35] and "295" in source[35] and "H₀" in source[35]
    with ZipFile(REPO_ROOT / "docs" / "devoir-2-j7.pptx") as deck:
        for i in (1, 2):
            xml = ElementTree.fromstring(deck.read(f"ppt/slides/slide{i}.xml"))
            slide = " ".join(xml.itertext())
            assert "360" in slide and "30" in slide and "24" in slide
            assert "80 appels" not in slide and "≤ 5 appels" not in slide
    monkeypatch.setenv("TB_STUDENT_UI", "0")
    monkeypatch.setenv("TB_RUNS_DIR", str(tmp_path / "instructor"))
    monkeypatch.delenv("TB_MODE", raising=False)
    monkeypatch.setenv("TRACE_LITELLM_MODEL", "fake")
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused")
    monkeypatch.chdir(REPO_ROOT)
    script = tmp_path / "rehearsal.py"
    script.write_text("\n".join(source[i] for i in (2, 3, 36, 38)))
    scope = runpy.run_path(str(script))
    assert scope["MODE"] == "stub" and "workshop" not in scope
