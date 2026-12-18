"""J7 · l'onglet Trial modifie et réinitialise l'instruction transmise à l'optimiseur."""

import json
from pathlib import Path

import pytest

from trace_bench.student_lab import StudentLab
from tests.m3.test_student_lab import CUSTOM, _baselines, _documents


def test_trial_objective_editor(tmp_path: Path) -> None:
    gr = pytest.importorskip("gradio")
    from trace_bench.ui.student_tab import student_ui

    lab = StudentLab(tmp_path / "pair", j7=True, dea_csv=_documents(tmp_path))
    _baselines(lab)
    ui = {f.fn.__name__: f.fn for f in student_ui(lab).fns.values() if hasattr(f.fn, "__name__")}
    default = lab.default_objective(CUSTOM)
    policies = ("never", "never", 1, 2, 0.0, 0.5, 3, 0.02)

    def launch(parent: int, hypothesis: str, text: str) -> dict:
        return ui["launch"](CUSTOM, "single_llm", parent, "feedback search", hypothesis, ["memory"], "native",
                            1, "sequential", 1, *policies, text)

    # 1. Défaut : la baseline affiche l'instruction d'origine.
    assert ui["show_objective"](CUSTOM, 1)[0] == default
    # 2. Modification : le texte modifié est enregistré et envoyé à l'optimiseur.
    mine = "Keep every figure and date of the sources. Cite each source."
    row = launch(1, "Figures matter", mine)
    assert row["objective"] == mine and mine in json.dumps(lab.requests(row["id"]), ensure_ascii=False)
    # 3. Héritage : l'enfant reçoit l'instruction de son parent si on n'y touche pas.
    assert ui["show_objective"](CUSTOM, row["id"])[0] == mine
    assert launch(row["id"], "Same rule", mine)["objective"] == mine
    # 4. Entrée invalide : un texte vide est refusé.
    with pytest.raises(gr.Error, match="objective"):
        launch(row["id"], "Empty", "   ")
    # 5. Réinitialisation : retour à l'instruction d'origine.
    text, note = ui["reset"](CUSTOM)
    assert text == default and "reset" in note
    assert launch(row["id"], "Back to default", text)["objective"] == default