"""Pair-scoped student UI. Only metered actions are exposed by this app."""

from __future__ import annotations

import json
from functools import lru_cache
from graphlib import TopologicalSorter
from html import escape
from typing import Any

from trace_bench.architectures import applicable_architectures
from trace_bench.hitl import DecisionLog, FeedbackPolicy, HumanGate, SelectionPolicy
from trace_bench.hitl_loop import param_values
from trace_bench.student_lab import BATCHES, METHODS, TRACES, StudentLab, compare_cases
from trace_bench.ui.compare import case_table, comparison_label
from trace_bench.ui.human_tab import gate_tab_builder
from trace_bench.usage import BudgetExceeded


@lru_cache(maxsize=64)
def _diagram(serialized: str) -> str:
    """Draw an accessible, layered SVG from the transmitted adjacency list."""

    graph = json.loads(serialized)
    if not graph:
        return "<p>Trace off · no graph sent.</p>"
    diagrams = []
    for source, nodes in graph.items():
        if source == "native":
            edges = [(key, key, value["parents"]) for key, value in nodes.items()]
        elif source == "otel":
            edges = [(v["id"], v["name"], list(v["inputs"].values())) for v in nodes]
        else:
            edges = [(v["id"], v["name"], [v["parent_id"]] if v["parent_id"] else []) for v in nodes]
        labels = {key: label for key, label, _ in edges}
        parents = {key: [p for p in dependencies if p in labels] for key, _, dependencies in edges}
        positions = {}
        counts = {}
        for node in TopologicalSorter(parents).static_order():
            depth = max((positions[p][0] for p in parents[node]), default=-1) + 1
            positions[node] = depth, counts.get(depth, 0)
            counts[depth] = counts.get(depth, 0) + 1
        width, height = 220 * len(counts), 48 * max(counts.values(), default=1)
        lines, boxes = [], []
        for key, (depth, index) in positions.items():
            x, y = 220 * depth, 48 * index
            for parent in parents[key]:
                px, py = positions[parent]
                lines.append(f'<path d="M{220*px+182},{48*py+19} L{x},{y+19}" stroke="#597794"/>')
            label = escape(labels[key])
            boxes.append(
                f'<g><title>{label}</title><rect x="{x}" y="{y+2}" width="182" height="34" '
                f'rx="4" fill="#e1eff8"/><text x="{x+6}" y="{y+24}" font-size="12" '
                f'fill="#102533">{escape(labels[key][:24])}</text></g>'
            )
        diagrams.append(
            f'<figure><figcaption>{escape(source)} · left to right</figcaption><div style="overflow:auto">'
            f'<svg role="img" aria-label="{escape(source)} graph" width="{width}" height="{height}">'
            + "".join(lines + boxes)
            + "</svg></div></figure>"
        )
    return "".join(diagrams)


def student_ui(lab: StudentLab) -> Any:
    """Keep the original notebook entry point for the metered workshop profile."""
    from trace_bench.ui import build_ui

    return build_ui(workshop=lab)


def build_workshop_tabs(gr: Any, lab: StudentLab, app: Any) -> None:
    """Build the three assignment tabs with one live budget and a pair-specific review gate."""
    gate = HumanGate(log=DecisionLog(lab.directory / "human_decisions.jsonl"))
    train_cases = []
    if lab.j7:
        train_cases = [info[0]["task_id"] for info in lab.bundle(lab.tasks[0])["train_dataset"]["infos"]]

    def balance() -> str:
        """Show the two quotas and the protected part of the RAG quota."""
        amounts = lab.balance()
        return "　·　".join(
            f"**{'AGENT' if role == 'rag' else role.upper()}** {v['remaining']} / {v['total']} left ({v['used']} used)"
            for role, v in amounts.items()
        )

    def completed(task: str) -> list[dict]:
        """List eligible parents in chronological order."""
        return [
            r for r in lab.trials() if r["task"] == task and r["kind"] == "trial" and r["status"] == "complete"
        ]

    def parents(task: str, selected: int | None = None) -> Any:
        """Keep the active branch after a launch, even when another branch scores higher."""
        rows = completed(task)
        best = max(rows, key=lambda r: r["score"]) if rows else None
        if selected not in {r["id"] for r in rows}:
            selected = rows[-1]["id"] if rows and lab.j7 else best["id"] if best else None
        return gr.Dropdown(
            choices=[(f"#{r['id']} {r['architecture']} · {r['score']:.3f}", r["id"]) for r in rows],
            value=selected,
        )

    def arches(task: str, parent: int | None) -> Any:
        """Restore the parent architecture and offer compatible designs for a fork."""
        rows = completed(task)
        prior = next((r for r in rows if r["id"] == parent), None)
        current = prior["architecture"] if prior else "single_llm"
        choices = [current]
        if prior:
            verdicts = applicable_architectures(lab.bundle(task))
            choices = [k for k, v in verdicts.items() if v.ok and (k != "native" or not task.startswith("dea:"))]
        return gr.Dropdown(
            choices=choices, value=current, interactive=bool(prior and (not lab.j7 or prior["parent"] is None))
        )

    def targets(task: str, arch: str, parent: int | None) -> Any:
        """Offer state actually available on the selected agent."""
        model = lab.bundle(task, arch)["param"]
        names = list(param_values([p for p in model.parameters() if p.trainable]))
        prior = next((r for r in completed(task) if r["id"] == parent), {})
        if prior.get("transferred"):
            return gr.CheckboxGroup(choices=names, value=names[:1], info="Memory stays active and frozen.")
        return gr.CheckboxGroup(choices=[*names, "memory"], value=["memory"] if lab.j7 else names)

    def download() -> str:
        """Gradio File expects a string path even when the Python API returns Path."""
        return str(lab.export())

    def saved_state(task: str, parent: int | None) -> tuple[dict, str]:
        """Show the actual saved state used by final submission and its reserved cost."""
        prior = next((r for r in completed(task) if r["id"] == parent), None)
        if not prior:
            return {}, "Evaluate the single LLM first."
        details = {k: prior[k] for k in ("id", "architecture", "state", "objective", "transferred") if k in prior}
        try:
            plan = lab.final_plan(task, parent)
        except ValueError as exc:
            return details, str(exc)
        return details, (
            f"Saved #{parent} vs reference #{plan['baseline_id']} · up to {plan['calls']} test calls. "
            "Pending form edits are excluded. This freezes the whole workshop."
        )

    def preview(
        task: str, arch: str, method: str, batch: int, candidates: int, parent: int | None, sampling: str
    ) -> str:
        """Explain headroom before the launch button is used."""
        try:
            maximum = lab.estimate(task, arch, method, batch, candidates)
            cases = ""
            if lab.j7 and method != "evaluate":
                plan = lab.training_plan(task, parent, batch, sampling)
                cases = " · Training on " + ", ".join(escape(train_cases[i]) for i in plan["indices"])
        except ValueError as exc:
            return str(exc)
        funds = lab.balance()
        return (
            "　·　".join(
                f"{'AGENT' if r == 'rag' else 'OPTIMIZER'} ≤ {n} ({funds[r]['remaining']} left)"
                for r, n in maximum.items()
            )
            + cases
        )

    def paired(trial: int, reference: int | None) -> str:
        """Compare any two validation trials or show the immutable paired test."""
        rows = {r["id"]: r for r in lab.trials() if r["status"] == "complete"}
        current = rows.get(trial)
        if not current:
            raise ValueError("Choose a completed trial.")
        if reference in (None, 0):
            result = current.get("comparison")
            if not result:
                raise ValueError("Choose a validation reference for this baseline.")
            reference = result["reference"]
        else:
            old = rows.get(reference)
            if reference == trial:
                raise ValueError("Choose two different validation trials.")
            if not old or old["task"] != current["task"] or current["kind"] != "trial" or old["kind"] != "trial":
                raise ValueError("Use two validation trials for the same dataset or leave the reference blank.")
            result = compare_cases(old["scores"], current["scores"])
        split = "Validation" if current["kind"] == "trial" else "Frozen test"
        return case_table(current["task"], result, f"#{trial} vs #{reference} · {split}")

    def inspect_trials() -> tuple[str, list, str]:
        """Refresh ancestry and the exact optimizer-bound graph, including pending steps."""
        history = lab.trials()
        table = [
            [
                r["id"],
                r["parent"],
                r["task"],
                r["architecture"],
                r["hypothesis"],
                r.get("score"),
                r["status"],
                ", ".join(f"{n} {'agent' if k == 'rag' else k}" for k, n in r.get("actual", {}).items()),
                r.get("validation_from"),
                r.get("comparison", {}).get("gain"),
            ]
            for r in history
        ]
        requests = [
            {
                "step": r["id"],
                "input_bytes": len(json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode()),
                "messages": [*msg[:-1], {**msg[-1], "content": json.loads(msg[-1]["content"])}],
            }
            for r in history
            for msg in lab.requests(r["id"])
        ]
        pictures = []
        for i, request in enumerate(requests, 1):
            observations = request["messages"][-1]["content"]["observations"]
            for sample in observations:
                pictures.append(
                    f"<details open><summary>Trial {request['step']} · request {i} · "
                    f"{escape(str(sample['case']))}</summary>{_diagram(json.dumps(sample['graph']))}</details>"
                )
        body = []
        for values in table:
            cells = [f"{v:.5f}" if isinstance(v, float) else "—" if v is None else escape(str(v)) for v in values]
            body.append("<tr><td>" + "</td><td>".join(cells) + "</td></tr>")
        headers = ["Trial", "Parent", "Task", "Agent", "Hypothesis", "Score", "Status", "Calls", "Reused", "Gain"]
        html = (
            '<div style="overflow:auto;max-height:360px"><table><thead><tr><th>'
            + "</th><th>".join(headers)
            + "</th></tr></thead><tbody>"
            + "".join(body)
            + "</tbody></table></div>"
        )
        return html, requests, "".join(pictures)

    with app:
        banner = gr.Markdown(balance, elem_id="pair-budget")
        timer = gr.Timer(2)
        timer.tick(balance, outputs=banner, queue=False)
        with gr.Tab("Trial"):
            task = gr.Dropdown(
                list(lab.tasks),
                value=lab.tasks[0] if lab.j7 else "dea:demo",
                interactive=not lab.j7,
                label="Task / dataset",
            )
            parent = gr.Dropdown(
                label="Parent · saved trial" if lab.j7 else "Parent · best validation trial selected on load"
            )
            if lab.j7:
                gr.Markdown(
                    f"**J7 · {lab.mode}** · Quality − {lab.call_penalty:g} × calls per document. "
                    "Use S₀ for clean baselines. Unchecking memory preserves its use."
                )
            with gr.Accordion("Saved parent and effective settings", open=False):
                saved = gr.JSON(label="State used by the selected parent")
            arch = gr.Dropdown(["single_llm"], value="single_llm", label="Architecture")
            method = gr.Radio(
                METHODS[:-1],
                value="evaluate",
                label="Intervention",
                info="Evaluate uses saved state only. OptoPrimeV2 requires native Trace and a prompt target without memory.",
            )
            target = gr.CheckboxGroup(
                ["system_prompt", "memory"], value=["system_prompt"], label="Trainable state", interactive=False
            )
            hypothesis = gr.Textbox(label="Hypothesis")
            #  instruction transmise à l'optimiseur (optimizer_kwargs.objective) : modifiable et réinitialisable.
            objective = gr.Textbox(
                lab.default_objective(lab.tasks[0]) if lab.j7 else "",
                label="Optimizer objective (inherited from the parent)",
                lines=3,
                visible=lab.j7,
            )
            with gr.Row(visible=lab.j7):
                objective_note = gr.Markdown("Task default")
                reset_objective = gr.Button("Reset objective", size="sm")
            with gr.Row():
                trace = gr.Dropdown(TRACES, value="off", label="Graph sent to optimizer")
                sampling = gr.Dropdown(BATCHES, value="sequential", label="Batch sampling")
                batch = gr.Number(1, minimum=1, precision=0, label="Batch length")
                candidates = gr.Number(1, minimum=1, precision=0, label="Proposals")
            with gr.Row():
                feedback = gr.Dropdown(
                    ["never", "every_step", "first_k", "on_stagnation", "low_score"],
                    value="never",
                    label="Request human feedback",
                )
                selection = gr.Dropdown(
                    ["never", "each_step", "close_scores"] + ([] if lab.j7 else ["final"]),
                    value="never",
                    label="Human candidate selection",
                )
            with gr.Accordion("Human policy settings", open=False), gr.Row():
                k = gr.Number(1, precision=0, minimum=0, label="First k steps")
                patience = gr.Number(2, precision=0, minimum=1, label="Stagnation patience")
                delta = gr.Number(0, minimum=0, label="Minimum gain")
                threshold = gr.Number(0.5, label="Low-score threshold")
                shortlist = gr.Number(3, precision=0, minimum=2 if lab.j7 else 1, label="Shortlist size")
                margin = gr.Number(0.02, minimum=0, label="Close-score margin")
            cost = gr.Markdown()
            start = gr.Button("Run one trial", variant="primary")
            if lab.j7:
                move = gr.Button(
                    f"Evaluate H₀ with only this parent's memory · ≤ {lab.split_size(lab.tasks[0]) * 3} agent calls"
                )
            status = gr.JSON(label="Trial result and per-case scores")
            proceed = gr.Button("Continue from this result")
            with gr.Accordion("Final submission", open=False):
                summary = gr.Markdown()
                confirm = gr.Checkbox(label="I freeze this parent and open the held-out test once for this pair.")
                confirmed_plan = gr.State(None)
                finish = gr.Button("Evaluate frozen candidate and baseline")

            def submit(t: str, a: str, **settings: Any) -> dict:
                """Surface actionable validation and budget messages in the UI."""
                try:
                    return lab.run(t, a, **settings)
                except (BudgetExceeded, ValueError) as exc:
                    raise gr.Error(str(exc)) from exc

            def launch(
                t: str,
                a: str,
                p: int | None,
                m: str,
                h: str,
                tg: list[str],
                tr: str,
                b: int,
                sampling_mode: str,
                c: int,
                f: str,
                s: str,
                first_k: int,
                patience_steps: int,
                min_delta: float,
                low_score: float,
                                top_k: int,
                close_margin: float,
                objective_text: str,
            ) -> dict:
                """Submit the displayed intervention with its chosen parent and reviewer."""
                # Texte inchangé : l'essai hérite de son parent. Texte modifié : il est envoyé tel quel.
                edited = None
                if lab.j7 and objective_text != lab.inherited_objective(t, p):
                    edited = objective_text
                return submit(
                    t,
                    a,
                    parent=p,
                    method=m,
                    hypothesis=h,
                    targets=tg,
                    trace=tr,
                    batch=b,
                    sampling=sampling_mode,
                    candidates=c,
                    feedback=FeedbackPolicy(f, first_k, patience_steps, min_delta, low_score),
                    selection=SelectionPolicy(s, top_k, close_margin),
                    gate=gate,
                    objective=edited,
                )

            def confirm_parent(t: str, p: int, checked: bool) -> dict | None:
                """Store the exact server-side selection the student has confirmed."""
                if not checked:
                    return None
                try:
                    return lab.final_plan(t, p)
                except ValueError as exc:
                    raise gr.Error(str(exc)) from exc

            def freeze(t: str, p: int, confirmed: bool, plan: dict | None) -> dict:
                """Freeze the saved parent without applying pending UI edits."""
                if not confirmed or not plan or (plan["task"], plan["parent"]) != (t, p):
                    raise gr.Error("Confirm the final submission first.")
                prior = next((r for r in completed(t) if r["id"] == p), None)
                if not prior:
                    raise gr.Error("Select a completed trial.")
                return submit(t, prior["architecture"], parent=p, freeze=True, confirmation=plan)

            def continue_from(t: str, result: dict | None) -> Any:
                """Use a completed result explicitly, leaving siblings available."""
                if not result or result.get("task") != t or result.get("kind") != "trial":
                    raise gr.Error("Run a development trial first.")
                return parents(t, result["id"])

            def methods(source: str, current: str, selected: list[str]) -> Any:
                """Offer only methods that can consume the selected trace."""
                choices = METHODS if source == "native" and selected and "memory" not in selected else METHODS[:-1]
                return gr.Radio(choices=choices, value=current if current in choices else "feedback search")

            def controls(current: str) -> list:
                """Keep inactive optimization settings out of evaluation."""
                return [gr.update(interactive=current != "evaluate") for _ in optimization]

            optimization = [
                target,
                trace,
                sampling,
                batch,
                candidates,
                feedback,
                selection,
                k,
                patience,
                delta,
                threshold,
                shortlist,
                margin,
            ]
            method.change(controls, method, optimization)
            app.load(controls, method, optimization)
            trace.input(methods, [trace, method, target], method)
            target.change(methods, [trace, method, target], method)
            inputs = [task, arch, method, batch, candidates, parent, sampling]
            for comp in [*inputs, status]:
                comp.change(preview, inputs, cost)
            app.load(preview, inputs, cost)

            def last_task() -> str:
                """Reconnect to the latest assignment dataset, including instructor-seeded workspaces."""
                rows = lab.trials()
                return rows[-1]["task"] if rows else lab.tasks[0] if lab.j7 else "dea:demo"

            for event in (
                app.load(last_task, outputs=task).then(parents, task, parent),
                task.input(parents, task, parent),
                proceed.click(continue_from, [task, status], parent),
            ):
                event.then(arches, [task, parent], arch).then(targets, [task, arch, parent], target)
            parent.input(arches, [task, parent], arch).then(targets, [task, arch, parent], target)
            arch.input(targets, [task, arch, parent], target)
            parent.change(saved_state, [task, parent], [saved, summary])
            if lab.j7:

                def show_objective(t: str, p: int | None) -> tuple[str, str]:
                    """Afficher l'instruction héritée du parent choisi."""
                    return lab.inherited_objective(t, p), f"Inherited from parent #{p}" if p else "Task default"

                def reset(t: str) -> tuple[str, str]:
                    """Revenir à l'instruction d'origine de la tâche."""
                    return lab.default_objective(t), "Task default (reset)"

                parent.change(show_objective, [task, parent], [objective, objective_note])
                reset_objective.click(reset, task, [objective, objective_note])
                objective.input(lambda: "Edited: sent as is with the next trial", None, objective_note)
            confirm.input(confirm_parent, [task, parent, confirm], confirmed_plan)
            for comp in (task, parent, arch, status):
                comp.change(lambda: (False, None), outputs=[confirm, confirmed_plan], queue=False)

            def refresh(t: str, p: int | None) -> tuple[Any, Any]:
                """Enable architecture selection after S₀ without resetting a sibling's draft."""
                if p is None:
                    first = completed(t)[0]["id"]
                    return parents(t, first), arches(t, first)
                return parents(t, p), gr.skip()

            start.click(
                launch,
                [
                    task,
                    arch,
                    parent,
                    method,
                    hypothesis,
                    target,
                    trace,
                    batch,
                    sampling,
                    candidates,
                    feedback,
                    selection,
                    k,
                    patience,
                    delta,
                    threshold,
                    shortlist,
                    margin,
                    objective,
                ],
                status,
            ).success(refresh, [task, parent], [parent, arch])
            if lab.j7:

                def transfer(t: str, p: int, h: str) -> dict:
                    """Measure the selected memory in a clean harness."""
                    return submit(t, "harness", parent=p, transfer=True, hypothesis=h)

                move.click(transfer, [task, parent, hypothesis], status).success(parents, [task, parent], parent)
            finish.click(freeze, [task, parent, confirm, confirmed_plan], status)
        with gr.Tab("Human review"):
            gate_tab_builder(gate)(gr, None)
        with gr.Tab("Trial history and optimizer graphs"):
            table = gr.HTML(label="Trial history")
            if lab.j7:
                with gr.Row():
                    trial_id = gr.Number(label="Trial ID", precision=0, minimum=1, value=1)
                    reference_id = gr.Number(
                        label="Reference ID · 0 for recorded comparison", precision=0, minimum=0, value=0
                    )
                    compare = gr.Button(comparison_label(lab.tasks[0]))
                gains = gr.HTML()
                for control in (trial_id, reference_id):
                    control.input(lambda: "", outputs=gains, queue=False)
                compare.click(paired, [trial_id, reference_id], gains)
            export = gr.File(label="Assignment results")
            gr.Button("Export results.json").click(download, outputs=export)
            with gr.Accordion("Optimizer requests · feedback, adjacency lists and bytes", open=False):
                graphs = gr.JSON(
                    label="Optimizer requests per step (adjacency lists, feedback and serialized length)"
                )
            diagrams = gr.HTML(label="Graphs transmitted to the optimizer")
            timer.tick(inspect_trials, outputs=[table, graphs, diagrams], queue=False)
