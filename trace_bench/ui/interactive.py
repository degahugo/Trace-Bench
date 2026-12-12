"""Task-specific launch edits and browser-owned live optimisation sessions."""

from __future__ import annotations

import logging
import os
import threading
import uuid
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trace_bench.artifacts import write_json
from trace_bench.config import RunConfig
from trace_bench.hitl import DecisionLog, HumanGate
from trace_bench.matrix import expand_matrix
from trace_bench.ui.setup_tab import task_parameters
from trace_bench.usage import MeteredLLM, UsageLedger


@dataclass
class TaskView:
    """The launch settings and target identities the reviewer actually saw."""

    config: RunConfig
    root: str
    index: int
    parameters: list[dict[str, Any]]
    selectable: list[str]
    optimizer: str
    objective: dict[str, Any]

    @property
    def names(self) -> list[str]:
        """Get stable task-local target names in model order."""
        return [p["name"] for p in self.parameters]

    def validate(self, cfg: RunConfig, root: str, targets: list[str]) -> None:
        """Reject stale controls even when a different task has the same target names."""
        if cfg != self.config or root != self.root:
            raise ValueError("Launch settings changed. Reload targets before continuing.")
        if (
            not isinstance(targets, list)
            or not targets
            or any(t not in self.selectable for t in targets)
            or len(set(targets)) != len(targets)
        ):
            raise ValueError("Select one or more distinct targets from the loaded task.")

    def apply(self, cfg: RunConfig, root: str, targets: list[str]) -> dict[str, Any]:
        """Change only this task across the matrix and verify the resulting snapshot."""
        self.validate(cfg, root, targets)
        snapshot = cfg.snapshot()
        snapshot["tasks"][self.index]["trainable_params"] = list(targets)
        expand_matrix(RunConfig.from_dict(snapshot))
        return snapshot


def load_view(cfg: RunConfig, root: str, index: int) -> TaskView:
    """Inspect one configured task on demand. Discard its model before any optimisation."""
    from trace_bench.registry import load_task_bundle
    from trace_bench.runner import _default_optimizer_name, _select_trainables
    from trace_bench.ui.app import _run_environment

    if type(index) is not int or not 0 <= index < len(cfg.tasks):
        raise ValueError("Select a task from the launch plan.")
    task = cfg.tasks[index]
    with _run_environment(cfg):
        bundle = load_task_bundle(task.id, root, task.eval_kwargs)
        parameters = task_parameters(bundle["param"])
    if not parameters:
        raise ValueError("This task has no trainable parameters.")
    optimizer = _default_optimizer_name(bundle["param"])
    # The default v2 XML format can yield no parseable updates on local chat models.
    if cfg.mode == "real" and (
        cfg.llm.get("provider") == "ollama"
        or str(cfg.llm.get("model") or os.getenv("TRACE_LITELLM_MODEL", "")).startswith(
            ("ollama/", "ollama_chat/")
        )
    ):
        optimizer = "OptoPrime"
    if len(cfg.trainers) == 1 and cfg.trainers[0].optimizer:
        optimizer = cfg.trainers[0].optimizer
    obj = bundle.get("objective_config")
    objective = {
        "mode": getattr(obj, "mode", "scalar"),
        "weights": getattr(obj, "weights", {}),
        "minimize": sorted(getattr(obj, "minimize", [])),
    }
    selectable = [p["name"] for p in parameters]
    for trainer in cfg.trainers:
        for variant in trainer.params_variants:
            selection = _select_trainables(
                bundle["param"], variant.get("trainable_params"), variant.get("frozen_params"), preview=True
            )
            if selection:
                selectable = [name for name in selectable if name in selection["trainable"]]
    if not selectable:
        raise ValueError("No targets are allowed by every trainer variant. Use Launch Run for this matrix.")
    view = TaskView(deepcopy(cfg), root, index, parameters, selectable, optimizer, objective)
    if task.trainable_params:
        view.validate(cfg, root, task.trainable_params)
    return view


def step_summary(row: dict[str, Any]) -> str:
    """Compare only candidates scored on the same training batch."""
    scores, chosen = row["candidate_scores"], row["chosen"]
    if len(scores) == 1:
        outcome = "No distinct proposal"
    elif chosen:
        outcome = f"Selected #{chosen} ({scores[chosen] - scores[0]:+.5g})"
    else:
        outcome = "Tied, kept current" if max(scores[1:]) == scores[0] else "Kept current"
    return f"Step {row['step'] + 1} · {outcome} · {scores[0]:.5g} → {scores[chosen]:.5g}"


class Session:
    """Server-side state for one browser, with at most one running worker."""

    def __init__(self) -> None:
        """Create a private gate even before the first launch."""
        self.gate = HumanGate()
        self.bound = False
        self.lock = threading.Lock()
        self.worker = threading.Thread()
        self.status = "Start a session in Optimisation setup."
        self.result: dict[str, Any] = {}

    def __deepcopy__(self, memo: dict[int, Any]) -> Session:
        """Gradio copies initial state per browser. HumanGate itself is deliberately shared on copy."""
        return Session()

    def cancel(self) -> None:
        """Release any waiting request and stop before the next model call."""
        with self.lock:
            self.gate.close()

    def start(self, view: TaskView, cfg: RunConfig, root: str, key: str, options: dict[str, Any]) -> None:
        """Start a fresh session without blocking review callbacks."""
        from trace_bench.hitl_loop import review_policies, run_session
        from trace_bench.registry import load_task_bundle
        from trace_bench.runner import _apply_llm_config, _make_optimizer_litellm
        from trace_bench.ui.app import _run_environment

        view.validate(cfg, root, options.get("targets", []))
        review_policies(options)
        if view.optimizer not in {"OptoPrime", "OptoPrimeV2", "OPROv2"} or view.objective["mode"] == "pareto":
            raise ValueError("Use Launch Run for this optimizer or Pareto scoring.")
        if any(
            type(options.get(k)) is not int or options[k] < 1 for k in ("steps", "batch_size", "candidates")
        ):
            raise ValueError("Steps, batch size and candidates must be positive integers.")
        task = cfg.tasks[view.index]
        folder = Path(cfg.runs_dir).resolve() / "hitl" / uuid.uuid4().hex
        session = dict(
            options,
            task=task.id,
            mode=cfg.mode,
            artifacts_dir=str(folder / "artifacts"),
            objective=view.objective,
            optimizer=view.optimizer,
            optimizer_kwargs=cfg.trainers[0].optimizer_kwargs if len(cfg.trainers) == 1 else {},
        )

        def progress(row: dict[str, Any]) -> None:
            """Publish the most recent decision while the session is running."""
            self.status = f"{task.id} · {step_summary(row)}"

        def work() -> None:
            """Serialize provider changes with the benchmark runner and always restore the environment."""
            try:
                with _run_environment(cfg, key):
                    if self.gate.closed:
                        self.status = "Cancelled before loading."
                        return
                    os.environ["TRACE_BENCH_MODE"] = cfg.mode
                    client = None
                    ledger = UsageLedger()
                    if cfg.mode == "real":
                        from opto.utils.llm import LiteLLM

                        _apply_llm_config(cfg.llm, mode=cfg.mode, configure_dspy=False)
                        model = os.environ.get("TRACE_LITELLM_MODEL", "gpt-4o")
                        client = MeteredLLM(_make_optimizer_litellm(LiteLLM, model), ledger, "optimizer")
                    bundle = load_task_bundle(task.id, root, task.eval_kwargs)
                    if [p["name"] for p in task_parameters(bundle["param"])] != view.names:
                        raise ValueError("Task targets changed")
                    self.status = f"Running {task.id} ({cfg.mode}, {view.optimizer})."
                    result = run_session(
                        bundle, session, gate=self.gate, optimizer_llm=client, ledger=ledger, on_step=progress
                    )
                write_json(folder / "result.json", {"session": session, "result": result})
                self.result = result
                self.status = f"{self.status} · {'Completed' if result['stopped'] == 'steps' else result['stopped']} · {folder}"
            except Exception as exc:
                # Third-party exceptions may include request headers, payloads and endpoint secrets.
                logging.getLogger(__name__).exception(
                    "Interactive session %s failed (%s)", folder.name, type(exc).__name__, exc_info=False
                )
                self.status = (
                    f"Session failed ({type(exc).__name__}). Check task, optimizer and model settings."
                )

        with self.lock:
            if self.worker.is_alive():
                raise ValueError("A session is already running. Review it or cancel before restarting.")
            self.gate = HumanGate(log=DecisionLog(folder / "decisions.jsonl"), timeout=900)
            self.status = "Waiting for the local runner."
            self.result = {}
            self.worker = threading.Thread(target=work, daemon=True)
            self.worker.start()


def session_tabs(
    gr: Any,
    demo: Any,
    launch_inputs: list[Any],
    draft_outputs: list[Any],
    manual_key: Any,
    setup: dict[str, Any] | None,
    gate: HumanGate | None,
    poll_seconds: float,
    custom_review: bool,
) -> dict[str, Any]:
    """Pair the built-in tabs without registering any process-global callbacks."""
    from trace_bench.ui.human_tab import gate_tab_builder
    from trace_bench.ui.setup_tab import setup_tab_builder

    if (setup is None) != (gate is None):
        raise ValueError("Supply both session_setup and review_gate for an embedded session.")
    if gate is not None and setup is not None:
        claimed = threading.Event()

        def bind(owner: Session) -> Session:
            """Only the first browser attaches to a notebook's externally owned gate."""
            if not claimed.is_set():
                owner.gate = gate
                owner.bound = True
                claimed.set()
            return owner

        state = gr.State(Session(), delete_callback=lambda s: claimed.clear() if s.bound else None)
        demo.load(bind, inputs=[state], outputs=[state], concurrency_limit=1)
        builder = setup_tab_builder(
            **setup, replay=str(gate.log.path) if gate.log.path else None, owner_state=state
        )
    else:
        state = gr.State(Session(), delete_callback=lambda s: s.cancel())

        def builder(gr: Any, ctx: Any) -> None:
            """Use the same source, task root and provider overrides as Launch Run."""
            _build_setup(gr, state, launch_inputs, draft_outputs, manual_key, custom_review)

    return {
        "Optimisation setup": builder,
        "Human review": gate_tab_builder(None, poll_seconds, session_state=state, live=gate is None),
    }


def _build_setup(
    gr: Any, owner: Any, inputs: list[Any], draft_outputs: list[Any], manual_key: Any, custom_review: bool
) -> None:
    """Load only the selected task. A separate action edits the matrix or runs one interactive loop."""
    import yaml

    from trace_bench.ui.app import _prepare_launch
    from trace_bench.ui.setup_tab import default_session, review_controls

    loaded = gr.State()
    gr.Markdown(
        "Choose a configuration in **Launch Run**. Load a task to inspect its prompts, functions "
        "and other trainable parameters. Loading can fetch task data."
    )
    with gr.Row():
        tasks = gr.Dropdown(
            choices=[("First task in Launch Run", 0)],
            value=0,
            label="Task and architecture",
            interactive=True,
            scale=3,
        )
        refresh = gr.Button("List tasks")
        load = gr.Button("Load targets", variant="primary")
    info = gr.Textbox(label="Loaded task, mode, model and scoring", interactive=False)
    targets = gr.CheckboxGroup(choices=[], label="1. Targets (trainable parameters)", interactive=True)
    with gr.Accordion("Target descriptions and initial values", open=False):
        descriptions = gr.Dataframe(headers=["Target", "Type", "Description", "Preview"], interactive=False)
    apply = gr.Button("Apply targets to draft")
    gr.Markdown(
        "This updates only the selected task for all trainers and seeds. Preview and run the draft "
        "in **Launch Run**. Live settings below apply only to **Start session**."
    )
    status = gr.Textbox(label="Setup status", interactive=False)
    if custom_review:
        gr.Markdown("A custom review tab is installed. Provide its matching setup to start live sessions.")
    with gr.Row():
        with gr.Column():
            gr.Markdown(
                "**2. Live optimisation** uses the loaded task's scoring on training batches. "
                "A single trainer can specify the optimizer. Multiple trainers use the task default. "
                "Real mode can incur charges."
            )
            with gr.Row():
                steps = gr.Number(1, precision=0, minimum=1, label="Steps")
                candidates = gr.Number(1, precision=0, minimum=1, label="Candidates")
                batch = gr.Number(1, precision=0, minimum=1, label="Batch size")
            start = gr.Button("Start session", variant="primary", interactive=not custom_review)
        with gr.Column():
            review = review_controls(gr, default_session("", []))

    def choices(cfg: RunConfig) -> list[tuple[str, int]]:
        """Keep same-ID task variants distinguishable."""
        return [
            (f"{i + 1}. {t.id} · {t.eval_kwargs.get('architecture', 'native')}", i)
            for i, t in enumerate(cfg.tasks)
        ]

    def list_tasks(*args: Any) -> Any:
        """List tasks without constructing bundles."""
        cfg, _, _, _ = _prepare_launch(*args)
        return gr.Dropdown(choices=choices(cfg), value=0), *clear()

    def inspect(index: int, *args: Any) -> tuple[Any, ...]:
        """Only send target metadata to visible components."""
        cfg, root, _, _ = _prepare_launch(*args)
        view = load_view(cfg, root, index)
        task = cfg.tasks[index]
        options = [
            (f"{p['name']} ({p['type']})", p["name"]) for p in view.parameters if p["name"] in view.selectable
        ]
        rows = [[p[k] for k in ("name", "type", "description", "value")] for p in view.parameters]
        model = cfg.llm.get("model") or os.getenv("TRACE_LITELLM_MODEL") or "environment default"
        summary = (
            f"{choices(cfg)[index][0]} · {cfg.mode} · {model} · {view.optimizer} · {view.objective['mode']}"
        )
        if view.selectable != view.names:
            summary += " · Only targets allowed by all trainer variants are shown."
        return (
            view,
            gr.Dropdown(choices=choices(cfg), value=index),
            summary,
            gr.CheckboxGroup(choices=options, value=task.trainable_params or view.selectable),
            rows,
            "",
        )

    def check(view: TaskView | None, index: int) -> None:
        """Reject an unloaded or newly selected task."""
        if view is None or index != view.index:
            raise ValueError("Load targets for the selected task first.")

    def edit(view: TaskView, index: int, names: list[str], *args: Any) -> tuple[str, str, str]:
        """Reopen the effective plan in the editor without saving it or running jobs."""
        check(view, index)
        cfg, root, _, _ = _prepare_launch(*args)
        draft = view.apply(cfg, root, names)
        return (
            yaml.safe_dump(draft, sort_keys=False),
            "editor",
            "Targets applied. Preview the draft in Launch Run.",
        )

    def launch(
        session: Session,
        view: TaskView,
        index: int,
        names: list[str],
        n: int,
        count: int,
        size: int,
        template: str,
        feedback: str,
        k: int,
        selection: str,
        top: int,
        margin: float,
        *args: Any,
    ) -> str:
        """Start the worker only after checking the effective settings again."""
        check(view, index)
        cfg, root, _, key = _prepare_launch(*args)
        session.start(
            view,
            cfg,
            root,
            key,
            {
                "targets": names,
                "steps": n,
                "candidates": count,
                "batch_size": size,
                "feedback_template": template,
                "human_feedback": {"policy": feedback, "k": k},
                "human_selection": {"policy": selection, "top_k": top, "margin": margin},
            },
        )
        return "Session started. Open Human review for requests, progress and results."

    def checked(fn: Any) -> Any:
        """Return operator errors without exposing raw model and filesystem exceptions."""

        def callback(*args: Any) -> Any:
            """Handle errors from the selected operation."""
            try:
                return fn(*args)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            except Exception as exc:
                raise gr.Error(
                    f"Could not load the task ({type(exc).__name__}). Check the config and dependencies."
                ) from exc

        return callback

    def clear() -> tuple[Any, ...]:
        """Clear stale visual choices before a changed configuration can be used."""
        return None, "", gr.CheckboxGroup(choices=[], value=[]), []

    gr.on(
        triggers=[tasks.input, *[widget.change for widget in inputs]],
        fn=clear,
        outputs=[loaded, info, targets, descriptions],
        queue=False,
    )
    refresh.click(checked(list_tasks), inputs=inputs, outputs=[tasks, loaded, info, targets, descriptions])
    load.click(
        checked(inspect),
        inputs=[tasks, *inputs],
        outputs=[loaded, tasks, info, targets, descriptions, status],
    )
    apply.click(checked(edit), inputs=[loaded, tasks, targets, *inputs], outputs=[*draft_outputs, status])
    if not custom_review:
        start.click(
            checked(launch),
            inputs=[owner, loaded, tasks, targets, steps, candidates, batch, *review, *inputs],
            outputs=[status],
        ).success(lambda: "", outputs=[manual_key])
