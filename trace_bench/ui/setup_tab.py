"""An 'Optimisation setup' tab: what to optimise, how to score it, when a human steps in.

The tab writes one *session config* (a plain dict), usable two ways:

* ``on_start(session)``: a callback from the process that owns the agent
  (e.g. a notebook) starts a live session; the 'Human review' tab
  (``trace_bench.ui.human_tab``) then answers its feedback and selection
  requests;
* :func:`bench_config`: the same choices as a BenchRunner config, with an
  automatic variant and, given a recorded decision log, a variant that
  replays the human's answers, so both run over the same seeds and trainers.

The standard application binds both tabs automatically. Pass session_setup
and review_gate to build_ui to attach a notebook-owned optimisation loop.

Pure helpers (``task_parameters``, ``bench_config``, ``preview_feedback``)
are tested without Gradio.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional, Sequence

from trace_bench.feedback import PRESET_TEMPLATES, render_feedback
from trace_bench.hitl import _FEEDBACK_MODES, _SELECTION_MODES
from trace_bench.hitl_loop import parameter_names, weighted_scalarizer

__all__ = ["task_parameters", "default_session", "bench_config", "preview_feedback", "setup_tab_builder"]


def task_parameters(param: Any) -> List[Dict[str, Any]]:
    """Trainable parameters of a model or node: name (without counter), type, description, value preview."""
    if hasattr(param, "parameters") and callable(param.parameters):
        nodes = list(param.parameters())
    else:
        nodes = [param]
    out = []
    nodes = [p for p in nodes if getattr(p, "trainable", False)]
    for name, p in zip(parameter_names(nodes), nodes):
        data = getattr(p, "data", None)
        kind = "code" if callable(data) or "def " in str(data)[:200] else type(data).__name__
        out.append({"name": name, "type": kind, "description": str(getattr(p, "description", "") or ""),
                    "value": str(data)[:160]})
    return out


def default_session(task_id: str, parameters: Sequence[Dict[str, Any]], metrics: Sequence[str] = ()) -> Dict[str, Any]:
    return {
        "task": task_id,
        "eval_kwargs": {},
        "targets": [p["name"] for p in parameters],
        "objective": {"mode": "scalar", "weights": {m: 1.0 for m in metrics}, "minimize": []},
        "feedback_template": "raw",
        "human_feedback": {"policy": "never", "k": 1, "patience": 2, "threshold": 0.5},
        "human_selection": {"policy": "never", "top_k": 3, "margin": 0.02},
        "candidates": 3,
        "batch_size": 2,
        "steps": 4,
        "trainers": ["PrioritySearch"],
        "seeds": [1, 2, 3],
        "mode": "stub",
        "architectures": ["native"],
        "available_targets": [p["name"] for p in parameters],
    }


def preview_feedback(template: str, sample: Optional[Dict[str, Any]]) -> str:
    """Render ``template`` on a sample ``{task, response, info, score, feedback}``."""
    if not sample:
        return "(no sample available)"
    template = PRESET_TEMPLATES.get(template, template)
    info = sample.get("info") or {}
    fields = {**(info if isinstance(info, dict) else {}), **sample}
    fields.setdefault("reference", info.get("answer", info.get("reference", "")) if isinstance(info, dict) else "")
    return render_feedback(template, max_field_chars=600, **fields)


def search_parameters(session: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Apply supported search budgets without overriding explicit trainer settings."""
    trainer_params = dict(session.get("trainer_params") or {})
    seeds = session.get("seeds", [1])
    if not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be a non-empty list of distinct integers")
    for key in ("steps", "candidates", "proposals", "batch_size"):
        if key in session and (type(session[key]) is not int or session[key] < 1):
            raise ValueError(f"{key} must be a positive integer")
    for name in session.get("trainers") or []:
        controls = {}
        if name == "PrioritySearch":
            controls = {"steps": ("num_steps", "ps_steps"), "candidates": ("num_candidates", "ps_candidates"),
                        "proposals": ("num_proposals", "ps_proposals"), "batch_size": ("batch_size", "train_batch_size")}
        elif name == "OptimizeAnythingTrainer":
            controls = {"steps": ("max_steps",), "batch_size": ("reflection_minibatch_size",)}
        elif name in {"GEPA-Base", "GEPA-Beam", "GEPA-UCB"}:
            controls = {"steps": ("num_iters" if name == "GEPA-Base" else "num_search_iterations", "gepa_iters"),
                        "batch_size": ("train_batch_size", "gepa_train_bs")}
        params = dict(trainer_params.get(name, {}))
        for key, aliases in controls.items():
            if key in session and not any(alias in params for alias in aliases):
                params[aliases[0]] = session[key]
        trainer_params[name] = params
    return trainer_params


def bench_config(session: Dict[str, Any], replay: Optional[str] = None, match: Optional[str] = None,
                 runs_dir: str = "runs") -> Dict[str, Any]:
    """BenchRunner config for a session: an automatic variant, plus a replayed-human variant if ``replay``."""
    obj = session.get("objective") or {}
    eval_kwargs = dict(session.get("eval_kwargs") or {})
    mode = obj.get("mode", "scalar")
    if mode not in {"scalar", "weighted", "pareto"}:
        raise ValueError(f"Unknown objective mode {mode!r}")
    if mode != "scalar":
        weights, minimize = obj.get("weights", {}), obj.get("minimize", [])
        weighted_scalarizer(weights, minimize)
        prefix = "" if session["task"].startswith("dea:") else "objective_"
        eval_kwargs.update({"objective_mode": mode, prefix + "weights": dict(weights),
                            prefix + "minimize": list(minimize)})
    architectures = list(session.get("architectures") or ["native"])
    targets = list(session.get("targets") or [])
    if not targets or set(targets) - set(session.get("available_targets", targets)):
        raise ValueError("Select one or more valid targets")
    base: Dict[str, Any] = {}
    if architectures == ["native"]:
        base["trainable_params"] = targets
    elif set(targets) != set(session.get("available_targets") or targets):
        raise ValueError("a target selection names the native agent's parameters: benchmark other "
                         "architectures with every target selected")
    template = session.get("feedback_template")
    if template and template != "raw":
        base["feedback_template"] = template
    variants = [dict(base)]
    hf = session.get("human_feedback") or {}
    if replay and hf.get("policy", "never") != "never":
        variants.append({**base, "human_feedback": {**hf, "replay": replay, **({"match": match} if match else {})}})
    trainer_params = search_parameters(session)
    seeds = session.get("seeds", [1])
    return {
        "runs_dir": runs_dir,
        "mode": session.get("mode", "stub"),
        "seeds": list(seeds),
        "tasks": [{"id": session["task"], "eval_kwargs": eval_kwargs if a == "native" else {**eval_kwargs, "architecture": a}}
                  for a in architectures],
        "trainers": [{"id": t, "params_variants": [{**trainer_params.get(t, {}), **v} for v in variants]}
                     for t in session.get("trainers") or []],
    }


def review_controls(gr: Any, state: Dict[str, Any], sample: Optional[Dict[str, Any]] = None) -> list[Any]:
    """Build the same feedback and selection controls in both versions of setup."""
    preset = gr.Dropdown(list(PRESET_TEMPLATES), value="raw", label="3. Feedback template preset")
    template = gr.Textbox(PRESET_TEMPLATES.get(state["feedback_template"], state["feedback_template"]),
                          lines=3, label="Feedback template (fields: {feedback} {score} {task} {response} ...)")
    preview = gr.Textbox(preview_feedback(state["feedback_template"], sample), lines=6,
                         label="Feedback the optimiser will read (sample)", visible=sample is not None)
    fb_mode = gr.Radio(list(_FEEDBACK_MODES), value=state["human_feedback"]["policy"],
                       label="4. When a human gives feedback")
    fb_k = gr.Number(state["human_feedback"]["k"], precision=0, label="k (first_k steps)")
    sel_mode = gr.Radio(list(_SELECTION_MODES), value=state["human_selection"]["policy"],
                        label="5. When a human picks among candidates")
    with gr.Row():
        sel_top = gr.Number(state["human_selection"]["top_k"], precision=0, label="shortlist size")
        sel_margin = gr.Number(state["human_selection"]["margin"], label="close-score margin")
    preset.change(lambda p: PRESET_TEMPLATES.get(p, p), inputs=[preset], outputs=[template])
    if sample is not None:
        template.change(lambda t: preview_feedback(t, sample), inputs=[template], outputs=[preview])
    return [template, fb_mode, fb_k, sel_mode, sel_top, sel_margin]


def setup_tab_builder(
    task_id: str,
    param: Any = None,
    *,
    metrics: Sequence[str] = (),
    trainers: Sequence[str] = ("PrioritySearch", "OptimizeAnythingTrainer", "NoOpTrainer"),
    sample: Optional[Dict[str, Any]] = None,
    on_start: Optional[Callable[[Dict[str, Any]], str]] = None,
    replay: Optional[str] = None,
    session: Optional[Dict[str, Any]] = None,
    architectures: Optional[Dict[str, Any]] = None,
    owner_state: Any = None,
) -> Callable[[Any, Any], None]:
    """Return a ``register_ui_tab`` builder. ``param`` lists the targets (default: load ``task_id``).

    ``architectures``: ``trace_bench.architectures.applicable_architectures(bundle)``; the
    applicable ones are offered (native only when omitted), the others listed with their reason.
    """
    if param is None:
        from trace_bench.registry import load_task_bundle
        from trace_bench.ui.app import _default_tasks_root

        param = load_task_bundle(task_id, _default_tasks_root())["param"]
    params = task_parameters(param)
    state = dict(session or default_session(task_id, params, metrics))
    state.setdefault("architectures", ["native"])
    verdicts = dict(architectures or {})
    arch_choices = ["native"] + [n for n, v in verdicts.items() if n != "native" and v.ok]
    arch_notes = "\n".join(f"- `{n}`: {v.reason}" for n, v in verdicts.items() if not v.ok)

    def build(gr: Any, ctx: Any) -> None:
        gr.Markdown(f"**Task** `{task_id}`. Choose what the optimiser may change, how a result is scored, "
                    "what feedback it reads, and when a human gives feedback or picks a candidate.")
        with gr.Row():
            with gr.Column():
                targets = gr.CheckboxGroup(
                    choices=[(f"{p['name']} ({p['type']})", p["name"]) for p in params],
                    value=state["targets"], label="1. Targets (trainable parameters)")
                gr.Markdown("\n".join(["| target | type | what it is |", "|---|---|---|"] + [
                    f"| `{p['name']}` | {p['type']} | {(p['description'] or p['value']).replace('|', '/')} |" for p in params]))
                mode = gr.Radio(["scalar", "weighted", "pareto"], value=state["objective"]["mode"],
                                label="2. Scoring: selection over metrics")
                weights = gr.Code(json.dumps(state["objective"]["weights"], indent=1), language="json",
                                  label="Metric weights (weighted / pareto tie-break)")
                minimize = gr.CheckboxGroup(list(metrics), value=state["objective"]["minimize"],
                                            label="Metrics to minimise")
            with gr.Column():
                review = review_controls(gr, state, sample)
        with gr.Row():
            arch_box = gr.CheckboxGroup(arch_choices, value=[a for a in state["architectures"] if a in arch_choices],
                                        label="Architectures (applicable)")
            if arch_notes:
                gr.Markdown("Not applicable here:\n" + arch_notes)
        with gr.Row():
            trainer_box = gr.CheckboxGroup(list(trainers), value=[t for t in state["trainers"] if t in trainers],
                                           label="Benchmark trainers")
            seeds = gr.Textbox(",".join(map(str, state["seeds"])), label="Seeds")
            steps = gr.Number(state["steps"], precision=0, label="Steps")
            cands = gr.Number(state["candidates"], precision=0, label="Candidates (live and PrioritySearch)")
            batch = gr.Number(state["batch_size"], precision=0, label="Batch size")
        gr.Markdown("Steps and batch size apply to live sessions, PrioritySearch, GEPA and OptimizeAnything. "
                    "NoOp ignores search controls. Pareto is available for benchmark export only.")
        with gr.Row():
            start = gr.Button("Start session", variant="primary", interactive=on_start is not None)
            export = gr.Button("Show benchmark config")
        status = gr.Markdown()
        with gr.Accordion("Session config (JSON)", open=False):
            session_json = gr.JSON(value=state, label="Session config")
        yaml_box = gr.Code(language="yaml", label="Benchmark config (BenchRunner)")

        inputs = [targets, mode, weights, minimize, *review,
                  trainer_box, seeds, steps, cands, batch, arch_box]

        def collect(tg: list, md: str, w: str, mn: list, tpl: str, fm: str, fk: int, sm: str, st: int,
                    smg: float, tr: list, sd: str, stp: int, cd: int, bs: int, ar: list) -> Dict[str, Any]:
            """Validate editor values before replacing the pending setup."""
            try:
                w = json.loads(w or "{}")
                if not isinstance(w, dict):
                    raise ValueError("Expected a mapping of metric names to weights")
                if md != "scalar":
                    weighted_scalarizer(w, mn or [])
                parsed_seeds = [int(x) for x in str(sd).split(",")]
                if any(type(n) is not int or n < 1 for n in (stp, cd, bs)):
                    raise ValueError("Steps, candidates and batch size must be positive integers")
            except (TypeError, ValueError) as exc:
                raise gr.Error(f"Invalid optimisation settings. {exc}") from exc
            return {**state,
                "targets": list(tg or []), "feedback_template": tpl or "raw",
                "objective": {"mode": md, "weights": w, "minimize": list(mn or [])},
                "human_feedback": {**state["human_feedback"], "policy": fm, "k": int(fk or 0)},
                "human_selection": {"policy": sm, "top_k": int(st or 1), "margin": float(smg or 0)},
                "trainers": list(tr or []), "steps": stp, "candidates": cd, "batch_size": bs,
                "architectures": list(ar or []) or ["native"],
                "seeds": parsed_seeds,
            }

        for comp in inputs:
            comp.change(collect, inputs=inputs, outputs=[session_json])

        def _export(*vals):
            import yaml

            class _Plain(yaml.SafeDumper):  # no &id001 anchors in the shown config
                def ignore_aliases(self, data: Any) -> bool:
                    return True

            s = collect(*vals)
            cfg = bench_config(s, replay=replay, runs_dir=getattr(ctx, "runs_dir", None) or "runs")
            return s, yaml.dump(cfg, Dumper=_Plain, sort_keys=False, width=100)

        export.click(_export, inputs=inputs, outputs=[session_json, yaml_box])

        def _start(*vals: Any) -> str:
            """Only the browser bound to the embedded gate may start the attached runner."""
            if owner_state is not None:
                owner, *vals = vals
                if not owner.bound:
                    return "This notebook is already connected to another browser."
            s = collect(*vals)
            if not s["targets"]:
                return "Select at least one target."
            return on_start(dict(s)) if on_start else "No session runner attached."

        start.click(_start, inputs=[owner_state, *inputs] if owner_state is not None else inputs, outputs=[status])

    return build
