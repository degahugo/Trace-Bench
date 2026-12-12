"""A 'Human review' tab for any HumanGate (see trace_bench.hitl).

The standard application supplies private session state. A standalone gate
can also be supplied by an embedded application such as the student workshop.

The tab polls the gate, shows what the optimiser asks (payload and machine
draft), and sends the reviewer's answer, the draft unchanged, or nothing (the
request's default). Pure helpers are tested without Gradio.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

from trace_bench.hitl import HumanGate

__all__ = ["pending_rows", "request_detail", "answer_request", "gate_tab_builder"]


def pending_rows(gate: HumanGate) -> List[Dict[str, Any]]:
    return [
        {"request_id": d.request_id, "kind": d.kind, "step": d.step, "policy": d.meta.get("policy", "")}
        for d in gate.pending()
    ]


def request_detail(gate: HumanGate, request_id: Optional[str]) -> Dict[str, Any]:
    for d in gate.pending():
        if d.request_id == request_id:
            return {"kind": d.kind, "step": d.step, "payload": d.payload, "draft": d.draft, "meta": d.meta}
    return {}


def answer_request(gate: HumanGate, request_id: Optional[str], text: Optional[str], use_draft: bool = False) -> str:
    detail = request_detail(gate, request_id)
    if not detail:
        return "No such pending request (answered, timed out, or cancelled)."
    answer: Any = detail.get("draft") if use_draft else text
    if not use_draft and (text is None or not str(text).strip()):
        return "Empty answer not sent: type an answer, or accept the draft."
    if detail["kind"] == "selection" and not use_draft:
        indices = [str(option["index"]) for option in detail["payload"].get("options", [])]
        if indices and str(answer).strip() not in indices:
            return f"Enter a candidate index from {', '.join(indices)}."
    ok = gate.respond(str(request_id), answer)
    return "Sent." if ok else "Too late: the request is no longer pending."


def gate_tab_builder(gate: Optional[HumanGate], poll_seconds: float = 2.0, *,
                     session_state: Any = None, live: bool = False) -> Callable[[Any, Any], None]:
    """Bind the reviewer to a fixed workshop gate or the current browser's worker."""
    if gate is None and session_state is None:
        raise ValueError("Provide a gate or session state.")

    def build(gr: Any, ctx: Any) -> None:
        gr.Markdown("Requests from a running optimisation. Unanswered requests fall back to their "
                    "default after the gate's timeout; every decision is logged.")
        state = session_state if session_state is not None else gr.State(gate)
        extra = []
        if live:
            progress = gr.Textbox(label="Session status and output folder", interactive=False)
            gr.Button("Cancel session").click(lambda s: s.cancel(), inputs=[state], queue=False)
            results = gr.JSON(label="Training batch scores and selected candidates")
            extra = [progress, results]
        table = gr.Dataframe(label="Pending requests", interactive=False)
        req = gr.Dropdown(choices=[], label="Request")
        detail = gr.JSON(label="What the optimiser shows")
        text = gr.Textbox(label="Your answer", lines=6)
        with gr.Row():
            send = gr.Button("Send answer", variant="primary")
            accept = gr.Button("Accept draft unchanged")
        status = gr.Markdown()
        summary = gr.JSON(label="Decision log summary")

        def current_gate(owner: Any) -> HumanGate:
            """Resolve the current gate on every event, including after a restart."""
            return owner if isinstance(owner, HumanGate) else owner.gate

        def _poll(owner: Any, current: Optional[str]) -> tuple[Any, ...]:
            """Keep the request selection stable as new requests arrive."""
            active = current_gate(owner)
            rows = pending_rows(active)
            ids = [r["request_id"] for r in rows]
            cols = ["request_id", "kind", "step", "policy"]
            keep = current if current in ids else (ids[0] if ids else None)
            evidence = [owner.status, owner.result.get("history", [])] if live else []
            return ({"headers": cols, "data": [[r[c] for c in cols] for r in rows]},
                    gr.Dropdown(choices=ids, value=keep), active.log.summary(), *evidence)

        req.change(lambda s, rid: (request_detail(current_gate(s), rid), ""), inputs=[state, req],
                   outputs=[detail, text])
        send.click(lambda s, rid, t: answer_request(current_gate(s), rid, t),
                   inputs=[state, req, text], outputs=[status])
        accept.click(lambda s, rid: answer_request(current_gate(s), rid, None, use_draft=True),
                     inputs=[state, req], outputs=[status])
        timer_cls = getattr(gr, "Timer", None)
        if timer_cls is not None:
            timer_cls(poll_seconds).tick(_poll, inputs=[state, req], outputs=[table, req, summary, *extra])
        else:  # older Gradio: manual refresh
            gr.Button("Refresh").click(_poll, inputs=[state, req], outputs=[table, req, summary, *extra])

    return build
