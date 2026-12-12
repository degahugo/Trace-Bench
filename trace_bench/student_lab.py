"""One persistent, bounded experiment per student pair (local or instructor-hosted)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sqlite3
import sys
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any

from filelock import FileLock, Timeout

from trace_bench.architectures import applicable_architectures, apply_architecture
from trace_bench.hitl import (
    FeedbackPolicy,
    HumanGate,
    SelectionPolicy,
    choose_candidate,
)
from trace_bench.hitl_loop import param_values, set_param_values
from trace_bench.llm import (
    DEFAULT_OPENROUTER_MODEL,
    openai_compatible_model_name,
    openrouter_reasoning_kwargs,
)
from trace_bench.registry import load_task_bundle
from trace_bench.usage import BudgetExceeded

RAG = "internal:rag_research_team"
TASKS = (RAG, "dea:demo", "dea:arxiv", "dea:bigsurvey", "dea:latex", "dea:multilexsum", "dea:patent")
TRACES = ("off", "native", "otel") + (("sysmon", "native+sysmon") if hasattr(sys, "monitoring") else ())
METHODS = ("evaluate", "feedback search", "score search", "OptoPrimeV2")
BATCHES = ("sequential", "shuffle", "with replacement")
CALLS = {"single_llm": 1, "harness": 3, "langgraph3": 3, "native": 3}


def _encode(value: Any) -> str:
    """Serialize a payload identically for the wire, history and UI."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _forward(model: Any, x: Any, mode: str) -> tuple[Any, dict]:
    """Collect a bounded adjacency list from each selected execution backend."""

    telemetry = None
    if mode == "otel":
        from opto.trace.io.telemetry_session import TelemetrySession

        telemetry = TelemetrySession(max_attr_chars=64)
    monitor = None
    if "sysmon" in mode:
        from opto.trace.io.sysmonitoring import SysMonitoringSession

        monitor = SysMonitoringSession()
    graph = {}
    if monitor:
        monitor.start(
            bindings={},
            meta={
                "semantic_names": [
                    "forward",
                    "answer",
                    "plan",
                    "research",
                    "solve",
                    "review",
                    "call",
                    "write_step",
                    "plan_step",
                    "review_step",
                ]
            },
        )
    client = model.llm
    if telemetry:

        def traced_call(messages: list[dict]) -> Any:
            """Record each dispatched generation span under the current model invocation."""
            with telemetry.tracer.start_as_current_span("llm.generate"):
                return client(messages=messages)

        model.llm = traced_call
    try:
        span = telemetry.tracer.start_as_current_span("agent.forward") if telemetry else nullcontext()
        with telemetry or nullcontext(), span:
            out = model(x)
    finally:
        model.llm = client
        if monitor:
            graph["sysmon"] = [
                {k: e[k] for k in ("id", "parent_id", "name", "duration_ns")} for e in monitor.stop()["events"]
            ]
    if telemetry:
        graph["otel"] = [
            {
                "id": key,
                "name": n["name"],
                "inputs": {k: v for k, v in n.get("inputs", {}).items() if not str(v).startswith("lit:")},
            }
            for doc in telemetry.flush_tgj()
            for key, n in doc["nodes"].items()
        ]
    if "native" in mode:
        stack, nodes = [out], {}
        while stack:
            node = stack.pop()
            if node.name in nodes:
                continue
            value = node.data
            nodes[node.name] = {"parents": [p.name for p in node.parents]}
            if type(value) in (str, float, int, bool):
                nodes[node.name]["preview"] = str(value)[:160]
            stack.extend(node.parents)
        graph["native"] = nodes
    return out, graph


class StudentLab:
    """Keep immutable trial ancestry and reserve every dispatch in a SQLite transaction."""

    def __init__(
        self,
        directory: Path,
        *,
        mode: str = "stub",
        rag: int = 96,
        optimizer: int = 8,
        reserve: int = 24,
        rag_input: int = 32768,
        optimizer_input: int = 65536,
        rag_output: int = 1024,
        optimizer_output: int = 3072,
        call_penalty: float = 0.01,
        dea_csv: Path | None = None,
        transport: Callable[..., Any] | None = None,
    ) -> None:
        if (
            mode not in ("real", "stub")
            or any(
                type(v) is not int or v < 1
                for v in (rag, optimizer, reserve, rag_input, optimizer_input, rag_output, optimizer_output)
            )
            or reserve >= rag
        ):
            raise ValueError("Choose positive limits and a final reserve smaller than the total RAG quota.")
        if not math.isfinite(call_penalty) or call_penalty < 0:
            raise ValueError("The quality/cost weight must be non-negative and finite.")
        self.call_penalty = call_penalty
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.dea_csv = Path(dea_csv) if dea_csv else None
        self.tasks = (*TASKS, "dea:custom") if self.dea_csv else TASKS
        self.csv_digest = self._csv_digest()
        self.path = self.directory / "workshop.sqlite"
        self.lock = FileLock(str(self.path) + ".lock", timeout=0)
        self.mode, self.transport = mode, transport
        self.limits = {"rag": rag - reserve, "optimizer": optimizer, "test": reserve}
        self.inputs = {"rag": rag_input, "optimizer": optimizer_input}
        self.outputs = {"rag": rag_output, "optimizer": optimizer_output}
        self.models = {
            r: os.getenv(key) or DEFAULT_OPENROUTER_MODEL
            for r, key in (("rag", "TB_STUDENT_AGENT_MODEL"), ("optimizer", "TB_STUDENT_OPTIMIZER_MODEL"))
        }
        if any(not m.startswith("openrouter/") for m in self.models.values()):
            raise ValueError("Student models must use the openrouter/ provider prefix.")
        config = _encode(
            [mode, self.limits, self.inputs, self.outputs, self.models, call_penalty, self.csv_digest]
        )
        with self.db() as db:
            db.execute("create table if not exists config (id integer primary key, value text)")
            db.execute("insert or ignore into config values (1,?)", (config,))
            if db.execute("select value from config").fetchone()[0] != config:
                raise ValueError("This pair already has a different model, mode or budget configuration.")
            db.execute("create table if not exists trials (id integer primary key, data text not null)")
            db.execute("create table if not exists reference (task text primary key, data text)")
            db.execute("create table if not exists calls (trial integer, role text, payload text)")

            if "usage" not in {r[1] for r in db.execute("pragma table_info(calls)")}:
                db.execute("alter table calls add column usage text")
        # A browser reconnect may race a live worker. Recover only after acquiring its lock.
        try:
            with self.lock, self.db() as db:
                for trial, data in db.execute("select id,data from trials"):
                    row = json.loads(data)
                    if row["status"] == "started":
                        row["status"] = "interrupted"
                        row["actual"] = dict(
                            db.execute("select role,count(*) from calls where trial=? group by role", (trial,))
                        )
                        db.execute("update trials set data=? where id=?", (_encode(row), trial))
        except Timeout:
            pass  # The worker that owns the lock will finalize its own trial.

    def _csv_digest(self) -> str | None:
        """Fingerprint the instructor's private split without exposing its contents."""
        if self.dea_csv is None:
            return None
        with self.dea_csv.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            return digest.hexdigest()

    @contextmanager
    def db(self) -> Iterator[sqlite3.Connection]:
        """Serialize short state transitions; release the connection before inference."""
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.execute("begin immediate")
            yield db

    def trials(self) -> list[dict]:
        """Return the chronological trial tree including failed attempts."""
        with self.db() as db:
            return [json.loads(row[0]) for row in db.execute("select data from trials order by id")]

    def balance(self) -> dict[str, dict[str, int]]:
        """Report consumed, available and total calls per envelope."""
        with self.db() as db:
            used = dict(db.execute("select role,count(*) from calls group by role"))
        return {
            r: {"used": used.get(r, 0), "remaining": n - used.get(r, 0), "total": n}
            for r, n in self.limits.items()
        }

    def requests(self, trial: int) -> list[dict]:
        """Return the exact optimizer messages reserved for a step."""
        with self.db() as db:
            return [
                json.loads(r[0])
                for r in db.execute(
                    "select payload from calls where trial=? and role='optimizer' order by rowid", (trial,)
                )
            ]

    def _call(self, trial: int, role: str, messages: list[dict], *, json_reply: bool = True) -> Any:
        """Cap the input bytes and output tokens, and charge before the single HTTP attempt."""
        model_role = "rag" if role == "test" else role
        payload = _encode(messages)
        if len(payload.encode()) > self.inputs[model_role]:
            raise ValueError(f"{model_role} input exceeds its byte limit; reduce the batch, trace or memory.")
        kwargs = dict(
            model=openai_compatible_model_name(self.models[model_role]),
            messages=messages,
            max_tokens=self.outputs[model_role],
            **openrouter_reasoning_kwargs(self.models[model_role], "high" if role == "optimizer" else "none"),
        )
        dispatch = self.transport
        if dispatch is None and self.mode == "real":
            from openai import OpenAI

            key = os.getenv("OPENROUTER_API_KEY")
            if not key and os.getenv("OPENAI_API_KEY", "").startswith("sk-or-"):
                key = os.environ["OPENAI_API_KEY"]
            if not key:
                raise ValueError("Set OPENROUTER_API_KEY on the workshop server.")
            self.transport = dispatch = OpenAI(
                base_url="https://openrouter.ai/api/v1", api_key=key, max_retries=0, timeout=120
            ).chat.completions.create
        with self.db() as db:
            used = db.execute("select count(*) from calls where role=?", (role,)).fetchone()[0]
            if used >= self.limits[role]:
                raise BudgetExceeded(f"{role} quota exhausted")
            trial_row = json.loads(db.execute("select data from trials where id=?", (trial,)).fetchone()[0])
            sent = db.execute("select count(*) from calls where trial=? and role=?", (trial, role)).fetchone()[0]
            if sent >= trial_row["maximum"].get(role, 0):
                raise BudgetExceeded(f"{role} reservation exceeds the preview for this trial.")
            call_id = db.execute(
                "insert into calls(trial,role,payload) values (?,?,?)",
                (trial, role, payload if role == "optimizer" else None),
            ).lastrowid
        if role == "optimizer" and json_reply:
            kwargs["response_format"] = {"type": "json_object"}
        if dispatch:
            response = dispatch(**kwargs)
            usage = getattr(response, "usage", None)
            if usage is not None:
                reported = {
                    key: getattr(usage, key)
                    for key in ("prompt_tokens", "completion_tokens", "cost")
                    if isinstance(getattr(usage, key, None), (float, int))
                }
                with self.db() as db:
                    db.execute("update calls set usage=? where rowid=?", (_encode(reported), call_id))
            return response
        from openai.types.chat import ChatCompletion

        content = messages[-1]["content"][:250]
        if role == "optimizer":
            values = json.loads(messages[-1]["content"])["targets"]
            content = (
                _encode({k: v + " Cite each source." if isinstance(v, str) else v for k, v in values.items()})
                if json_reply
                else "TERMINATE"
            )
        return ChatCompletion.model_validate(
            {
                "id": "stub",
                "model": "stub",
                "created": 0,
                "object": "chat.completion",
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
                ],
            }
        )

    def bundle(self, task: str, architecture: str = "single_llm", *, test: bool = False) -> dict:
        """Build a fresh task and deterministic guide with bounded, single-document inputs."""
        if task not in self.tasks:
            raise ValueError("Unsupported workshop dataset")
        if task == RAG:
            options = {"include_test": test}
        else:
            n = self.split_size(task)
            options = {
                "generation_backend": "openrouter",
                "optimization_method": "direct_dea",
                "num_train": n,
                "num_validate": n,
                "num_test": n if test else 0,
            }
            if task == "dea:custom":
                if self.csv_digest != self._csv_digest():
                    raise ValueError("The assigned dataset changed after the workshop was created.")
                options["input_csv"] = self.dea_csv
            if self.mode == "real" and os.getenv("DEA_EMBEDDING_BACKEND") != "hf":
                raise ValueError("Use DEA_EMBEDDING_BACKEND=hf for local embeddings in the metered workshop.")
            if architecture == "native":
                raise ValueError("Native DEA dispatches through a separate client. Choose a metered architecture.")
        bundle = load_task_bundle(task, ".", options)
        if architecture not in CALLS or not applicable_architectures(bundle)[architecture].ok:
            raise ValueError(f"Architecture unavailable for {task}: {architecture}")
        result = apply_architecture(bundle, architecture)
        if task != RAG:
            result["guide"].set_trace_bench_context(mode=self.mode)
        return result

    @staticmethod
    def split_size(task: str) -> int:
        """Return the common train, validation and test size for this exercise."""
        return 6 if task == RAG else 1 if task == "dea:demo" else 3

    def estimate(self, task: str, arch: str, method: str, batch: int, candidates: int) -> dict[str, int]:
        """Worst case for one intervention including the full validation split."""
        if task not in self.tasks or arch not in CALLS or method not in METHODS:
            raise ValueError("Unknown task, method or architecture")
        size = self.split_size(task)
        if type(batch) is not int or not 1 <= batch <= size or type(candidates) is not int or candidates < 1:
            raise ValueError(f"Choose a batch of 1–{size} and at least one candidate.")
        optimize = method != "evaluate"
        return {
            "rag": CALLS[arch] * (size + (batch * (1 + candidates) if optimize else 0)),
            "optimizer": candidates if optimize else 0,
        }

    def run(
        self,
        task: str,
        arch: str,
        *,
        parent: int | None = None,
        method: str = "evaluate",
        hypothesis: str = "",
        targets: list[str] | None = None,
        trace: str = "off",
        batch: int = 1,
        sampling: str = "sequential",
        candidates: int = 1,
        feedback: str | FeedbackPolicy = "never",
        selection: str | SelectionPolicy = "never",
        gate: HumanGate | None = None,
        freeze: bool = False,
    ) -> dict:
        """Run one budgeted development step or seal the exercise and compare on held-out cases."""
        with self.lock:
            history = self.trials()
            frozen = [t for t in history if t["kind"] == "test"]
            for attempt in frozen:
                if (not freeze or attempt["status"] not in {"failed", "interrupted"}
                        or (task, arch, parent) != (attempt["task"], attempt["architecture"], attempt["parent"])
                        or any(k in attempt for k in ("baseline", "scores", "score"))):
                    raise ValueError("The pair has already frozen its final candidate.")
                with self.db() as db:
                    if db.execute("select 1 from calls where trial=? and role='test'", (attempt["id"],)).fetchone():
                        raise ValueError("The frozen candidate has already dispatched a test call.")
            complete = [t for t in history if t["task"] == task and t["status"] == "complete"]
            prior = next((t for t in complete if t["id"] == parent), None)
            if not complete and self.limits["test"] < self.split_size(task) * 4:
                raise ValueError("The protected test reserve must cover the baseline and a three-call agent.")
            if parent is not None and prior is None:
                raise ValueError("Choose a completed parent for this dataset.")
            if not complete and (method != "evaluate" or arch != "single_llm" or freeze):
                raise ValueError("First evaluate the common single_llm baseline.")
            if complete and prior is None:
                raise ValueError("Choose a parent for this trial.")
            if prior and not hypothesis.strip() and not freeze:
                raise ValueError("Record a hypothesis before launching the intervention.")
            if freeze and (not prior or arch != prior["architecture"]):
                raise ValueError("Freeze the selected parent's architecture.")
            if method == "OptoPrimeV2" and trace != "native":
                raise ValueError("OptoPrimeV2 requires the native Trace graph.")
            if trace not in TRACES or sampling not in BATCHES:
                raise ValueError("Unsupported trace or batch policy")
            fp = feedback if isinstance(feedback, FeedbackPolicy) else FeedbackPolicy(feedback)
            sp = selection if isinstance(selection, SelectionPolicy) else SelectionPolicy(selection)
            if (fp.mode != "never" or sp.mode != "never") and gate is None:
                raise ValueError("Connect a reviewer for the selected human policy.")
            cost = self.estimate(task, arch, method, batch, candidates)
            bundle = self.bundle(task, arch, test=freeze)
            model = bundle["param"]
            params = [p for p in model.parameters() if p.trainable]
            state = {**param_values(params), "memory": ""}
            restored = {}
            if prior:
                previous = prior["state"]
                solver_names = ("system_prompt", "solver_prompt", "writer_prompt")
                for name, initial in state.items():
                    source = name
                    if name in solver_names and name not in previous:
                        source = next((k for k in solver_names if k in previous), name)
                    if source in previous and type(previous[source]) is type(initial):
                        state[name] = previous[source]
                        restored[name] = source
            if any(_encode(t["state"]) != _encode(state) for t in frozen):
                raise ValueError("The frozen candidate cannot be changed during recovery.")
            targets = list(state) if targets is None else targets
            if method == "OptoPrimeV2" and "memory" in targets:
                raise ValueError("Select agent nodes for OptoPrimeV2; use feedback search to train memory.")
            if set(targets) - state.keys() or (method != "evaluate" and not targets):
                raise ValueError("Select trainable targets belonging to this architecture.")
            reference = None
            if freeze:
                with self.db() as db:
                    cached = db.execute("select data from reference where task=?", (task,)).fetchone()
                reference = json.loads(cached[0]) if cached else None
                identical = arch == complete[0]["architecture"] and state == complete[0]["state"]
                cost = {
                    "test": len(bundle["test_dataset"]["inputs"])
                    * ((0 if reference is not None else 1) + (0 if identical else CALLS[arch]))
                }
            balance = self.balance()
            if any(n > balance[r]["remaining"] for r, n in cost.items()):
                raise BudgetExceeded(f"Maximum {cost} exceeds remaining calls {balance}")
            row = {
                "id": len(history) + 1,
                "task": task,
                "architecture": arch,
                "parent": parent,
                "restored_from_parent": restored,
                "hypothesis": hypothesis,
                "method": method,
                "targets": targets,
                "trace": trace,
                "batch": batch,
                "sampling": sampling,
                "candidates": candidates,
                "feedback": asdict(fp),
                "selection": asdict(sp),
                "maximum": cost,
                "kind": "test" if freeze else "trial",
                "status": "started",
                "state": state,
            }
            with self.db() as db:
                db.execute("insert into trials values (?,?)", (row["id"], _encode(row)))
            try:
                self._execute(row, bundle, complete, fp, sp, gate, reference)
                row["status"] = "complete"
            except BaseException as exc:
                row.update(status="failed", error=type(exc).__name__)
                raise
            finally:
                with self.db() as db:
                    row["actual"] = dict(
                        db.execute("select role,count(*) from calls where trial=? group by role", (row["id"],))
                    )
                    db.execute("update trials set data=? where id=?", (_encode(row), row["id"]))
            return row

    def _execute(
        self,
        row: dict,
        bundle: dict,
        history: list[dict],
        fp: FeedbackPolicy,
        sp: SelectionPolicy,
        gate: HumanGate | None,
        reference: list[dict] | None,
    ) -> None:
        """Score every candidate on the same batch, then validate only the selected state."""
        test = row["kind"] == "test"
        role = "test" if test else "rag"
        state = row["state"]
        by_id = {r["id"]: r for r in history}
        ancestry = []
        ancestor = row["parent"]
        while ancestor is not None:
            previous = by_id[ancestor]
            ancestry.append(previous["score"])
            ancestor = previous["parent"]
        ancestry.reverse()
        step = len(ancestry)
        outputs = []

        def evaluate(b: dict, values: dict, split: str, indices: list[int], trace: str = "off") -> list[dict]:
            """Run bounded inference and record per-question scores and the graph for training."""
            model, guide = b["param"], b["guide"]
            set_param_values(model.parameters(), values)
            calls = 0

            def agent(messages: list[dict]) -> Any:
                """Attach the candidate's retained memory before metered generation."""
                nonlocal calls
                calls += 1
                if values["memory"]:
                    messages = [dict(m) for m in messages]
                    messages[0]["content"] += "\nRetained memory:\n" + values["memory"]
                return self._call(row["id"], role, messages)

            model.llm = agent
            ds = b[split + "_dataset"]
            results = []
            for i in indices:
                x, info = ds["inputs"][i], ds["infos"][i]
                calls = 0
                output, graph = _forward(model, x, trace)
                if split == "train" and row["method"] == "OptoPrimeV2" and len(outputs) < row["batch"]:
                    outputs.append(output)
                score, fb = guide.get_feedback(x, output.data, info)
                if not math.isfinite(float(score)):
                    raise ValueError("The guide returned a non-finite score.")
                item = {
                    "quality": float(score),
                    "calls": calls,
                    "case": info["id"] if isinstance(info, dict) else info[0]["task_id"],
                    "score": float(score) - self.call_penalty * calls,
                    "metrics": guide.get_score_dict(x, output.data, info),
                }
                if split == "train":
                    item.update(feedback=str(fb), graph=graph)
                results.append(item)
            return results

        if test:
            indices = list(range(len(bundle["test_dataset"]["inputs"])))
            baseline = history[0]
            row["baseline"] = (
                reference
                if reference is not None
                else evaluate(self.bundle(row["task"], test=True), baseline["state"], "test", indices)
            )
            identical = row["architecture"] == baseline["architecture"] and state == baseline["state"]
            row["scores"] = row["baseline"] if identical else evaluate(bundle, state, "test", indices)
        else:
            if row["method"] != "evaluate":
                size = len(bundle["train_dataset"]["inputs"])
                rng = random.Random(row["parent"])
                ids = list(range(size))
                if row["sampling"] == "shuffle":
                    rng.shuffle(ids)
                elif row["sampling"] == "with replacement":
                    ids = rng.choices(ids, k=row["batch"])
                ids = ids[: row["batch"]]
                samples = evaluate(bundle, state, "train", ids, row["trace"])
                observation = [
                    {
                        k: v
                        for k, v in s.items()
                        if k in ("case", "score", "graph") or (k == "feedback" and row["method"] != "score search")
                    }
                    for s in samples
                ]
                proposal = {
                    "targets": {k: state[k] for k in row["targets"]},
                    "observations": observation,
                    "hypothesis": row["hypothesis"],
                }
                scores = [mean(s["score"] for s in samples)]
                pool = [state]
                if fp.should_ask(step - 1, ancestry, scores[0]):
                    answer, decision = gate.request("feedback", proposal.copy(), step=step, default="")
                    proposal["human_feedback"] = answer
                    row["human_feedback"] = {"answer": answer, "source": decision.source}
                row["training"] = [samples]
                context = {"role": "user", "content": _encode(proposal)}
                opt = None
                if row["method"] == "OptoPrimeV2":
                    from opto.optimizers import OptoPrimeV2
                    from opto.trainer.utils import batchify

                    def optimizer_client(messages: list[dict], **kwargs: Any) -> Any:
                        """Append the displayed graph to OptoPrime's own problem description."""
                        return self._call(row["id"], "optimizer", [*messages, context], json_reply=False)

                    parameters = [
                        p for p in bundle["param"].parameters() if str(p.name).split(":", 1)[0] in row["targets"]
                    ]
                    opt = OptoPrimeV2(parameters, llm=optimizer_client, log=False)
                    opt.zero_feedback()
                    opt.backward(batchify(*outputs), _encode(proposal))
                for _ in range(row["candidates"]):
                    if opt is None:
                        reply = self._call(
                            row["id"],
                            "optimizer",
                            [
                                {
                                    "role": "system",
                                    "content": "Propose an improved assignment of the supplied targets. "
                                    "Return only a JSON object with target names and values of their original types.",
                                },
                                context,
                            ],
                        )
                        changes = json.loads(reply.choices[0].message.content)
                    else:
                        set_param_values(bundle["param"].parameters(), state)
                        update = opt.propose()
                        opt.project(update)
                        changes = {str(p.name).split(":", 1)[0]: v for p, v in update.items()}
                    if (
                        not isinstance(changes, dict)
                        or set(changes) - set(row["targets"])
                        or any(type(v) is not type(state[k]) for k, v in changes.items())
                    ):
                        raise ValueError("The optimizer returned invalid target names or types.")
                    if "top_k" in changes and not 1 <= changes["top_k"] <= 5:
                        raise ValueError("top_k must be between 1 and 5.")
                    candidate = {**state, **changes}
                    result = (
                        row["training"][pool.index(candidate)]
                        if candidate in pool
                        else evaluate(bundle, candidate, "train", ids)
                    )
                    pool.append(candidate)
                    scores.append(mean(s["score"] for s in result))
                    row["training"].append(result)
                chosen, decision = choose_candidate(gate, sp, pool, scores, step=step, is_final=True)
                row.update(
                    chosen=chosen,
                    candidate_scores=scores,
                    candidate_states=pool,
                    chosen_by=decision.source if decision else "auto",
                )
                state = row["state"] = pool[chosen]
            reuse = next(
                (r for r in history if r["architecture"] == row["architecture"] and r["state"] == state), None
            )
            if reuse:
                row["validation_from"] = reuse["id"]
                row["scores"] = reuse["scores"]
            else:
                row["scores"] = evaluate(
                    bundle, state, "validate", list(range(len(bundle["validate_dataset"]["inputs"])))
                )
        row["score"] = mean(s["score"] for s in row["scores"])

    def seed_pair(self, directory: Path) -> Path:
        """Provision an unused pair DB from an instructor's baseline-only validation and test run."""
        with self.lock:
            trials = self.trials()
            if (
                len(trials) != 2
                or trials[0]["kind"] != "trial"
                or trials[1]["kind"] != "test"
                or trials[1]["parent"] != trials[0]["id"]
                or any(t["status"] != "complete" for t in trials)
            ):
                raise ValueError("Prepare only the common baseline, then freeze it before seeding pairs.")
            base, final = trials
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / "workshop.sqlite"
            # Exclusive creation protects existing submissions even with simultaneous provisioning.
            with path.open("xb"):
                pass
            try:
                with self.db() as src, closing(sqlite3.connect(path)) as dst, dst:
                    for (ddl,) in src.execute("select sql from sqlite_master where type='table'"):
                        dst.execute(ddl)
                    dst.execute(
                        "insert into config values (1,?)", src.execute("select value from config").fetchone()
                    )
                    dst.execute("insert into trials values (?,?)", (base["id"], _encode(base)))
                    dst.execute("insert into reference values (?,?)", (base["task"], _encode(final["baseline"])))
                    dst.executemany(
                        "insert into calls values (?,?,?,?)",
                        src.execute(
                            "select case when role='test' then 0 else trial end,role,payload,usage from calls"
                        ),
                    )
            except BaseException:
                path.unlink()
                raise
            return path

    def export(self) -> Path:
        """Write the pair's results and optimizer inputs for the assignment submission."""
        with self.lock:
            rows = [{**t, "optimizer_requests": self.requests(t["id"])} for t in self.trials()]
            with self.db() as db:
                for row in rows:
                    row["provider_usage"] = [
                        {"role": role, "usage": json.loads(usage) if usage else None}
                        for role, usage in db.execute(
                            "select role,usage from calls where trial=? order by rowid", (row["id"],)
                        )
                    ]

            path = self.directory / "results.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "mode": self.mode,
                        "models": self.models,
                        "call_penalty": self.call_penalty,
                        "dataset_sha256": self.csv_digest,
                        "input_bytes": self.inputs,
                        "output_tokens": self.outputs,
                        "budget": self.balance(),
                        "trials": rows,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            tmp.replace(path)
            return path
