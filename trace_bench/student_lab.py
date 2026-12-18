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
    Decision,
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
from trace_bench.stats import paired_evaluations
from trace_bench.usage import BudgetExceeded

RAG = "internal:rag_research_team"
TASKS = (RAG, "dea:demo", "dea:arxiv", "dea:bigsurvey", "dea:latex", "dea:multilexsum", "dea:patent")
TRACES = ("off", "native", "otel") + (("sysmon", "native+sysmon") if hasattr(sys, "monitoring") else ())
METHODS = ("evaluate", "feedback search", "score search", "OptoPrimeV2")
BATCHES = ("sequential", "shuffle", "with replacement")
CALLS = {"single_llm": 1, "harness": 3, "langgraph3": 3, "native": 3}
TARGET_BYTES = 8192


def _encode(value: Any) -> str:
    """Serialize a payload identically for the wire, history and UI."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _unique_targets(pairs: list[tuple[str, Any]]) -> dict:
    """Reject ambiguous JSON updates instead of accepting the last duplicate key."""
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate optimizer target.")
    return dict(pairs)


def _receipt(decision: Decision) -> dict:
    """Keep provenance without duplicating document text or exposing responder errors."""
    return {
        "id": decision.request_id,
        "status": decision.status,
        "source": decision.source,
        "latency_s": decision.latency_s,
        "edited": decision.edited,
        "draft": decision.draft,
    }


def compare_cases(before: list[dict], after: list[dict]) -> dict:
    """Keep the workshop export format and add quality and call deltas to matched scores."""
    def evaluation(rows: list[dict]) -> dict:
        """The trial protocol already selects validation or the frozen test for both sides."""
        return {"dataset": "trial", "example_ids": [r["case"] for r in rows],
                "per_example": [r["score"] for r in rows]}

    try:
        result = paired_evaluations(evaluation(before), evaluation(after), include_cases=True, descriptive_only=True)
    except ValueError as exc:
        raise ValueError(f"Both trials must have the same distinct cases ({exc}).") from exc
    if result["n_dropped"]:
        raise ValueError("Both trials must have finite scores for all cases.")
    reference = {r["case"]: r for r in before}
    matched = {r["case"]: r for r in result["cases"]}
    pairs = []
    for current in after:
        old = reference[current["case"]]
        pairs.append(
            {
                **matched[current["case"]],
                "quality_gain": current["quality"] - old["quality"],
                "call_change": current["calls"] - old["calls"],
            }
        )
    return {"cases": pairs, "gain": mean(p["gain"] for p in pairs),
            **{key: result[key] for key in ("wins", "ties", "losses")}}


def _batch_indices(size: int, batch: int, sampling: str, seed: int, offset: int) -> list[int]:
    """Use one deterministic schedule for both the preview and the actual trial."""
    rng = random.Random(seed)
    if sampling == "with replacement":
        return rng.choices(range(size), k=batch)
    ids = list(range(size))
    if sampling == "shuffle":
        rng.shuffle(ids)
    return [ids[(offset + i) % size] for i in range(batch)]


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
        rag: int | None = None,
        optimizer: int | None = None,
        reserve: int = 24,
        rag_input: int | None = None,
        optimizer_input: int = 65536,
        rag_output: int | None = None,
        optimizer_output: int = 3072,
        call_penalty: float = 0.01,
        dea_csv: Path | None = None,
        transport: Callable[..., Any] | None = None,
        j7: bool = False,
        revision: str = "",
    ) -> None:
        # The original lab's total includes the reserve. Keep its saved configuration unchanged.
        if type(j7) is not bool or not isinstance(revision, str):
            raise ValueError("Expected a J7 flag and a build revision string.")
        if rag is None:
            rag = 360 + reserve if j7 and type(reserve) is int else 96
        if optimizer is None:
            optimizer = 30 if j7 else 8
        if rag_input is None:
            rag_input = 131072 if j7 else 32768
        if rag_output is None:
            rag_output = 4096 if j7 else 1024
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
        self.j7 = j7
        self.revision = revision
        if j7:
            self.tasks = ("dea:custom" if self.dea_csv else "dea:demo",)
            if reserve < 2 * CALLS["harness"] * self.split_size(self.tasks[0]):
                raise ValueError("Reserve enough test calls for two harnesses.")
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
        identity = [mode, self.limits, self.inputs, self.outputs, self.models, call_penalty, self.csv_digest]
        if j7:
            self.fingerprint = self._preflight()
            identity.extend(["j7-v1", revision, self.fingerprint])
        config = _encode(identity)
        with self.db() as db:
            db.execute("create table if not exists config (id integer primary key, value text)")
            db.execute("insert or ignore into config values (1,?)", (config,))
            if db.execute("select value from config").fetchone()[0] != config:
                raise ValueError("This pair already has a different configuration, dataset or build.")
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

    def _preflight(self) -> str:
        """Check the assigned split privately, including the last row, before any paid call."""
        task = self.tasks[0]
        try:
            bundle = self.bundle(task, "harness", test=True)
        except (ValueError, OSError) as exc:
            raise ValueError("Check the assigned DEA split, unique IDs, inputs and embedding backend.") from exc
        contract = bundle["param"].contract
        digest = hashlib.sha256()
        package = Path(__file__).parent
        for name in (
            "student_lab.py",
            "architectures/patterns.py",
            "dea/task.py",
            "dea/data.py",
            "dea/generation.py",
            "dea/evaluation.py",
        ):
            digest.update((package / name).read_bytes())
        if self.mode == "real":
            from trace_bench.dea.runtime import resolve_root

            encoder = os.getenv("DEA_EMBEDDING_MODEL")
            if not encoder or (Path(encoder).is_absolute() and not Path(encoder).is_dir()):
                raise ValueError("Select an installed DEA embedding model.")
            digest.update(encoder.encode())
            root = resolve_root(None, auto_clone=False)
        seen = set()
        for split in ("train", "validate", "test"):
            ds = bundle[split + "_dataset"]
            for x, (ref,) in zip(ds["inputs"], ds["infos"]):
                try:
                    if self.mode == "real" and self.dea_csv:
                        solution = ref.get("dea_solution_path") or ref.get("solution_path")
                        if not solution:
                            raise ValueError("Missing DEA reference")
                        raw = (root / solution).read_bytes()
                        plan = json.loads(raw).get("plan")
                        if not isinstance(plan, list) or not plan or not all(isinstance(s, dict) for s in plan):
                            raise ValueError("Missing DEA plan")
                        digest.update(hashlib.sha256(raw).digest())
                    text = contract.render(contract.split(x)[0])
                except (OSError, ValueError, TypeError, AttributeError) as exc:
                    raise ValueError("Check the assigned DEA sources and reference solutions.") from exc
                normalized = " ".join(text.split()).casefold()
                if not normalized or normalized in seen:
                    raise ValueError("The assignment needs distinct nonempty document inputs.")
                seen.add(normalized)
                digest.update(hashlib.sha256(text.encode()).digest())
                # Reserve room for two bounded state fields plus a generated plan or draft.
                if (
                    len(_encode(text).encode()) + 2 * TARGET_BYTES + 8 * self.outputs["rag"] + 256
                    > self.inputs["rag"]
                ):
                    raise ValueError("Insufficient input byte limit for documents, prompts, memory and drafts.")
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

    def default_objective(self, task: str) -> str:
        """Instruction d'origine de la tâche (optimizer_kwargs.objective). Sert au bouton Reset."""
        
        return self.bundle(task)["optimizer_kwargs"]["objective"]

    def inherited_objective(self, task: str, parent: int | None) -> str:
        """Instruction reçue par un nouvel essai : celle du parent, sinon celle d'origine."""
        for trial in self.trials():
            if trial["id"] == parent and trial["task"] == task and trial.get("objective"):
                return trial["objective"]
        
        return self.default_objective(task)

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

    def final_plan(self, task: str, parent: int) -> dict:
        """Bind the final preview and its cost to a saved candidate and its clean reference."""
        history = self.trials()
        rows = [t for t in history if t["task"] == task and t["kind"] == "trial" and t["status"] == "complete"]
        prior = next((t for t in rows if t["id"] == parent), None)
        if not prior:
            raise ValueError("Choose a completed parent for this dataset.")
        baseline = rows[0]
        if self.j7:
            if prior["architecture"] != "harness":
                raise ValueError("Choose a harness for the final comparison.")
            if not prior.get("harness_base"):
                raise ValueError("Select the initial harness or a memory transfer and its descendants.")
            baseline = next(t for t in rows if t["id"] == prior["harness_base"])
        with self.db() as db:
            sealed = db.execute("select 1 from reference where task=?", (task,)).fetchone()
        same = prior["architecture"] == baseline["architecture"] and prior["state"] == baseline["state"]
        calls = (0 if sealed else CALLS[baseline["architecture"]]) + (0 if same else CALLS[prior["architecture"]])
        return {
            "task": task,
            "parent": parent,
            "baseline_id": baseline["id"],
            "generation": len(history),
            "state": hashlib.sha256(_encode(prior["state"]).encode()).hexdigest(),
            "calls": self.split_size(task) * calls,
        }

    def training_plan(self, task: str, parent: int, batch: int, sampling: str) -> dict:
        """Match siblings by optimization depth. Start the new harness phase on document three."""
        self.estimate(task, "single_llm", "feedback search", batch, 1)
        prior = next(
            (
                r
                for r in self.trials()
                if r["id"] == parent and r["task"] == task and r["kind"] == "trial" and r["status"] == "complete"
            ),
            None,
        )
        if not prior or sampling not in BATCHES:
            raise ValueError("Select a valid training parent and sampling method.")
        seed = prior["steps"]
        offset = prior["cursor"] if sampling == "sequential" else 0
        indices = _batch_indices(self.split_size(task), batch, sampling, seed, offset)
        return {"seed": seed, "indices": indices}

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
        transfer: bool = False,
        objective: str | None = None,
        confirmation: dict | None = None,
    ) -> dict:
        """Run one budgeted development step or seal the exercise and compare on held-out cases."""
        with self.lock:
            if task not in self.tasks:
                raise ValueError("Unsupported workshop dataset")
            if transfer and (not self.j7 or arch != "harness" or method != "evaluate" or freeze):
                raise ValueError("Use memory transfer only when evaluating a J7 harness.")
            if self.j7 and self._preflight() != self.fingerprint:
                raise ValueError("The assigned references, sources, build or encoder changed.")
            history = self.trials()
            frozen = [t for t in history if t["kind"] == "test"]
            for attempt in frozen:
                if (not freeze or attempt["status"] not in {"failed", "interrupted"}
                        or (task, arch, parent) != (attempt["task"], attempt["architecture"], attempt["parent"])
                        or any(k in attempt for k in ("baseline", "scores", "score"))):
                    raise ValueError("The pair has already frozen its final candidate.")
                with self.db() as db:
                    if db.execute("select 1 from calls where trial=? and role='test'", (attempt["id"],)).fetchone():
                        raise ValueError(
                            "The frozen candidate has already dispatched a test call. Contact the instructor."
                        )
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
            if self.j7 and method == "evaluate":
                targets, trace, feedback, selection = [], "off", "never", "never"
                batch, candidates, sampling = 1, 1, "sequential"
            if self.j7 and freeze and method != "evaluate":
                raise ValueError("Submit a saved harness without further optimization.")
            if method == "OptoPrimeV2" and trace != "native":
                raise ValueError("OptoPrimeV2 requires the native Trace graph.")
            if trace not in TRACES or sampling not in BATCHES:
                raise ValueError("Unsupported trace or batch policy")
            fp = feedback if isinstance(feedback, FeedbackPolicy) else FeedbackPolicy(feedback)
            sp = selection if isinstance(selection, SelectionPolicy) else SelectionPolicy(selection)
            if self.j7 and sp.mode == "final":
                raise ValueError("Use each_step for single-step trials. Submit the final parent separately.")
            if self.j7 and sp.mode != "never" and sp.top_k < 2:
                raise ValueError("Human selection requires a shortlist of at least two.")
            if (fp.mode != "never" or sp.mode != "never") and gate is None:
                raise ValueError("Connect a reviewer for the selected human policy.")
            cost = self.estimate(task, arch, method, batch, candidates)
            bundle = self.bundle(task, arch, test=freeze)
            model = bundle["param"]
            params = [p for p in model.parameters() if p.trainable]
            state = {**param_values(params), "memory": ""}
            restored = {}
            harness_base = None
            transferred = False
            if self.j7:
                if objective is None:
                    objective = prior["objective"] if prior else bundle["optimizer_kwargs"]["objective"]
                if not isinstance(objective, str) or not objective.strip() or len(objective.encode()) > 4096:
                    raise ValueError("Use a nonempty optimizer objective up to 4096 bytes.")
                if (
                    prior
                    and prior["architecture"] != arch
                    and not transfer
                    and (prior["id"] != complete[0]["id"] or method != "evaluate" or freeze)
                ):
                    raise ValueError("Evaluate each clean architecture from S₀ or use memory transfer.")
                if arch == "harness":
                    h0 = next((r for r in complete if r.get("harness_base") == r["id"]), None)
                    if transfer:
                        if not h0:
                            raise ValueError("Measure the clean harness from S₀ before transfer.")
                        state = {**h0["state"], "memory": prior["state"]["memory"]}
                        restored = {"memory": "memory"}
                        transferred = True
                    elif prior["id"] == complete[0]["id"] and method == "evaluate":
                        harness_base = h0["id"] if h0 else len(history) + 1
                    else:
                        transferred = prior["transferred"]
                    if transferred:
                        harness_base = h0["id"]
                        if targets is None:
                            targets = [name for name in state if name != "memory"]
                        if "memory" in targets:
                            raise ValueError("Transferred memory is frozen during harness optimization.")
            elif objective is not None:
                raise ValueError("Editable optimizer objectives require a J7 workshop.")
            if prior and not transfer and (not self.j7 or prior["architecture"] == arch):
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
            if len(set(targets)) != len(targets):
                raise ValueError("Select each trainable target only once.")
            if method == "OptoPrimeV2" and "memory" in targets:
                raise ValueError("Select agent nodes for OptoPrimeV2; use feedback search to train memory.")
            if set(targets) - state.keys() or (method != "evaluate" and not targets):
                raise ValueError("Select trainable targets belonging to this architecture.")
            reference = None
            if freeze:
                plan = self.final_plan(task, parent)
                if confirmation is not None and confirmation != plan:
                    raise ValueError("Confirm the saved parent again. The workshop changed.")
                with self.db() as db:
                    cached = db.execute("select data from reference where task=?", (task,)).fetchone()
                reference = json.loads(cached[0]) if cached else None
                cost = {"test": plan["calls"]}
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
            if self.j7:
                # Only training steps from the same phase contribute to HITL timing.
                inherit = prior and not transfer and prior["architecture"] == arch
                row.update(
                    objective=objective,
                    harness_base=harness_base,
                    transferred=transferred,
                    transfer=transfer,
                    decisions={},
                    duplicate_proposals=0,
                    steps=prior["steps"] if inherit else 0,
                    cursor=prior["cursor"] if inherit else (2 if transfer else 0),
                )
                if method != "evaluate":
                    row["schedule"] = self.training_plan(task, parent, batch, sampling)
            if freeze:
                row["baseline_id"] = plan["baseline_id"]
            with self.db() as db:
                db.execute("insert into trials values (?,?)", (row["id"], _encode(row)))
            try:
                self._execute(row, bundle, complete, fp, sp, gate, reference)
                row["status"] = "complete"
            except BaseException as exc:
                if freeze:
                    row.pop("baseline", None)
                    row.pop("scores", None)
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
            if self.j7:
                if previous["transfer"] or previous["architecture"] != row["architecture"]:
                    break
                if previous["method"] != "evaluate":
                    ancestry.append(previous["candidate_scores"][previous["chosen"]])
            else:
                ancestry.append(previous["score"])
            ancestor = previous["parent"]
        ancestry.reverse()
        step = len(ancestry) + int(self.j7)
        outputs = []

        def evaluate(b: dict, values: dict, split: str, indices: list[int], trace: str = "off") -> list[dict]:
            """Run bounded inference and record per-question scores and the graph for training."""
            model, guide = b["param"], b["guide"]
            set_param_values(model.parameters(), values)
            calls = 0
            generations = []

            def agent(messages: list[dict]) -> Any:
                """Attach the candidate's retained memory before metered generation."""
                nonlocal calls
                calls += 1
                if values["memory"]:
                    messages = [dict(m) for m in messages]
                    messages[0]["content"] += "\nRetained memory:\n" + values["memory"]
                reply = self._call(row["id"], role, messages)
                if self.j7:
                    name = ("planner", "solver", "reviewer")[calls - 1] if len(values) > 2 else "single_llm"
                    generations.append(
                        {
                            "role": name,
                            "read": bool(values["memory"]),
                            "finish": getattr(reply.choices[0], "finish_reason", None),
                        }
                    )
                return reply

            model.llm = agent
            ds = b[split + "_dataset"]
            results = []
            for i in indices:
                x, info = ds["inputs"][i], ds["infos"][i]
                calls = 0
                generations = []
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
                    if self.j7:
                        item["output"] = output.data["outputs"][0]["candidate_answer"]
                if self.j7:
                    item.update(
                        generations=generations,
                        memory_reads=sum(g["read"] for g in generations),
                        truncated=any(g["finish"] == "length" for g in generations),
                    )
                results.append(item)
            return results

        if test:
            indices = list(range(len(bundle["test_dataset"]["inputs"])))
            baseline = by_id[row["baseline_id"]]
            row["baseline"] = (
                reference
                if reference is not None
                else evaluate(
                    self.bundle(row["task"], baseline["architecture"], test=True),
                    baseline["state"],
                    "test",
                    indices,
                )
            )
            identical = row["architecture"] == baseline["architecture"] and state == baseline["state"]
            row["scores"] = row["baseline"] if identical else evaluate(bundle, state, "test", indices)
        else:
            if row["method"] != "evaluate":
                size = len(bundle["train_dataset"]["inputs"])
                if self.j7:
                    ids = row["schedule"]["indices"]
                    row["cursor"] += len(ids)
                    row["steps"] += 1
                else:
                    ids = _batch_indices(size, row["batch"], row["sampling"], row["parent"], 0)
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
                }
                if self.j7:
                    proposal["objective"] = row["objective"]
                else:
                    proposal["hypothesis"] = row["hypothesis"]
                scores = [mean(s["score"] for s in samples)]
                pool = [state]
                if fp.should_ask(step - 1, ancestry, scores[0]):
                    answer, decision = gate.request(
                        "feedback",
                        proposal.copy(),
                        step=step,
                        default="",
                        meta={"policy": fp.mode, "trial": row["id"], "parent": row["parent"]},
                    )
                    proposal["human_feedback"] = answer
                    row["human_feedback"] = {"answer": answer, "source": decision.source}
                    if self.j7:
                        row["decisions"]["feedback"] = _receipt(decision)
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
                    kwargs = {"objective": row["objective"]} if self.j7 else {}
                    opt = OptoPrimeV2(parameters, llm=optimizer_client, log=False, **kwargs)
                    opt.zero_feedback()
                    opt.backward(batchify(*outputs), _encode(proposal))
                for _ in range(row["candidates"]):
                    if opt is None:
                        instruction = (
                            "Propose an improved assignment of the supplied targets. "
                            "Return only a JSON object with target names and values of their original types."
                        )
                        if self.j7:
                            example = {name: "A reusable writing rule." for name in row["targets"]}
                            instruction += (
                                " The response must have the top-level keys of the targets object. "
                                f"For example, {_encode(example)}. Never wrap it in a targets object."
                            )
                        reply = self._call(
                            row["id"],
                            "optimizer",
                            [
                                {"role": "system", "content": instruction},
                                context,
                            ],
                        )
                        try:
                            changes = json.loads(
                                reply.choices[0].message.content, object_pairs_hook=_unique_targets
                            )
                        except (TypeError, ValueError, IndexError, AttributeError) as exc:
                            raise ValueError("Invalid optimizer target JSON. Check the selected model.") from exc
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
                    if self.j7 and any(len(_encode(v).encode()) > TARGET_BYTES for v in changes.values()):
                        raise ValueError(f"Each target must fit in {TARGET_BYTES} serialized bytes.")
                    candidate = {**state, **changes}
                    if self.j7 and candidate in pool:
                        row["duplicate_proposals"] += 1
                        continue
                    result = (
                        row["training"][pool.index(candidate)]
                        if candidate in pool
                        else evaluate(bundle, candidate, "train", ids)
                    )
                    pool.append(candidate)
                    scores.append(mean(s["score"] for s in result))
                    row["training"].append(result)

                def describe(candidate: dict) -> dict:
                    """Show reviewers the changed fields and training evidence only."""
                    if not self.j7:
                        return candidate
                    return {
                        "trial": row["id"],
                        "parent": row["parent"],
                        "state": candidate,
                        "changed": [k for k in candidate if candidate[k] != pool[0][k]],
                        "training": [
                            {k: s[k] for k in ("case", "output", "calls", "score", "truncated")}
                            for s in row["training"][pool.index(candidate)]
                        ],
                    }

                chosen, decision = choose_candidate(
                    gate, sp, pool, scores, step=step, is_final=True, describe=describe
                )
                if self.j7 and decision:
                    row["decisions"]["selection"] = _receipt(decision)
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
        if self.j7 and row["parent"]:
            ref = row["baseline_id"] if test else row["harness_base"] if row["transfer"] else row["parent"]
            original = by_id[ref]
            row["changed"] = [k for k in state if state[k] != original["state"].get(k)]
            paired = compare_cases(row["baseline"] if test else original["scores"], row["scores"])
            row["comparison"] = {"reference": ref, **paired}

    def seed_pair(self, directory: Path) -> Path:
        """Provision an unused pair DB from an instructor's baseline-only validation and test run."""
        with self.lock:
            trials = self.trials()
            bases, final = trials[:-1], trials[-1] if trials else {}
            if (
                not bases
                or final["kind"] != "test"
                or final["parent"] != final.get("baseline_id", bases[0]["id"])
                or any(t["status"] != "complete" for t in trials)
                or any(t["kind"] != "trial" or t["method"] != "evaluate" or t.get("transfer") for t in bases)
                or (not self.j7 and len(bases) != 1)
            ):
                raise ValueError("Prepare only the common baseline, then freeze it before seeding pairs.")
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
                    dst.executemany("insert into trials values (?,?)", [(r["id"], _encode(r)) for r in bases])
                    dst.execute("insert into reference values (?,?)", (final["task"], _encode(final["baseline"])))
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
                inherited = dict(db.execute("select role,count(*) from calls where trial=0 group by role"))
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
                        "protocol": "j7-v1" if self.j7 else "standard",
                        "revision": self.revision,
                        "fingerprint": getattr(self, "fingerprint", None),
                        "inherited_calls": inherited,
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
