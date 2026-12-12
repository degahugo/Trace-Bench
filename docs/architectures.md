# Generic architectures: compare agent designs on the same task

A task bundles an agent (`param`), its data and its guide. The key
`eval_kwargs.architecture` keeps the task's data, guide and objective and
replaces only the agent:

| `architecture` | What runs | Trainable |
|---|---|---|
| `native` (default) | the task's own agent | its own parameters |
| `single_llm` | one LLM call (the task's tools, if any, are queried with the input) | `system_prompt` |
| `harness` | plan → research (tools, no LLM) → solve → review, each step a `@trace.bundle` of an `@trace.model` | `planner_prompt`, `solver_prompt`, `reviewer_prompt` |
| `langgraph3` | the same roles orchestrated by a compiled LangGraph `StateGraph` (`pip install langgraph`) | the same three prompts |

```yaml
tasks:
  - id: hf:hotpot_qa                                  # native
  - id: hf:hotpot_qa
    eval_kwargs: {architecture: single_llm}
  - id: dea:demo
    eval_kwargs: {architecture: langgraph3}
```

The solver (and `single_llm`) starts from the task's own instruction, so every
architecture starts from the same point. The architectures reuse the native
agent's LLM client (model, provider options), and `mode: stub` replaces it with
the offline stand-in as for native agents. `aggregate.csv` keeps each
architecture apart (`variant` includes `task.architecture=...`).

## When does an architecture apply?

`trace_bench.architectures.applicable_architectures(bundle)` answers for each
name, with the reason when it does not apply. Use **Check applicability** in *Launch Run*. After building the configuration,
select the task and architecture in *Optimisation setup* to see that agent’s targets.

1. **Declared**: the task sets `bundle["task_contract"]`, a `TaskContract`, or a
   string giving the reason why only its native agent applies.
2. **Inferred** when the agent is a Trace model with a runtime `llm`, at least
   one trainable text parameter (the instruction), and text inputs (`str`, or
   an object with `question` and `context`).
3. Otherwise not applicable, for example when the trainable parameter *is* the
   solution (LLM4AD programs, numeric parameters): there is no agent to replace.

On the tasks shipped with Trace-Bench: every `hf:` task, `internal:multiobjective_gsm8k`
(inferred), `internal:rag_research_team` and `dea:*` with OpenRouter generation
(declared) accept the three architectures; DEA with the bridge or a tool target,
LLM4AD, and the numeric/code `internal:` and `trace_examples:` tasks keep their
native agent, with the reason shown.

## Declaring a contract (task authors)

```python
from trace_bench.architectures import TaskContract

bundle["task_contract"] = TaskContract(
    instruction="Write a short cited note.",   # starting system prompt
    render=lambda x: x["question"],              # task input -> text (default: as_text)
    parse=str.strip,                             # final text -> what the guide scores (default: last "Answer:" line)
    tools={"search": lambda query: "..."},       # evidence lines for the writer (no LLM)
    split=None, pack=None,                       # batched inputs: split(x) -> items, pack(x, answers, runs) -> output
    llm=None,                                    # client for the architectures (default: param.llm)
)
```

DEA declares `split`/`pack` (one document per row, the native output format,
with each item's LLM calls, time and usage) and an OpenRouter client; the RAG
research team declares its three specialists' searches as `tools`.

## Adding an architecture

`register_architecture(name, cls, requires=("package",))`: `cls(llm, contract)`
must be a Trace model (`parameters()`, call returns a node). Class members of an
`@trace.model` must be functions: keep settings in module constants.
