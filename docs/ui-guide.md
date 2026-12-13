# Gradio UI Guide

Trace-Bench ships a Gradio web interface for launching runs, browsing results,
and inspecting individual jobs -- all without touching the command line after
the initial launch.

## Launch

```bash
trace-bench ui --runs-dir runs
```

Options:

| Flag | Default | Purpose |
|------|---------|---------|
| `--runs-dir` | `runs` | Root directory that holds run output folders |
| `--tasks-root` | auto-detected | Path to benchmark task definitions |
| `--share` | `False` | Publish an authenticated, read-only snapshot of run counts |
| `--port` | Gradio default | Override the server port |

The local operator UI has six built-in tabs. Browse Runs, Job Inspector and Compare
share the selected run. Optimisation setup reads the configuration from Launch Run.
Human review receives requests from the current browser's live session.

The operator interface binds to loopback, including in Colab. Use the private
kernel port proxy as in the [DEA notebook](../notebooks/10_dea_openrouter.ipynb).
Explicit `--share` requires `TRACE_BENCH_UI_PASSWORD` for the `reviewer`
account. The shared view omits all launch, file, TensorBoard and custom tab controls.
Local saves create a new YAML or JSON file directly inside the configs directory.

---

## Launch Run

Start with `configs/smoke.yaml` for an offline stub check. The **config source**
radio controls what runs. Picker and upload read the selected file. Building a
configuration or editing the draft activates **editor**. Saving creates a new
file in the repository's configs directory. The directory control in the
upload panel only changes where the picker looks for files.

**Build from tasks and trainers** creates a fresh draft. Search for tasks by
name. The default suites include LLM4AD, internal tasks, Trace examples,
VeriBench and HF. Choose **hf** for BBEH and QA, **dea** for document tasks
or **terminal_bench** for Harbor. Switching suites preserves the selection.
Check applicability under **Architectures and discovery** before building.

| Builder control | Effect |
| --- | --- |
| Seeds | Distinct integers separated by commas. The run matrix expands every task and trainer variant over its seeds. |
| Steps and batch size | Apply to PrioritySearch, GEPA and OptimizeAnything. Other trainers use their own options in YAML. |
| Candidates and proposals | Separate PrioritySearch controls. A proposal is an optimizer request. A candidate is a state the search explores. |
| Train, validation, test | HF and DEA only. Blank inherits dataset defaults. An explicit test size of zero excludes the test split. DEA requires validation. |
| Model | The builder writes the provider, endpoint and model into YAML. Choose Ollama with an installed `ollama_chat/model:tag` for a local optimizer. |

Set per-task options in `eval_kwargs`. DEA can use separate generation,
embedding and judging services. Terminal-Bench needs its own Harbor model
and environment in real mode. A local optimizer alone cannot make these
services local. For the RAG research team, held-out scoring is disabled
unless `include_test: true` is set.

**Preview plan** resolves the active source, overrides, job count, seeds,
trainer budgets and requested split sizes without constructing a task or
calling a model. It cannot verify optional backends, dataset availability,
the actual number of calls or the price. Check the mode before pressing **Run**.

| Run control | Effect |
| --- | --- |
| Mode | Inherit the active file or draft, or override with `stub` or `real`. New drafts default to `stub`. |
| Workers | Zero inherits the configuration. The builder starts with one worker. |
| Provider override | Explicitly replace the provider, base URL and model for this launch. A separate `llm.dspy_model` is retained. |
| Key | Optional with a provider override. Prefer server environment variables. UI launches serialize and restore provider environment variables after execution. Keep the operator UI private. |
| Timeout | Blank inherits the configuration. The fallback is 600 seconds in real mode and zero in stub mode. Explicit zero disables the timeout. |
| Resume policy and force | Use `auto`, `failed` or `none`. Force reruns all jobs. |
| Logger | Replaces the logger for every trainer. |
| Task root | Shared by discovery, architecture checks, launch and resume. |

The run log and first eight job changes appear after completion. For an
interrupt, use the host terminal or notebook. The shared run selector follows
the completed run. It never uses the newest sibling as a substitute for a failed launch.

## Browse Runs

Use **Refresh runs** after an external run finishes. Select a run by its path
relative to `runs_dir`. Filters apply to the job table. The leaderboard covers
the full run and reports the best seed for each configuration. Use **Compare**
to inspect spread across seeds. Expand **Config & metadata** for the saved
configuration, environment, summary, manifest and file index.

The TensorBoard panel shows a command and can start the local server.
**Resume selected run** uses the saved mode, model and configuration, including
any real provider calls. In-place resume preserves the selected directory,
including nested runs. Creating a new run writes under the shared runs directory.

## Job Inspector

The job list follows the selected run. Choose a task, trainer, seed and ID.
The first table compares **initial → final** on matching examples from the
displayed split. The bars show signed score changes, including regressions.
Expand a shortened ID to see the full identifier. A job can keep the initial
state even when the table shows a change.
Review the evaluation split, example counts, selection rule, scores, token
scope and warnings. For PrioritySearch the panel also shows recent candidate
validation lines when present in the log tail. A completed step can produce no
usable proposals. Check the evaluation and the actual states before concluding
that a score change reflects learning.

Expand the details for per-example results, paired statistics and checks in
`artifacts/evaluation.json`, initial, best and final states, recent state history,
job metadata, results, events and captured output.

## Compare

Each bar is one job. The **final** view shows the last evaluated score minus
the initial score. **Retained** uses the selected score instead. A negative
final change can coexist with zero retained change if the runner keeps the
initial state. For a component metric the chart compares initial and final
values. Select **Lower is better** for a loss. Positive gain then means a decrease.

Use **Additional runs** to put separate experiments on the chart. The other
panels still use the primary run. Bars scale separately by task, evaluation
split and selection rule. Read the numeric values and inspect the variant
before comparing. A training fallback, validation result and held-out test
answer different questions. Test scores appear separately. Missing, failed
and non-finite pairs are excluded from gains and counted.

- **Spread over seeds** reports final changes and score uncertainty by configuration.
- **Pareto fronts** compare the selected objectives within a task, split and evaluation settings. Mark the costs to minimize. Different token accounting scopes stay separate when tokens are an objective.
- **Compare examples across jobs** shows B minus A for the same task and split.
  The button names the unit, such as documents for DEA, instances for LLM4AD,
  questions for BBEH or queries for RAG. Other tasks default to examples.
  Expand **Paired statistics** for uncertainty estimates. Only legacy external
  jobs without IDs on both sides can be paired by position. The table flags this.

## Where to find live logs (filesystem)

While a run is in progress:

- **events.jsonl** -- each job appends structured JSON events as they happen.
  Tail this file for real-time progress.
- **stdout.log** -- captured standard output per job.
- **summary.json** and **results.csv** -- written/updated at the run level
  after each job completes.

```bash
# Watch events for a specific job
tail -f runs/<run_id>/jobs/<job_id>/events.jsonl
```

---

## Comparing architectures

In the builder, open **Architectures and discovery** and press **Check
applicability**. The table shows which generic architectures apply (`single_llm`, `harness`, `langgraph3`) and why the others
do not. **Build configuration** then adds one task entry per applicable
(task, architecture) pair and lists the skipped pairs as comments. The
*Optimisation setup* task list includes each configured architecture. See
[Generic architectures](architectures.md).

---

## Optimisation setup and Human review

1. Choose or build a config in **Launch Run**. In **Optimisation setup**, use
   **List tasks** to pick a task and architecture, or go straight to **Load
   targets** for the first task. Loading can fetch task data. Expand the table
   to see descriptions and initial values. Tick the prompts, code or other
   parameters the optimizer may change.
2. For a benchmark, choose **Apply targets to draft**, then **Preview plan**
   and **Run** in Launch Run. This copies the effective configuration into
   the editor with `trainable_params` on that task across trainers and seeds.
   The original file stays unchanged. Reload targets after editing the config.
   Keep trainer-specific restrictions in the editor when variants differ.
3. For an interactive training session, set the step, candidate and batch
   counts and review policies, then choose **Start session**. It uses a fresh
   agent, the displayed mode, provider, architecture and task scoring. A single
   trainer can specify OptoPrime, OptoPrimeV2 or OPROv2 and optimizer options.
   Otherwise live Ollama sessions default to OptoPrime for JSON proposals.
   Other models use the task default. Benchmark trainers, seeds, timeouts,
   Pareto selection and held-out evaluation apply in Launch Run.
4. In **Human review**, answer feedback requests or enter a shortlisted
   candidate index. You can also accept the draft. The default policies are
   automatic. Selection requires at least two distinct, finite-scoring
   candidates. Unanswered requests use their default after 15 minutes.
   **Cancel session** releases a pending request and stops between calls.
   Keep the same browser tab open while working.

The training batch scores compare each proposal with the current parameters
on the same examples. The current values are candidate zero. Check the chosen
index and score to distinguish a gain from a tie or a discarded proposal.
A local session writes `hitl/<session>/result.json` under the runs directory
and appends requests and decisions to `decisions.jsonl` when review occurs.
Use the [replay settings](config-reference.md) to compare recorded feedback
across seeds. A benchmark never pauses to ask for a live choice.

### Attach an existing notebook session

Notebook 11 supplies its own agent, budget, scoring controls, sample output,
callback and gate to the two built-in tabs. The first browser to load this
private app owns the review. The notebook's **Show benchmark config** uses
the attached gate's log path. Run the human session before replaying that log.

```python
from trace_bench.ui import build_ui

demo = build_ui(
    "runs",
    session_setup=dict(task_id=task_id, param=agent, on_start=start),
    review_gate=gate,
)
demo.launch(share=False, prevent_thread_lock=True)
```

Additional plugins can still use `register_ui_tab` or `extra_tabs`. A builder
with the same title replaces that tab. Supply both builders when replacing
the setup and review workflow. Disabling plugin discovery keeps all six
built-in tabs. Notebook 11 uses `build_ui(workshop=workshop)` to show only
Trial, Human review and Trial history. It shares the comparison table and
review controls while keeping the pair's gate, quotas and frozen test separate.

The tabs need Gradio >= 5.23 to launch (5.20 fails on the API schema of JSON
components). Behind an HTTP proxy, add `127.0.0.1,localhost` to `NO_PROXY`.

---

## Real local validation

The opt-in matrix in `tests/test_live_ollama.py` runs one PrioritySearch
step and one interactive step per case, each with a single proposal.
Two additional cases exercise the local session's default optimizer. Provide a locally
installed Ollama model tag. Use an isolated environment without credentials
because LLM4AD candidates execute Python with the runner's normal permissions.

```bash
export TRACE_BENCH_LIVE_OLLAMA='your-installed-model:tag'
export PYTHON_DOTENV_DISABLED=1
python -m pytest -q -s tests/test_live_ollama.py
```

Ollama must be listening on loopback port 11434. Use the supported OpenTrace
revision, cached HF datasets, the local RAG corpus (`TRACE_BENCH_RAG_DATA`),
and a local DEA checkout (`DEA_REPO_ROOT`) with an available HF embedding model.
The DEA demo redirects its generation endpoint to local Ollama only inside the
test. The RAG case replays retrieval observations and uses one case per split.
VeriBench allows heuristic scoring. Formal proof verification requires Lean.

To include Terminal-Bench, set `TRACE_BENCH_HARBOR_TASK` to an absolute path
to a trusted local Harbor task. The CLI on `PATH` must have compatible dependencies,
import access to Trace-Bench, Docker and a Docker-visible pytest temporary directory.
A separate Harbor environment can resolve conflicting LiteLLM requirements.

The checks require a real response, a changed candidate and finite scores.
The numeric, two-parameter sum, single-node Trace and convex checks require
a retained gain. Other tasks can tie or reject a worse proposal. Some cases
request structured JSON proposals from the model. A single example cannot
establish model quality. These tests run outside the
notebook 11 student lab and do not use its budget or reserved test documents.

## Related

- Notebook walkthrough: `notebooks/04_gradio_ui.ipynb`
- [Config Reference](config-reference.md) -- YAML schema and matrix semantics
- [Result Analysis](result-analysis.md) -- deeper analysis workflows
