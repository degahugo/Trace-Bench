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

The UI opens three tabs: **Launch Run**, **Browse Runs**, and **Job Inspector**.

The operator interface binds to loopback, including in Colab. Use the private
kernel port proxy as in the [DEA notebook](../notebooks/10_dea_openrouter.ipynb).
Explicit `--share` requires `TRACE_BENCH_UI_PASSWORD` for the `reviewer`
account. The shared view omits all launch, file, TensorBoard and custom tab controls.
Local saves create a new YAML or JSON file directly inside the configs directory.

---

## Tab 1: Launch Run

![Launch Run Tab](assets/ui-launch-tab.png)

The left panel configures the LLM provider and selects what to run.
The right panel sets execution overrides and shows live results.

### LLM setup

Choose a **provider** (`openai`, `openrouter`, or `custom`). The base URL and
model placeholder update automatically. Leave the key blank to use the
server environment, such as `OPENROUTER_API_KEY`. A manual override updates
the UI process environment and may affect subsequent runs.

### Task and trainer discovery

Click **Discover Tasks** or **Discover Trainers** to populate the checkbox
lists. Use the **bench filter** dropdown (`llm4ad`, `veribench`, etc.) to
narrow the task list. Selected tasks and trainers feed into the config editor.

### Config source

Select one of three sources via the **config source** radio:

- **picker** -- choose a YAML file from the `configs/` directory dropdown.
- **upload** -- drag-and-drop a local YAML/JSON file.
- **editor** -- write or modify YAML directly in the code editor.

Click **Build config from selected Methods/Tasks** to generate a config from
the checkbox selections. Select **editor** to run the edited YAML. For DEA,
choose the `dea` bench filter, select `dea:demo` and a trainer, then set
**mode override** to `stub` for an offline check. Add dataset and scoring
options under each task's `eval_kwargs`. The **picker** and **upload**
sources read their files directly and ignore editor changes.

![Config Editor](assets/ui-launch-config-editor.png)

### Run controls

| Control | Purpose |
|---------|---------|
| **mode override** | Blank inherits the source configuration. Generated configurations start in `stub`. |
| **max_workers** | Override concurrency (`0` = keep config value) |
| **resume** | Override resume mode (`auto`, `failed`, `none`) |
| **logger override** | Replace the logger for every trainer (e.g. `TensorboardLogger`) |
| **job_timeout** | Blank inherits the configuration. An unspecified timeout defaults to 600 seconds in real mode and 0 in stub mode. Explicit 0 disables it. |
| **force rerun** | Re-execute all jobs, ignoring prior results |
| **verbose trainer** | Enable verbose logging output |

Press **Run** to start. The **Run log** textbox and **Latest summary.json**
panel update when the run finishes. **Refresh latest run view** reloads the
most recent run at any time. **How to interrupt this run** displays instructions.
Use the notebook or terminal interrupt control to stop the process.

The setup tab maps steps and batch size to PrioritySearch, GEPA and
OptimizeAnything. Candidates per step apply to PrioritySearch and live sessions.
Explicit trainer overrides take precedence. NoOp ignores search budgets.
Live sessions support scalar and weighted scoring. Use benchmark export
for Pareto selection. A final human decision occurs on the last completed
scheduled step. An early budget stop preserves the last accepted candidate.

---

## Tab 2: Browse Runs

![Browse Runs](assets/ui-browse-runs-list.png)

Select a completed run from the dropdown. The tab loads:

- **Config & metadata** (accordion): `config.snapshot.yaml`, `env.json`,
  `summary.json`, `manifest.json`, `files_index.json`.
- **Filters**: dropdowns for `suite`, `status`, `trainer_id`, and `task_id`.
  Changing any filter updates the results table and leaderboard instantly.

![Results Table](assets/ui-results-table.png)

- **results.csv (filtered)**: all job rows matching the current filters.
- **leaderboard.csv**: best score per task, ranked.

![Leaderboard](assets/ui-leaderboard.png)

### TensorBoard

A pre-built TensorBoard command is shown. Click **Start TensorBoard** to
launch it in a background process; the status box shows the URL or the manual
command if auto-launch fails.

### Resume

Select a run and click **Resume selected run** to re-execute failed or
incomplete jobs using the original config snapshot. Check **Create new run_id**
to write results into a fresh directory instead of resuming in-place.

---

## Tab 3: Job Inspector

![Job Inspector](assets/ui-job-inspector.png)

Select a run, then click **Load job list** to populate the job dropdown.
Selecting a job displays:

| Panel | Source file | Content |
|-------|------------|---------|
| **job_meta.json** | `jobs/<id>/job_meta.json` | Task, trainer, seed, resolved kwargs |
| **results.json** | `jobs/<id>/results.json` | Scores, status, timing, token usage |
| **events.jsonl (head)** | `jobs/<id>/events.jsonl` | First 200 event lines (live progress) |
| **stdout.log (tail)** | `jobs/<id>/stdout.log` | Last 200 lines of captured stdout |
| **initial / best / final state** | `jobs/<id>/artifacts/*.yaml` | State snapshots in YAML |
| **state_history.jsonl** | `jobs/<id>/artifacts/state_history.jsonl` | Full state evolution |
| **tb_dir** | `jobs/<id>/tb/` | TensorBoard log directory for this job |

![Job State Snapshots](assets/ui-job-state.png)

---

## Following Live Progress (No Terminal Needed)

You can follow a running experiment directly in the UI:

1. Start the run in **Launch Run**. The **Run log** textbox shows the last action.
2. Switch to **Job Inspector**, click **Load job list**, then select a job.
3. Use **Refresh job** to see updated `events.jsonl` and `stdout.log` tails.

This gives you live progress without leaving the UI.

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

In *Launch Run*, tick **Architectures** next to the tasks and press **Check
applicability**: a table shows, for every selected task, which generic
architectures apply (`single_llm`, `harness`, `langgraph3`) and why the others
do not. **Build config** then adds one task entry per applicable
(task, architecture) pair and lists the skipped pairs as comments. The
*Optimisation setup* tab offers the applicable ones under **Architectures
(applicable)**. See [Generic architectures](architectures.md).

---

## Human in the loop: Optimisation setup and Human review tabs

Two tabs, added with `register_ui_tab` by the process that owns the agent
(see `notebooks/11_information_retrieval_with_HITL.ipynb`):

```python
from trace_bench.ui import register_ui_tab, build_ui
from trace_bench.ui.setup_tab import setup_tab_builder
from trace_bench.ui.human_tab import gate_tab_builder

register_ui_tab("Optimisation setup", setup_tab_builder(task_id, agent, metrics=[...], on_start=start))
register_ui_tab("Human review", gate_tab_builder(gate))   # gate: trace_bench.hitl.HumanGate
build_ui("runs").launch(prevent_thread_lock=True)
```

**Optimisation setup** writes one session config: (1) targets (the agent's
trainable parameters), (2) scoring (scalar, or weighted / Pareto over the
guide's metrics), (3) the feedback template, with a preview on a real output,
(4) when a human gives feedback (`never`, `every_step`, `first_k`,
`on_stagnation`, `low_score`), (5) when a human picks among candidates
(`never`, `each_step`, `close_scores`, `final`). *Start session* calls your
`on_start(session)` (e.g. `trace_bench.hitl_loop.run_session` in a thread);
*Show benchmark config* exports a BenchRunner config with an automatic and a
replayed-human variant.

**Human review** lists the running session's requests: the machine feedback
(draft) or the candidate shortlist, and sends your answer, the draft unchanged,
or nothing (the request's default after the gate's timeout). Every decision is
appended to the gate's `DecisionLog` (JSONL).

The tabs need Gradio >= 5.23 to launch (5.20 fails on the API schema of JSON
components). Behind an HTTP proxy, add `127.0.0.1,localhost` to `NO_PROXY`.

---

## Common workflows

1. **Quick smoke test**: pick `configs/smoke.yaml` from the picker, set mode
   to `stub`, press Run.
2. **Build a custom config**: discover tasks/trainers, check the ones you want,
   click **Build config**, tweak in the editor, then Run.
3. **Compare trainers**: after a multi-trainer run, use the Browse Runs tab
   filters to compare `trainer_id` values side by side.
4. **Debug a failure**: open the Job Inspector, select the failed job, and
   read `events.jsonl` and `stdout.log`.

---

## Related

- Notebook walkthrough: `notebooks/04_gradio_ui.ipynb`
- [Config Reference](config-reference.md) -- YAML schema and matrix semantics
- [Result Analysis](result-analysis.md) -- deeper analysis workflows
