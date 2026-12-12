#!/usr/bin/env python
"""Make the 3-minute video of notebook 11: the UI running (configuration, feedback, selections, results).

Run notebook 11 first (it writes the benchmark, figures and results.json in --runs-dir), then:

    python scripts/make_hitl_video.py --runs-dir runs/11_ir_hitl            # scripted reviewer types the answers
    python scripts/make_hitl_video.py --runs-dir runs/11_ir_hitl --live     # you answer in the browser window

What it does: starts the Trace-Bench UI with the 'Optimisation setup' and 'Human review' tabs on the
research-team task, drives it with Playwright while recording the browser (captions are shown in the
page), then adds a title card, the notebook's three result figures and a closing card with the key
numbers from results.json, and joins everything into one MP4 (1280x720, 30 fps, <= --duration s).

Requirements: playwright (pip) with Chromium (`python -m playwright install chromium`) or Google Chrome
(--chrome PATH), ffmpeg on PATH, Pillow, matplotlib, gradio >= 5.23.
The page is filmed with the DevTools screencast, so Playwright's own ffmpeg download is not needed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ["MPLBACKEND"] = "Agg"  # Gradio renders plots from a server thread.
for _var in ("NO_PROXY", "no_proxy"):  # the local UI must not go through an HTTP proxy
    os.environ[_var] = ",".join(x for x in (os.environ.get(_var, ""), "127.0.0.1", "localhost") if x)

W, H, FPS = 1280, 720, 30
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS)]


def _font(bold: bool = False) -> str:
    """DejaVu Sans from matplotlib's own font files: present on Linux, macOS and Windows alike."""
    from matplotlib import font_manager

    return font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))


FONT, FONT_BOLD = _font(), _font(bold=True)


# --------------------------------------------------------------------------- the UI under test

class DemoUI:
    """The research-team task in the Trace-Bench UI, with a live (UI-answered) session."""

    def __init__(self, runs_dir: Path, mode: str, port: int) -> None:
        from trace_bench.examples.rag_research_team import build_trace_problem
        from trace_bench.hitl import DecisionLog, HumanGate
        from trace_bench.ui import build_ui
        from trace_bench.ui.setup_tab import default_session, task_parameters

        self.runs_dir, self.mode = runs_dir, mode
        self.build = lambda: self._bundle(build_trace_problem(agent_model=os.getenv("TB_AGENT_MODEL") or None))
        bundle = self.build()
        team, case = bundle["param"], bundle["train_dataset"]["infos"][0]
        note = team(case["question"]).data
        score, feedback = bundle["guide"](case["question"], note, case)
        sample = {"task": case["question"], "response": note, "info": case, "score": score, "feedback": feedback}
        log_path = runs_dir / "hitl" / "video_decisions.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.unlink(missing_ok=True)
        self.gate = HumanGate(log=DecisionLog(log_path), timeout=600)
        self.done = threading.Event()
        self.error: Exception | None = None
        self.result: Dict[str, Any] = {}
        session = default_session("internal:rag_research_team", task_parameters(team),
                                   ["supported_coverage", "citation_validity", "words"])
        result_file = runs_dir / "results.json"
        compact = result_file.exists() and json.loads(result_file.read_text()).get("compact_finish", False)
        self.steps, self.candidates = (1, 1) if compact else (4, 3)
        session.update(mode=mode, steps=self.steps, candidates=self.candidates, batch_size=1 if compact else 2, run_role="team_run",
                       trainers=["PrioritySearch", "OptimizeAnythingTrainer", "NoOpTrainer"],
                       objective={"mode": "scalar", "minimize": ["words"],
                                  "weights": {"supported_coverage": 1.0, "citation_validity": 0.5, "words": 0.002}})
        if compact:
            session.update(trainers=["PrioritySearch", "NoOpTrainer"], seeds=[1])
        self.demo = build_ui(
            str(runs_dir), review_gate=self.gate, poll_seconds=1.0,
            session_setup=dict(task_id="internal:rag_research_team", param=team, sample=sample,
                               metrics=["supported_coverage", "citation_validity", "words"],
                               on_start=self.start, session=session),
        )
        self.demo.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True,
                         show_api=False)
        self.url = f"http://127.0.0.1:{port}/"

    def _bundle(self, b: Dict[str, Any]) -> Dict[str, Any]:
        if self.mode == "stub":
            b["param"].llm = b["stub_llm"]
        else:
            from opto.utils.llm import LiteLLM

            from trace_bench.llm import with_openrouter_reasoning

            optimizer = LiteLLM(model=os.getenv("TRACE_LITELLM_MODEL"))
            b["optimizer_llm"] = with_openrouter_reasoning(optimizer, optimizer.model_name, "high")
        return b

    def start(self, session: Dict[str, Any]) -> str:
        from trace_bench.hitl_loop import run_session
        from trace_bench.usage import UsageLedger

        def work() -> None:
            try:
                b = self.build()
                base = self._val(b)
                ledger = UsageLedger(limits={"team_run": 48})
                res = run_session(b, session, gate=self.gate, optimizer_llm=b.get("optimizer_llm", b["stub_optimizer_llm"]), ledger=ledger)
                self.result.update(res, val_before=base, val_after=self._val(b), prompts=b["param"].prompts())
                self._write_run(session)
            except Exception as exc:
                self.error = exc
            finally:
                self.done.set()

        threading.Thread(target=work, daemon=True).start()
        return "Session started: answer its requests in the **Human review** tab."

    @staticmethod
    def _val(b: Dict[str, Any]) -> float:
        ds = b["validate_dataset"]
        return sum(b["guide"](q, b["param"](q).data, i)[0] for q, i in zip(ds["inputs"], ds["infos"])) / len(ds["inputs"])

    def _write_run(self, session: Dict[str, Any]) -> None:
        from trace_bench.external_run import ExternalRunWriter

        r = self.result
        with ExternalRunWriter(str(self.runs_dir), label="video-ui-session") as run:
            run.add_job(task_id="internal:rag_research_team", trainer_id="OptoPrimeV2+human (UI)", seed=0,
                        score_val_initial=r["val_before"], score_val_final=r["val_after"], final_state=r["prompts"],
                        history=[{**h, "score": h["candidate_scores"][h["chosen"]]} for h in r["history"]],
                        params={k: session.get(k) for k in ("targets", "human_feedback", "human_selection")},
                        extra={"decisions": r["decisions"], "usage": r["usage"]})
        self.result["run_dir"] = str(run.run_dir)


# --------------------------------------------------------------------------- browser script

CAPTION_JS = """(text) => {
  let el = document.getElementById('tb-caption');
  if (!el) {
    el = document.createElement('div'); el.id = 'tb-caption';
    el.style.cssText = 'position:fixed;left:0;right:0;bottom:0;z-index:99999;padding:12px 28px;' +
      'background:rgba(20,24,33,0.88);color:#fff;font:600 21px/1.35 DejaVu Sans,Arial,sans-serif;';
    document.body.appendChild(el);
  }
  el.textContent = text; el.style.display = text ? 'block' : 'none';
}"""


class Driver:
    def __init__(self, page: Any, ui: DemoUI, live: bool, pace: float) -> None:
        self.page, self.ui, self.live, self.pace = page, ui, live, pace
        res = ui.runs_dir / "results.json"
        run_dir = json.loads(res.read_text()).get("benchmark", {}).get("run_dir", "") if res.exists() else ""
        self.bench_run = Path(run_dir).name

    def caption(self, text: str, hold: float = 0.0) -> None:
        self.page.evaluate(CAPTION_JS, text)
        self.wait(hold)

    def wait(self, seconds: float) -> None:
        if seconds > 0:
            self.page.wait_for_timeout(int(seconds * 1000 * self.pace))

    def tab(self, name: str) -> None:
        self.page.get_by_role("tab", name=name, exact=True).click()
        self.wait(0.8)

    def panel(self) -> Any:
        return self.page.locator("[role=tabpanel]:visible").first

    def check(self, label: str, value: bool = True) -> None:
        box = self.panel().get_by_label(label, exact=True)
        if box.is_checked() != value:
            box.click()
        self.wait(0.6)

    def radio(self, group: str, value: str) -> None:
        block = self.panel().locator("fieldset, .block").filter(has_text=group).last
        block.get_by_label(value, exact=True).check()
        self.wait(0.7)

    def dropdown(self, label: str, option: str) -> None:
        box = self.panel().get_by_label(label, exact=True)
        box.click()
        self.wait(0.4)
        self.page.get_by_role("option", name=option, exact=True).first.click()
        self.wait(0.8)

    def type_into(self, label: str, text: str) -> None:
        box = self.panel().get_by_label(label, exact=True)
        box.fill("")
        box.press_sequentially(text, delay=18)
        self.wait(0.5)

    def click(self, name: str) -> None:
        self.panel().get_by_role("button", name=name, exact=True).click()
        self.wait(0.8)

    def scroll(self, dy: int) -> None:
        self.page.mouse.wheel(0, dy)
        self.wait(0.6)

    # -- the story ---------------------------------------------------------------------
    def configure(self) -> None:
        self.tab("Optimisation setup")
        self.caption("Optimisation setup tab: one session config for the research-team task (planner, "
                     "3 specialists, writer, reviewer).", 3.5)
        self.caption("1 · Targets: the three prompts and top_k are trainable. Untick to freeze one.", 1.5)
        self.check("reviewer_prompt (str)", False)
        self.wait(1.0)
        self.check("reviewer_prompt (str)", True)
        self.caption("2 · Scoring: scalar score, or weighted / Pareto over metrics (coverage, citation validity, length).", 1.5)
        self.radio("2. Scoring", "weighted")
        self.wait(1.2)
        self.radio("2. Scoring", "scalar")
        self.caption("3 · Feedback the optimiser reads: pick or edit a template; the preview renders it on a real note.", 1.0)
        self.dropdown("3. Feedback template preset", "score_first")
        self.wait(2.0)
        self.dropdown("3. Feedback template preset", "raw")
        self.scroll(380)
        self.caption("4 · When a human gives feedback: here at the first step only (first_k, k = 1).", 1.0)
        self.radio("4. When a human gives feedback", "first_k")
        self.caption("5 · When a human picks a candidate: when the best proposals tie (close_scores, margin 0).", 1.0)
        self.radio("5. When a human picks among candidates", "close_scores")
        self.type_into("close-score margin", "0")
        self.scroll(500)
        self.caption("The same choices export to a BenchRunner config: automatic and replayed-human variants.", 0.5)
        self.click("Show benchmark config")
        self.wait(3.0)
        self.scroll(-2000)
        self.caption(f"Start session with steps = {self.ui.steps} and proposals per step = {self.ui.candidates}. The reviewer answers in the Human review tab.", 0.5)
        self.click("Start session")
        self.wait(1.5)

    def review(self, cast: Screencast) -> None:
        """Record reviewer actions while omitting model inference waits."""
        from trace_bench.examples.rag_research_team.sim import scripted_reviewer

        self.tab("Human review")
        answered = 0
        while not self.ui.done.is_set():
            pending = self.ui.gate.pending()
            if not pending:
                with cast.pause():
                    while not self.ui.done.is_set() and not self.ui.gate.pending():
                        self.wait(0.5)
                continue
            d = pending[0]
            self.wait(1.2)  # let the tab poll and show it
            if self.live:
                self.caption(f"Request {answered + 1}: {d.kind} — answer it in this tab.", 0)
                while d in self.ui.gate.pending() and not self.ui.done.is_set():
                    self.wait(0.5)
                answered += 1
                continue
            if d.kind == "feedback":
                case = (d.payload.get("info") or {}).get("id", "?")
                answer = scripted_reviewer(d) or "[writer] Preserve the supported facts and verify each factual sentence against its source."
                self.caption(f"Feedback request (step {d.step}, case {case}): the reviewer reads the draft "
                             "and types an instruction for the next proposal.", 2.5)
                self.type_into("Your answer", answer)
            else:
                scores = [round(float(o["score"]), 2) for o in d.payload.get("options", [])]
                pick = scripted_reviewer(d)
                self.caption(f"Selection request (step {d.step}): proposals tie at {scores}. The reviewer reads "
                             f"the diffs and picks #{pick}.", 3.0)
                self.type_into("Your answer", str(pick))
            self.click("Send answer")
            answered += 1
            self.wait(1.0)
        if self.ui.error is not None:
            raise RuntimeError("The recorded optimisation session failed") from self.ui.error
        self.caption("Every request and answer is in the decision log (draft, final, source, case, time).", 2.5)

    def results(self) -> None:
        r = self.ui.result
        self.caption(f"Session done: validation {r.get('val_before', 0):.2f} → {r.get('val_after', 0):.2f}, "
                     f"{r['usage']['team_run']['calls']} team runs, {r['decisions']['requests']} human decisions.", 4.0)
        self.tab("Compare")
        self.caption("Compare tab: validation scores from the notebook benchmark.", 0.5)
        self.page.get_by_role("button", name="Refresh runs", exact=True).click()
        runs = self.page.get_by_label("Run for Browse, Inspector and Compare", exact=True)
        runs.fill(self.bench_run)
        self.page.get_by_role("option").filter(has_text=self.bench_run).click()
        self.panel().locator(".tb-gain").get_by_text("NoOpTrainer").first.wait_for()
        self.wait(2.5)
        self.caption("Benchmark results by trainer and variant: validation scores, gain and elapsed time.", 5.0)
        self.scroll(450)
        self.wait(4.0)
        self.caption("", 0)


class Screencast:
    """Film a page with the DevTools screencast (JPEG q92 frames with timestamps) -> constant-rate MP4.

    Needs only the system ffmpeg (Playwright's own video recorder needs a separate download).
    """

    def __init__(self, page: Any, out_dir: Path) -> None:
        self.dir, self.frames = out_dir, []  # (timestamp, path)
        self.cdp = page.context.new_cdp_session(page)
        self.cdp.on("Page.screencastFrame", self._frame)
        self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": W, "maxHeight": H,
                                               "everyNthFrame": 1})
        self.paused = False
        self.skipped_seconds = 0.0

    @contextmanager
    def pause(self) -> Iterator[None]:
        """Exclude time spent waiting for inference from the recorded timeline."""
        start = time.monotonic()
        self.paused = True
        try:
            yield
        finally:
            self.skipped_seconds += time.monotonic() - start
            self.paused = False

    def _frame(self, params: Dict[str, Any]) -> None:
        import base64

        if not self.paused:
            path = self.dir / f"f{len(self.frames):06d}.jpg"
            path.write_bytes(base64.b64decode(params["data"]))
            self.frames.append((float(params["metadata"].get("timestamp") or time.time()) - self.skipped_seconds, path))
        try:
            self.cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]})
        except Exception:
            pass

    def stop(self, out: Path) -> Path:
        end = time.time() - self.skipped_seconds
        try:
            self.cdp.send("Page.stopScreencast")
        except Exception:
            pass
        if not self.frames:
            raise RuntimeError("no frame captured")
        lines = ["ffconcat version 1.0"]
        for (t, path), nxt in zip(self.frames, [f[0] for f in self.frames[1:]] + [end]):
            lines += [f"file '{path}'", f"duration {max(1.0 / FPS, nxt - t):.4f}"]
        lines.append(f"file '{self.frames[-1][1]}'")
        listing = self.dir / "frames.ffconcat"
        listing.write_text("\n".join(lines) + "\n")
        tmp = out.with_suffix(".tmp.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-vf",
                        f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=white,"
                        f"fps={FPS},format=yuv420p", *ENC, str(tmp)], check=True)
        tmp.rename(out)
        return out


def record(ui: DemoUI, out_dir: Path, live: bool, pace: float, chrome: Optional[str]) -> Path:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        kwargs: Dict[str, Any] = {"headless": not live}
        if chrome:
            kwargs["executable_path"] = chrome
        browser = pw.chromium.launch(**kwargs)
        page = browser.new_context(viewport={"width": W, "height": H}).new_page()
        page.set_default_timeout(30000)
        drv = Driver(page, ui, live, pace)
        page.goto(ui.url)
        page.wait_for_selector("[role=tab]")
        page.wait_for_timeout(800)
        cast = Screencast(page, out_dir)
        try:
            drv.configure()
            drv.review(cast)
            drv.results()
        finally:
            video = cast.stop(out_dir / "ui.mp4")
            browser.close()
    return video


# --------------------------------------------------------------------------- cards and assembly

def _card(path: Path, title: str, lines: List[str], image: Optional[Path] = None) -> Path:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (W, H), (20, 24, 33))
    d = ImageDraw.Draw(img)
    big, small = ImageFont.truetype(FONT_BOLD, 40), ImageFont.truetype(FONT, 24)
    d.text((60, 44), title, font=big, fill=(255, 255, 255))
    y = 108 if image is not None else 220
    if image is not None and image.exists():
        fig = Image.open(image).convert("RGB")
        fig.thumbnail((W - 120, H - 108 - 40 - 34 * len(lines)))
        img.paste(fig, ((W - fig.width) // 2, y))
        y += fig.height + 18
    for line in lines:
        d.text((60, y), line, font=small, fill=(214, 220, 230))
        y += 34
    img.save(path)
    return path


def _title_card(path: Path, lines: List[str]) -> Path:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (W, H), (20, 24, 33))
    d = ImageDraw.Draw(img)
    big, mid, small = (ImageFont.truetype(FONT_BOLD, 44), ImageFont.truetype(FONT_BOLD, 22),
                       ImageFont.truetype(FONT, 24))
    d.text((60, 70), "Information retrieval with a human in the loop", font=big, fill=(255, 255, 255))
    boxes = {"planner": (80, 300), "articles": (380, 210), "patents": (380, 300), "references": (380, 390),
             "writer": (680, 300), "reviewer": (960, 300)}
    for name, (x, y) in boxes.items():
        color = (196, 78, 82) if name in ("planner", "writer", "reviewer") else (76, 114, 176)
        d.rounded_rectangle((x, y, x + 220, y + 60), radius=12, fill=color)
        d.text((x + 110, y + 30), name, font=mid, fill=(255, 255, 255), anchor="mm")
    for a, b in (("planner", "articles"), ("planner", "patents"), ("planner", "references"), ("articles", "writer"),
                 ("patents", "writer"), ("references", "writer"), ("writer", "reviewer")):
        (xa, ya), (xb, yb) = boxes[a], boxes[b]
        d.line((xa + 220, ya + 30, xb, yb + 30), fill=(170, 178, 190), width=3)
    d.text((80, 470), "red: trainable prompts (+ top_k, passages per query)   blue: BM25 search tools",
           font=ImageFont.truetype(FONT, 20), fill=(170, 178, 190))
    y = 530
    for line in lines:
        d.text((60, y), line, font=small, fill=(214, 220, 230))
        y += 36
    img.save(path)
    return path


def _still(png: Path, seconds: float, out: Path) -> Path:
    tmp = out.with_suffix(".tmp.mp4")
    fade_out = max(0.0, seconds - 0.4)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(png), "-vf",
                    f"format=yuv420p,loop=-1:1,trim=duration={seconds:.2f},fade=in:0:9,fade=out:st={fade_out:.2f}:d=0.4",
                    *ENC, str(tmp)], check=True)
    tmp.rename(out)
    return out


def _duration(path: Path) -> float:
    res = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def assemble(runs_dir: Path, recording: Path, out: Path, duration: float, mode: str) -> Path:
    work = Path(tempfile.mkdtemp(prefix="hitl_video_"))
    res = json.loads((runs_dir / "results.json").read_text()) if (runs_dir / "results.json").exists() else {}
    figs = runs_dir / "figures"
    rec_seconds = _duration(recording)
    title_s, end_s = 7.0, 9.0
    budget = duration - title_s - end_s
    speed = 1.0
    if rec_seconds > budget - 3 * 7.0:  # keep >= 7 s per figure: speed the recording up a little
        speed = rec_seconds / (budget - 3 * 7.0)
    rec = work / "02_ui.mp4"
    tmp = rec.with_suffix(".tmp.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(recording), "-vf",
                    f"setpts=PTS/{speed:.4f},fps={FPS},scale={W}:{H},format=yuv420p", "-an", *ENC, str(tmp)], check=True)
    tmp.rename(rec)
    fig_s = max(6.0, (budget - _duration(rec)) / 3)
    note = "offline stand-ins (stub mode): shows the pipeline, not LLM scores" if mode == "stub" else f"mode: {mode}"
    scenes = [_still(_title_card(work / "01.png", [
        "Trace-Bench · notebook 11 · task internal:rag_research_team",
        "Optimise it automatically, or with a human who gives feedback and picks candidates.", note]),
        title_s, work / "01.mp4"), rec]
    sess = res.get("sessions", {})
    test = res.get("test", {})
    captions = {
        "slide1_sessions.png": ("Results · sessions on validation",
                                [f"auto {sess.get('auto', {}).get('val_score', float('nan')):.2f} vs human "
                                 f"{sess.get('human', {}).get('val_score', float('nan')):.2f} (same budget, same optimiser)"]),
        "slide2_benchmark.png": ("Benchmark · trainers × variants × seeds",
                                 ["Automatic PrioritySearch and NoOp control, seed 1" if res.get("compact_finish") else "auto vs replayed human feedback, writer-only targets, NoOp control"]),
        "slide3_test.png": ("Test split, opened once after freezing",
                            [f"frozen: {res.get('frozen', {}).get('name', '?')} · paired per case vs baseline"]),
    }
    for i, (name, (title, lines)) in enumerate(captions.items()):
        scenes.append(_still(_card(work / f"f{i}.png", title, lines, figs / name), fig_s, work / f"03_{i}.mp4"))
    mean = test.get("mean", {})
    frozen = res.get("frozen", {}).get("name", "")
    pair = test.get("frozen_minus_baseline", {})
    sp = res.get("sessions_val_paired_human_minus_auto", {})
    bench_rows = res.get("benchmark", {}).get("summary", [])
    best = max(bench_rows, key=lambda r: r.get("val_mean") or 0, default={})
    trace = {r.get("strategy"): r for r in res.get("trace_strategy", [])}
    end_lines = [
        f"Sessions (validation): auto {sess.get('auto', {}).get('val_score', float('nan')):.2f} vs human "
        f"{sess.get('human', {}).get('val_score', float('nan')):.2f} — {sp.get('wins', '?')} wins / {sp.get('losses', '?')} losses per case",
        f"Benchmark best: {best.get('trainer', '?')} / {best.get('variant', '?')}, validation {best.get('val_mean', float('nan')):.2f}",
        f"Trace: fine {trace.get('fine', {}).get('graph_nodes', '?')} nodes vs coarse {trace.get('coarse', {}).get('graph_nodes', '?')}; "
        f"optimiser prompt {trace.get('fine', {}).get('optimizer_prompt_chars', '?')} vs {trace.get('coarse', {}).get('optimizer_prompt_chars', '?')} chars",
        f"Test (opened once): baseline {mean.get('baseline', float('nan')):.2f} → {frozen} {mean.get(frozen, float('nan')):.2f} "
        f"({pair.get('wins', '?')} wins / {pair.get('losses', '?')} losses / {pair.get('ties', '?')} ties)",
        "Deliverables: notebook, results.json, per-case CSV, decision logs, 3 figures, this video.",
        note]
    scenes.append(_still(_card(work / "99.png", "Summary", end_lines), end_s, work / "99.mp4"))
    listing = work / "list.txt"
    listing.write_text("".join(f"file '{s}'\n" for s in scenes))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", "-movflags", "+faststart", str(tmp)], check=True)
    tmp.rename(out)
    shutil.rmtree(work, ignore_errors=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-dir", default=str(REPO_ROOT / "runs" / "11_ir_hitl"))
    ap.add_argument("--out", default=None, help="output MP4 (default: <runs-dir>/video/hitl_demo.mp4)")
    ap.add_argument("--mode", default="stub", choices=["stub", "real"])
    ap.add_argument("--port", type=int, default=7871)
    ap.add_argument("--duration", type=float, default=180.0, help="maximum length in seconds")
    ap.add_argument("--live", action="store_true", help="open a visible browser; you answer the requests")
    ap.add_argument("--pace", type=float, default=1.0, help="multiply every pause (0.5 = faster)")
    ap.add_argument("--chrome", default=shutil.which("google-chrome") or None, help="browser executable")
    args = ap.parse_args()
    if args.mode == "real" and os.environ.get("OPENROUTER_API_KEY"):
        from trace_bench.llm import DEFAULT_OPENROUTER_MODEL

        os.environ.setdefault("TRACE_LITELLM_MODEL", DEFAULT_OPENROUTER_MODEL)
    runs_dir = Path(args.runs_dir).resolve()
    if not (runs_dir / "results.json").exists():
        print(f"warning: {runs_dir}/results.json not found; run notebook 11 first for the result scenes")
    out = Path(args.out) if args.out else runs_dir / "video" / "hitl_demo.mp4"
    ui = DemoUI(runs_dir, args.mode, args.port)
    with tempfile.TemporaryDirectory() as rec_dir:
        recording = record(ui, Path(rec_dir), args.live, args.pace, args.chrome)
        path = assemble(runs_dir, recording, out, args.duration, args.mode)
    print(f"video: {path} ({_duration(path):.1f} s)")
    ui.demo.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
