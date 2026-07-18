"""
FastAPI backend for the Canary demo UI.

  GET  /                       -> the single-page 3-panel UI
  GET  /api/pitch              -> PPV math, why-now tailwind, FP-filter framing
  GET  /api/subjects           -> frozen demo subjects + their (mocked) notes
  GET  /api/queue              -> current triage queue
  GET  /api/triage/{pid}/stream-> Server-Sent Events: the live reasoning feed

The reasoning feed is the demo-critical feature: the orchestration runs in a
worker thread and pushes each event (tool call, note extraction, which branch
fired, draft, log) onto a queue that this endpoint streams to the browser.
"""

from __future__ import annotations

import asyncio
import json

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from src import config
from src.agent.orchestrate import run
from src.model.ppv import ppv_summary
from src.notes import binding
from src.notes.notes import DISCLOSURE

app = FastAPI(title="Canary")

UI_DIR = config.ROOT / "src" / "ui"


@app.get("/")
def index():
    return FileResponse(UI_DIR / "index.html")


@app.get("/logo.png")
def logo():
    return FileResponse(UI_DIR / "logo.png")


@app.get("/api/pitch")
def pitch():
    return {
        "ppv": ppv_summary(),
        "why_now": config.WHY_NOW,
        "false_positive_filter": config.FALSE_POSITIVE_FILTER,
        "disclosure": DISCLOSURE,
        "n_subjects": config.PPV["n_subjects"],
        "required_disclaimer": config.REQUIRED_DISCLAIMER,
    }


@app.get("/api/subjects")
def subjects():
    subs = binding.demo_subjects()
    out = []
    for pid, meta in subs.items():
        note = binding.note_for(pid)
        out.append({
            "patient_id": pid,
            "scenario": meta.get("scenario"),
            "scenario_label": meta.get("scenario_label"),
            "group": meta.get("group"),
            "group_label": meta.get("group_label"),
            "age": meta.get("age"),
            "mmse": meta.get("mmse"),
            "theta_alpha_ratio": meta.get("theta_alpha_ratio"),
            "risk_flag": meta.get("risk_flag"),
            "p_elevated": meta.get("p_elevated"),
            "note_text": note["text"],
            "disclosure": DISCLOSURE,
        })
    # deterministic order for the demo (corroboration, confound, unexplained, healthy)
    order = {"corroboration": 0, "confound": 1, "unexplained": 2, "healthy": 3}
    out.sort(key=lambda s: order.get(s["scenario"], 9))
    return out


@app.get("/api/queue")
def queue():
    if config.TRIAGE_QUEUE_PATH.exists():
        try:
            return json.loads(config.TRIAGE_QUEUE_PATH.read_text())
        except Exception:  # noqa: BLE001
            return []
    return []


@app.get("/api/triage/{patient_id}/stream")
async def triage_stream(patient_id: str):
    async def event_gen():
        q: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def emit(ev: dict) -> None:
            loop.call_soon_threadsafe(q.put_nowait, ev)

        def worker():
            try:
                run(patient_id, emit=emit)
            except Exception as e:  # noqa: BLE001
                loop.call_soon_threadsafe(
                    q.put_nowait, {"type": "error", "message": str(e)})
            finally:
                loop.call_soon_threadsafe(q.put_nowait, {"type": "__end__"})

        loop.run_in_executor(None, worker)

        while True:
            ev = await q.get()
            if ev.get("type") == "__end__":
                yield "data: {\"type\": \"end\"}\n\n"
                break
            yield f"data: {json.dumps(ev, default=str)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})
