"""
The five agent tools + their Anthropic tool schemas.

All tools take a `patient_id` (a real ds004504 subject ID, e.g. "sub-003").
Within one orchestration, a ToolContext caches each tool's result so later tools
(draft, log) can consume earlier evidence without the model having to shuttle
large JSON blobs around — this keeps the live tool-use loop reliable.

The classifier is called through the swappable `run_eeg_classifier` contract.
The branch DECISION is applied by config.resolve_branch (inspectable policy DATA),
not re-derived by the model.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Callable

from src import config
from src.agent import llm
from src.data_download import load_participants
from src.features.extract import subject_setpath
from src.notes import binding
from src.notes.notes import DISCLOSURE


# --------------------------------------------------------------------------- #
# Session context: caches results + emits events for the reasoning feed.
# --------------------------------------------------------------------------- #
class ToolContext:
    def __init__(self, emit: Callable[[dict], None] | None = None,
                 classifier: Callable[[str], dict] | None = None):
        # `classifier` lets the swap-in test inject a different implementation
        # behind the same contract without touching anything else.
        from src.model.classifier import run_eeg_classifier
        self.classifier = classifier or run_eeg_classifier
        self.emit = emit or (lambda ev: None)
        self.cache: dict[str, dict] = {}
        self.participants = load_participants()

    def _event(self, **kw):
        self.emit(kw)


# --------------------------------------------------------------------------- #
# Tool implementations
# --------------------------------------------------------------------------- #
def run_eeg_classifier(ctx: ToolContext, patient_id: str) -> dict:
    path = str(subject_setpath(patient_id))
    result = ctx.classifier(path)
    ctx.cache["risk"] = result
    ctx._event(type="tool_result", tool="run_eeg_classifier", patient_id=patient_id,
               summary=f"risk_flag={result['risk_flag']} "
                       f"(theta/alpha={result['theta_alpha_ratio']}, "
                       f"conf={result['confidence']})",
               data=result)
    return result


def get_patient_intake(ctx: ToolContext, patient_id: str) -> dict:
    p = ctx.participants.get(patient_id, {})
    # referral_reason is taken from the (disclosed, mocked) note's chief complaint
    try:
        note_text = binding.note_for(patient_id)["text"]
        first = note_text.splitlines()[0]
        referral_reason = first.replace("Chief complaint:", "").strip() or "Routine visit"
    except Exception:  # noqa: BLE001
        referral_reason = "Resting-state EEG on file; cognitive screening cross-check"
    intake = {
        "patient_id": patient_id,
        "age": p.get("age"),
        "mmse_score": p.get("mmse"),
        "referral_reason": referral_reason,
    }
    ctx.cache["intake"] = intake
    ctx._event(type="tool_result", tool="get_patient_intake", patient_id=patient_id,
               summary=f"age={intake['age']}, MMSE={intake['mmse_score']}",
               data=intake)
    return intake


def read_clinical_note(ctx: ToolContext, patient_id: str) -> dict:
    note = binding.note_for(patient_id)
    evidence = llm.extract_note_evidence(note["text"])  # REAL LLM call
    result = {
        "patient_id": patient_id,
        "mentions_cognitive_complaint": bool(evidence["mentions_cognitive_complaint"]),
        "mentions_confound": bool(evidence["mentions_confound"]),
        "confound_type": evidence.get("confound_type"),
        "excerpt": evidence.get("excerpt", ""),
        "reasoning": evidence.get("reasoning", ""),
        "note_text": note["text"],
        "disclosure": DISCLOSURE,
    }
    ctx.cache["note_reading"] = result
    ctx._event(type="tool_result", tool="read_clinical_note", patient_id=patient_id,
               summary=f"complaint={result['mentions_cognitive_complaint']}, "
                       f"confound={result['mentions_confound']}",
               data={k: v for k, v in result.items() if k != "note_text"})
    return result


def draft_clinical_note(ctx: ToolContext, patient_id: str) -> dict:
    risk = ctx.cache.get("risk")
    intake = ctx.cache.get("intake")
    note_reading = ctx.cache.get("note_reading")
    missing = [n for n, v in [("run_eeg_classifier", risk),
                              ("get_patient_intake", intake),
                              ("read_clinical_note", note_reading)] if v is None]
    if missing:
        return {"error": f"Call these first: {', '.join(missing)}."}

    # --- the load-bearing step: policy is DATA, not model free-choice ---
    branch_key = config.resolve_branch(
        eeg_elevated=(risk["risk_flag"] == "elevated"),
        cognitive_complaint=note_reading["mentions_cognitive_complaint"],
        confound=note_reading["mentions_confound"],
    )
    branch = {"key": branch_key, **config.DECISION_POLICY[branch_key]}
    ctx._event(type="branch", patient_id=patient_id, branch=branch,
               summary=f"Branch fired: {branch['name']} -> {branch['recommendation']}")

    text = llm.draft_referral(branch, risk, intake, note_reading)  # REAL LLM call
    result = {"patient_id": patient_id, "branch": branch,
              "priority": branch["priority"], "referral_text": text}
    ctx.cache["draft"] = result
    ctx._event(type="draft", patient_id=patient_id, priority=branch["priority"],
               branch=branch, referral_text=text)
    return result


def log_to_triage_queue(ctx: ToolContext, patient_id: str,
                        priority: str | None = None, note: str | None = None) -> dict:
    draft = ctx.cache.get("draft", {})
    priority = priority or draft.get("priority", "unknown")
    note = note or draft.get("referral_text", "")
    entry = {
        "patient_id": patient_id,
        "priority": priority,
        "branch": draft.get("branch", {}).get("name"),
        "note": note,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    queue = []
    if config.TRIAGE_QUEUE_PATH.exists():
        try:
            queue = json.loads(config.TRIAGE_QUEUE_PATH.read_text())
        except Exception:  # noqa: BLE001
            queue = []
    queue.append(entry)
    config.TRIAGE_QUEUE_PATH.write_text(json.dumps(queue, indent=2))
    ctx._event(type="log", patient_id=patient_id, priority=priority,
               summary=f"Logged to triage queue (priority={priority})", entry=entry)
    return {"ok": True, "queue_length": len(queue), "entry": entry}


# --------------------------------------------------------------------------- #
# Anthropic tool schemas (patient_id-only keeps the loop reliable)
# --------------------------------------------------------------------------- #
def _pid_schema(desc: str) -> dict:
    return {
        "type": "object",
        "properties": {"patient_id": {"type": "string",
                                      "description": "ds004504 subject ID, e.g. sub-003"}},
        "required": ["patient_id"],
    }


TOOL_SCHEMAS = [
    {"name": "run_eeg_classifier",
     "description": "Run feature extraction + the risk classifier on this patient's "
                    "real EEG recording. Returns risk_flag, confidence, theta/alpha "
                    "ratio and band powers. Call this FIRST.",
     "input_schema": _pid_schema("run EEG classifier")},
    {"name": "get_patient_intake",
     "description": "Return the patient's age, MMSE score, and referral reason from "
                    "dataset metadata.",
     "input_schema": _pid_schema("get intake")},
    {"name": "read_clinical_note",
     "description": "Read the (simulated, disclosed) Abridge-style visit note and "
                    "extract whether it reports a cognitive complaint, a confound, "
                    "both, or neither, with the decisive excerpt.",
     "input_schema": _pid_schema("read note")},
    {"name": "draft_clinical_note",
     "description": "After the classifier, intake, and note have been read, apply the "
                    "corroboration/contradiction branch policy and draft the screening "
                    "triage note. Returns which branch fired + the note text.",
     "input_schema": _pid_schema("draft note")},
    {"name": "log_to_triage_queue",
     "description": "Append the finished triage entry to the clinic's triage queue. "
                    "Call this LAST.",
     "input_schema": {
         "type": "object",
         "properties": {
             "patient_id": {"type": "string"},
             "priority": {"type": "string",
                          "description": "Optional; defaults to the drafted priority."},
         },
         "required": ["patient_id"],
     }},
]

DISPATCH: dict[str, Callable] = {
    "run_eeg_classifier": run_eeg_classifier,
    "get_patient_intake": get_patient_intake,
    "read_clinical_note": read_clinical_note,
    "draft_clinical_note": draft_clinical_note,
    "log_to_triage_queue": log_to_triage_queue,
}


def call_tool(ctx: ToolContext, name: str, tool_input: dict) -> dict:
    fn = DISPATCH[name]
    return fn(ctx, **tool_input)
