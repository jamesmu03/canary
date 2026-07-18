"""
Thin Anthropic client wrapper — the two REAL LLM calls in the system.

  1. extract_note_evidence(text)  -> structured complaint/confound extraction.
     This is the one genuinely interpretive LLM sub-task: turning free clinical
     text into {complaint?, confound?, excerpt, confound_type}. NOT keyword
     matching.

  2. draft_referral(...)          -> the clinical artifact text, written under
     the drafting guardrails and validated to contain the required disclaimer +
     PPV-honesty language.
"""

from __future__ import annotations

import json
import os

from dotenv import load_dotenv

from src import config
from src.model.ppv import ppv_summary

load_dotenv(config.ROOT / ".env")


def _client():
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is empty — add it to .env. The agent's note-reading "
            "and drafting steps are real LLM calls and need a key."
        )
    from anthropic import Anthropic
    return Anthropic(api_key=key)


def anthropic_client():
    """Public accessor for the orchestration tool-use loop."""
    return _client()


# --------------------------------------------------------------------------- #
# 1. Note evidence extraction (forced-tool structured output)
# --------------------------------------------------------------------------- #
_EXTRACT_TOOL = {
    "name": "record_note_evidence",
    "description": "Record the structured evidence extracted from the clinical note.",
    "input_schema": {
        "type": "object",
        "properties": {
            "mentions_cognitive_complaint": {
                "type": "boolean",
                "description": "True if the note describes a cognitive or functional "
                "complaint (memory loss, getting lost, repeating questions, missing "
                "bills/medications, family-reported decline). A patient attributing "
                "minor forgetfulness to normal aging with no functional impact is NOT "
                "on its own a complaint unless corroborated by functional decline.",
            },
            "mentions_confound": {
                "type": "boolean",
                "description": "True if the note names a REVERSIBLE factor that both "
                "degrades the reliability of this reading and can independently affect "
                "cognition or alertness: poor sleep or daytime drowsiness, an elevated "
                "sedation level (sedating-medication burden), acute illness or "
                "delirium, or a metabolic disturbance (thyroid, glucose, liver/kidney). "
                "Judge by sedation level and sleep, not by naming a specific drug "
                "class, and do not assume a low-dose sedative itself alters the EEG.",
            },
            "confound_type": {
                "type": ["string", "null"],
                "description": "Short description of the reversible factor, framed as "
                "sleep / sedation level / illness / metabolic, or null.",
            },
            "excerpt": {
                "type": "string",
                "description": "The single most decisive verbatim sentence/phrase "
                "from the note that drove the above judgment.",
            },
            "reasoning": {
                "type": "string",
                "description": "One sentence explaining the classification.",
            },
        },
        "required": ["mentions_cognitive_complaint", "mentions_confound",
                     "confound_type", "excerpt", "reasoning"],
    },
}

_EXTRACT_SYSTEM = (
    "You are a clinical NLP extraction step in a cognitive-decline screening "
    "triage system. You read one visit note and extract structured evidence. "
    "You do NOT diagnose. Distinguish a genuine cognitive/functional complaint "
    "(memory loss with functional impact, getting lost, family-reported decline) "
    "from a reversible factor — poor sleep or drowsiness, an elevated sedation "
    "level, acute illness, or a metabolic disturbance — that degrades the "
    "reliability of the reading and can independently affect cognition. Assess "
    "sedation by its level, not by naming a drug class, and do not assume a "
    "low-dose sedative itself causes EEG slowing. Base every judgment on what the "
    "text actually says; quote the decisive phrase."
)


def extract_note_evidence(note_text: str) -> dict:
    client = _client()
    msg = client.messages.create(
        model=config.get_model_name(),
        max_tokens=600,
        system=_EXTRACT_SYSTEM,
        tools=[_EXTRACT_TOOL],
        tool_choice={"type": "tool", "name": "record_note_evidence"},
        messages=[{"role": "user", "content":
                   f"Clinical note:\n\n\"\"\"\n{note_text}\n\"\"\""}],
    )
    for block in msg.content:
        if block.type == "tool_use":
            return dict(block.input)
    raise RuntimeError("Extraction call did not return the expected tool_use block.")


# --------------------------------------------------------------------------- #
# 2. Referral / triage artifact drafting (drafting guardrails)
# --------------------------------------------------------------------------- #
GUARDRAILS = (
    "You draft a cognitive-decline SCREENING TRIAGE note for a clinician. "
    "Hard rules:\n"
    "- Never state or imply a diagnosis. Report only the classifier's risk flag, "
    "confidence, and which evidence branch applies.\n"
    f"- Include the exact phrase \"{config.REQUIRED_DISCLAIMER}\".\n"
    "- State the evidence basis explicitly (the EEG feature AND the note excerpt) "
    "so a clinician can audit it.\n"
    "- Include the honest PPV framing in plain language.\n"
    "- If the two evidence sources disagree with no explanation, say so explicitly "
    "and recommend clinician review of both sources; do not resolve it.\n"
    "- Be concise and clinical. 120-180 words. No markdown headers longer than a "
    "few words."
)


def draft_referral(branch: dict, risk: dict, intake: dict, note_reading: dict) -> str:
    client = _client()
    ppv = ppv_summary()
    context = {
        "branch": branch,
        "eeg_risk": risk,
        "patient_intake": intake,
        "note_evidence": note_reading,
        "ppv_framing": {
            "range_pct": f"{ppv['ppv_low_pct']}-{ppv['ppv_high_pct']}%",
            "plain_language": ppv["plain_language"],
            "n_subjects": config.PPV["n_subjects"],
        },
        "required_disclaimer": config.REQUIRED_DISCLAIMER,
    }
    user = (
        "Draft the screening triage note for the following case. The branch policy "
        "has ALREADY been decided (branch.recommendation / branch.action) — write the "
        "note consistent with it; do not override it.\n\n"
        f"{json.dumps(context, indent=2)}"
    )
    msg = client.messages.create(
        model=config.get_model_name(),
        max_tokens=700,
        system=GUARDRAILS,
        messages=[{"role": "user", "content": user}],
    )
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    return _enforce_guardrails(text, ppv)


def _enforce_guardrails(text: str, ppv: dict) -> str:
    """Belt-and-suspenders: guarantee required language is present."""
    low = text.lower()
    if config.REQUIRED_DISCLAIMER not in low:
        text += f"\n\nNote: This is a {config.REQUIRED_DISCLAIMER}."
    if "1 in 5" not in low and "ppv" not in low and "correct roughly" not in low:
        text += (f"\n\nAccuracy context: even under generous assumptions, flags like "
                 f"this are correct only about {ppv['ppv_low_pct']}-{ppv['ppv_high_pct']}% "
                 f"of the time (real-world PPV). A reason to look, not a diagnosis.")
    return text
