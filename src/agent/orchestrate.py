"""
Orchestration — a REAL Claude tool-use loop (this is the agentic core).

Claude is given the five tools and the workflow, and it decides to call them in
sequence, narrating what it finds between steps. The corroboration/contradiction
judgment is what makes this more than a script: the same elevated EEG flag leads
to a different recommendation depending on what the note says, and Claude doesn't
know which situation it's in until it has read the note.

The branch *policy* itself is applied deterministically inside draft_clinical_note
(config.resolve_branch) — inspectable data, not model free-choice. Claude's
agency is in gathering the evidence, interpreting the note, and narrating.

Usage:
    python -m src.agent.orchestrate --demo          # run all frozen demo subjects
    python -m src.agent.orchestrate sub-003         # run one subject
"""

from __future__ import annotations

import json
import sys
from typing import Callable

from src import config
from src.agent import llm
from src.agent.tools import TOOL_SCHEMAS, ToolContext, call_tool
from src.notes import binding

ORCHESTRATOR_SYSTEM = (
    "You are Canary, an agent that triages patients for POSSIBLE cognitive decline "
    "by cross-checking two independent, imperfect evidence sources: a numeric EEG "
    "risk flag and a clinical visit note. You are a SCREENING TRIAGE layer — you "
    "never state or imply a diagnosis.\n\n"
    "For the given patient, use your tools in this order:\n"
    "  1. run_eeg_classifier\n"
    "  2. get_patient_intake\n"
    "  3. read_clinical_note\n"
    "  4. draft_clinical_note   (applies the corroboration/contradiction policy)\n\n"
    "Between steps, narrate in ONE short sentence what you found and what it means "
    "for whether the two sources AGREE or DISAGREE. The core judgment: an elevated "
    "EEG plus a memory/functional complaint corroborates (refer); an elevated EEG "
    "plus a reversible factor (poor sleep, sedation) and no complaint means those "
    "factors degrade the reliability of the reading — address them and re-test "
    "before escalating (do NOT claim the factor caused the EEG slowing); an "
    "elevated EEG plus a clean note is an unexplained disagreement (flag for a "
    "clinician, do not resolve it); a normal EEG plus a complaint still warrants "
    "cognitive testing. After drafting, give a one-line summary. Never diagnose."
)


# The straight-line tool order the fallback replays when the live loop deviates.
# Ends at draft_clinical_note — the final step (no triage queue in this flow).
_STRAIGHT_LINE = [
    ("risk", "run_eeg_classifier"),
    ("intake", "get_patient_intake"),
    ("note_reading", "read_clinical_note"),
    ("draft", "draft_clinical_note"),
]


def _ensure_complete(ctx: ToolContext, patient_id: str) -> None:
    """Guarantee a completed draft, running only the missing tools straight-line.

    Idempotent: each cached step is skipped, so a fully-completed live run adds
    nothing here.
    """
    if all(k in ctx.cache for k in ("risk", "note_reading", "draft")):
        return
    ctx._event(type="narration", patient_id=patient_id,
               text="Completing triage deterministically (fallback).")
    for cache_key, tool_name in _STRAIGHT_LINE:
        if cache_key not in ctx.cache:
            ctx._event(type="tool_call", patient_id=patient_id,
                       tool=tool_name, input={"patient_id": patient_id})
            call_tool(ctx, tool_name, {"patient_id": patient_id})


def run(patient_id: str, emit: Callable[[dict], None] | None = None,
        classifier: Callable[[str], dict] | None = None,
        max_iters: int = 10) -> dict:
    """Drive the full agentic loop for one patient. Returns a result summary."""
    ctx = ToolContext(emit=emit, classifier=classifier)
    client = llm.anthropic_client()

    ctx._event(type="start", patient_id=patient_id)
    messages = [{"role": "user",
                 "content": f"Triage patient {patient_id}. Follow the workflow."}]

    for _ in range(max_iters):
        resp = client.messages.create(
            model=config.get_model_name(),
            max_tokens=2048,
            system=ORCHESTRATOR_SYSTEM,
            tools=TOOL_SCHEMAS,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": resp.content})

        for block in resp.content:
            if block.type == "text" and block.text.strip():
                ctx._event(type="narration", patient_id=patient_id, text=block.text.strip())

        if resp.stop_reason != "tool_use":
            break

        tool_results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            ctx._event(type="tool_call", patient_id=patient_id,
                       tool=block.name, input=dict(block.input))
            out = call_tool(ctx, block.name, dict(block.input))
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": json.dumps(out, default=str),
            })
        messages.append({"role": "user", "content": tool_results})

    # Reliability fallback: the live loop above drives the reasoning feed, but the
    # model can occasionally deviate (skip a step, stop early). If the run is left
    # incomplete, finish it deterministically so EVERY run yields a completed draft.
    # Fires only on deviation; a clean live run is a no-op.
    _ensure_complete(ctx, patient_id)

    draft = ctx.cache.get("draft", {})
    result = {
        "patient_id": patient_id,
        "branch": draft.get("branch", {}).get("name"),
        "branch_key": draft.get("branch", {}).get("key"),
        "priority": draft.get("priority"),
        "risk_flag": ctx.cache.get("risk", {}).get("risk_flag"),
        "theta_alpha_ratio": ctx.cache.get("risk", {}).get("theta_alpha_ratio"),
        "note_complaint": ctx.cache.get("note_reading", {}).get("mentions_cognitive_complaint"),
        "note_confound": ctx.cache.get("note_reading", {}).get("mentions_confound"),
        "referral_text": draft.get("referral_text"),
    }
    ctx._event(type="done", patient_id=patient_id, result=result)
    return {"result": result, "cache": ctx.cache}


def _print_emit(ev: dict) -> None:
    t = ev.get("type")
    if t == "narration":
        print(f"  💬 {ev['text']}")
    elif t == "tool_call":
        print(f"  → {ev['tool']}({ev.get('input')})")
    elif t == "tool_result":
        print(f"    ✓ {ev['tool']}: {ev.get('summary')}")
    elif t == "branch":
        print(f"  🌿 {ev['summary']}")
    elif t == "draft":
        print(f"  📝 drafted (priority={ev['priority']})")


def run_demo() -> int:
    subjects = list(binding.demo_subjects().keys())
    if not subjects:
        raise SystemExit("No frozen demo subjects — run `python -m src.select_demo` first.")
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fixtures = config.ROOT / "tests" / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)

    summary = []
    for sub in subjects:
        print(f"\n{'='*66}\nTRIAGE {sub}  (scenario: {binding.scenario_for(sub)})\n{'='*66}")
        out = run(sub, emit=_print_emit)
        (fixtures / f"{sub}.json").write_text(json.dumps(out, indent=2, default=str))
        r = out["result"]
        summary.append(r)
        print(f"\n  RESULT: branch={r['branch']} priority={r['priority']} "
              f"risk={r['risk_flag']} complaint={r['note_complaint']} confound={r['note_confound']}")

    print(f"\n\n{'#'*66}\nDEMO SUMMARY\n{'#'*66}")
    for r in summary:
        print(f"  {r['patient_id']}: {r['branch']:<28} -> {r['priority']}")

    # The single test that proves agentic branching is real: the two elevated-EEG
    # subjects (corroboration vs confound) must produce DIFFERENT recommendations.
    elevated = [r for r in summary if r["risk_flag"] == "elevated"]
    branches = {r["branch_key"] for r in elevated}
    print(f"\n  Elevated-EEG subjects produced branches: {branches}")
    if len(elevated) >= 2 and len(branches) >= 2:
        print("  ✅ Same EEG flag, different recommendations — branching is real.")
    return 0


def main(argv: list[str]) -> int:
    if "--demo" in argv:
        return run_demo()
    if argv:
        run(argv[0], emit=_print_emit)
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
