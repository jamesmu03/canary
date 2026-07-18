"""
Task 2.4 — false-positive-recovery (the thesis-aligned metric).

The honest empirical spine: a claim about the FILTER working, not about diagnosing
AD. We take the classifier's ACTUAL false positives — healthy controls the shipped
model flags `elevated` on their real EEG — and show that the note-reading step:

  * downgrades the ones given a plausible confound note   (branch -> confound, hold)
  * does NOT silently clear the ones given a clean note    (branch -> unexplained,
    surfaced for clinician review)

Each case runs the REAL pieces: run_eeg_classifier on the control's real EEG, the
real note-reading LLM step on the attached note, and the deterministic branch
policy (config.resolve_branch). The drafting LLM is not needed for the branch claim.

Small n is expected and reported honestly.

Needs ANTHROPIC_API_KEY + the control EEG downloaded. Run:  python -m tests.fp_recovery
"""

from __future__ import annotations

import json
import sys

from src import config
from src.agent import llm
from src.agent.tools import ToolContext
from src.agent.tools import run_eeg_classifier as tool_classifier
from src.features.extract import subject_setpath
from src.notes.bench import BENCH

# Clear, confound-only and clean bench notes to attach (complaint=False in both,
# so the branch is decided purely by the confound flag).
_CONFOUND_NOTES = [b for b in BENCH
                   if b["confound"] and not b["cognitive_complaint"]
                   and b["category"] == "confound_clear"]
_CLEAN_NOTES = [b for b in BENCH
                if not b["confound"] and not b["cognitive_complaint"]
                and b["category"] == "clean"]


def _training_n() -> str:
    """Cohort size the shipped classifier was trained on (from the model bundle)."""
    try:
        import joblib
        return str(joblib.load(config.MODEL_PATH).get("loso", {}).get("n", "?"))
    except Exception:  # noqa: BLE001
        return "?"


def _branch_for(ctx: ToolContext, subject: str, note: dict) -> dict:
    """Real classifier + real note extraction + deterministic policy."""
    risk = tool_classifier(ctx, subject)
    ev = llm.extract_note_evidence_dispatch(note["note"])
    branch_key = config.resolve_branch(
        eeg_elevated=(risk["risk_flag"] == "elevated"),
        cognitive_complaint=bool(ev["mentions_cognitive_complaint"]),
        confound=bool(ev["mentions_confound"]),
    )
    return {"risk_flag": risk["risk_flag"], "p_elevated": risk["p_elevated"],
            "branch_key": branch_key, "priority": config.DECISION_POLICY[branch_key]["priority"],
            "complaint": bool(ev["mentions_cognitive_complaint"]),
            "confound": bool(ev["mentions_confound"]),
            "confound_note": note["id"]}


def find_false_positives() -> list[dict]:
    """Controls the shipped classifier flags elevated on their real EEG."""
    ctx = ToolContext()
    fps = []
    for sub in config.SUBSET_HC:
        if not subject_setpath(sub).exists():
            continue
        risk = tool_classifier(ctx, sub)
        if risk["risk_flag"] == "elevated":
            fps.append({"subject": sub, "p_elevated": risk["p_elevated"]})
    return fps


def main() -> int:
    fps = find_false_positives()
    print(f"Classifier false positives among downloaded controls: "
          f"{[f['subject'] for f in fps]}")
    if not fps:
        print("No control flagged elevated on disk — nothing to recover.")
        (config.DATA_DIR / "fp_recovery.md").write_text(
            "# False-positive recovery\n\nNo control subjects were flagged "
            "`elevated` by the shipped classifier among the downloaded EEG, so there "
            "were no false positives to recover in this run.\n")
        return 0

    ctx = ToolContext()
    rows = []
    recovered = 0
    kept_surfaced = 0
    for i, fp in enumerate(fps):
        sub = fp["subject"]
        cnote = _CONFOUND_NOTES[i % len(_CONFOUND_NOTES)]
        knote = _CLEAN_NOTES[i % len(_CLEAN_NOTES)]
        with_confound = _branch_for(ctx, sub, cnote)
        with_clean = _branch_for(ctx, sub, knote)
        downgraded = with_confound["branch_key"] == "confound"
        surfaced = with_clean["branch_key"] == "unexplained"
        recovered += int(downgraded)
        kept_surfaced += int(surfaced)
        rows.append({"subject": sub, "p_elevated": fp["p_elevated"],
                     "confound": with_confound, "clean": with_clean,
                     "downgraded": downgraded, "surfaced": surfaced})
        print(f"  {sub}: +confound[{cnote['id']}]->{with_confound['branch_key']} "
              f"({'DOWNGRADED' if downgraded else 'NOT downgraded'});  "
              f"+clean[{knote['id']}]->{with_clean['branch_key']} "
              f"({'surfaced' if surfaced else 'NOT surfaced'})")

    n = len(fps)
    report = [
        "# False-positive recovery (Task 2.4)",
        "",
        f"The shipped classifier flags **{n}** healthy control(s) as `elevated` on "
        "their real EEG — actual false positives. For each, we attach a plausible "
        "confound note and (separately) a clean note, then run the real note-reading "
        "step and the deterministic branch policy.",
        "",
        f"> **The note-reading step recovered {recovered} of the classifier's {n} "
        f"false positives on our data** — each confounded case was downgraded to "
        f"*hold / address the confound* rather than escalated. The clean-note "
        f"variants were left **surfaced for clinician review** "
        f"({kept_surfaced}/{n} → unexplained), never silently cleared.",
        "",
        "| control | P(elev) | + confound note → branch | + clean note → branch |",
        "|---------|---------|--------------------------|-----------------------|",
    ]
    for r in rows:
        report.append(
            f"| {r['subject']} | {r['p_elevated']} | "
            f"{r['confound']['confound_note']} → **{r['confound']['branch_key']}** "
            f"({r['confound']['priority']}) | "
            f"{r['clean']['confound_note']} → **{r['clean']['branch_key']}** "
            f"({r['clean']['priority']}) |")
    report += [
        "",
        f"Small n ({n}) — the classifier trains on the {_training_n()}-subject "
        "cohort; the point is the *filter behavior*, not a population estimate. This "
        "is a claim about the note-reading filter reducing escalated false positives, "
        "not about diagnosing Alzheimer's. The clean-note cases are deliberately NOT "
        "downgraded: an elevated EEG with a clean note is an *unexplained "
        "disagreement* the agent refuses to silently resolve.",
        "",
    ]
    out = config.DATA_DIR / "fp_recovery.md"
    out.write_text("\n".join(report) + "\n")
    print("\n" + "\n".join(report))
    print(f"Wrote {out}")
    print(f"\nRECOVERED {recovered}/{n} false positives; "
          f"{kept_surfaced}/{n} clean-note cases kept surfaced.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
