"""
Task 2.5 — ablation: single-call vs parallel specialists.

Runs BOTH note-extraction arms over the labeled bench and writes
data/ablation_report.md with per-field accuracy, latency, and a per-call-count
cost proxy, plus a one-line stated decision.

Decision rule (from the runbook): adopt parallel ONLY if it beats single-call
beyond noise; within noise, keep single-call and cite the simplicity principle.
Report both numbers regardless.

Needs ANTHROPIC_API_KEY. Run:  python -m tests.ablation_extract
"""

from __future__ import annotations

import sys

from src import config
from src.agent import llm
from src.notes.detector_eval import field_table_md, score

# "Beyond noise" on a ~24-note bench: require parallel to get at least this many
# MORE notes fully correct (both fields) than single-call before we switch.
NOISE_MARGIN_NOTES = 2


def _arm(res: dict, calls_per_note: int) -> list[str]:
    c, f = res["complaint"], res["confound"]
    return [
        f"**{res['label']}** — {calls_per_note} LLM call(s)/note",
        "",
        "| field | accuracy | detail |",
        "|-------|----------|--------|",
        f"| cognitive_complaint | **{c['accuracy']*100:.1f}%** | {field_table_md(c)} |",
        f"| confound | **{f['accuracy']*100:.1f}%** | {field_table_md(f)} |",
        "",
        f"- Both fields correct: **{res['both_correct']}/{res['scored']}**  ·  "
        f"errors {res['errors']}",
        f"- Latency: {res['avg_s_per_note']}s/note ({res['elapsed_s']}s total)  ·  "
        f"~{calls_per_note * res['scored']} calls total",
        "",
    ]


def decide(single: dict, parallel: dict) -> tuple[str, str]:
    gain = parallel["both_correct"] - single["both_correct"]
    if gain >= NOISE_MARGIN_NOTES:
        return ("parallel",
                f"Parallel wins by {gain} notes (both-fields-correct), beyond the "
                f"±{NOISE_MARGIN_NOTES}-note noise band — adopt parallel.")
    return ("single",
            f"Parallel differs by {gain:+d} notes (both-fields-correct), within the "
            f"±{NOISE_MARGIN_NOTES}-note noise band — keep single-call for "
            f"simplicity and lower latency/cost.")


def build_report(single: dict, parallel: dict, choice: str, why: str) -> str:
    lines = [
        "# Ablation report — single-call vs parallel specialists",
        "",
        f"Model `{config.get_model_name()}`, bench `tests/note_bench.jsonl` "
        f"({single['scored']} notes). Per-field accuracy of the note-reading step, "
        "both arms scored through the same extractor-agnostic scorer.",
        "",
        "## Single-call (current default)",
        "",
        *_arm(single, calls_per_note=1),
        "## Parallel specialists",
        "",
        "One focused call for the complaint + one per confounder "
        f"({len(llm._CONFOUND_SPECS)} types), run concurrently, aggregated to the "
        "same contract.",
        "",
        *_arm(parallel, calls_per_note=1 + len(llm._CONFOUND_SPECS)),
        "## Decision",
        "",
        f"**Chosen path: `{choice}`.** {why}",
        "",
        "Both numbers are reported regardless — the artifact is the comparison, not "
        "the winner. Config lives in `src.config.EXTRACTION_MODE` "
        "(env `CANARY_EXTRACTION_MODE`); the combination step stays deterministic "
        "(`config.resolve_branch`), untouched by this choice.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    print("Scoring single-call arm...")
    single = score(llm.extract_note_evidence, label="single-call")
    print(f"  complaint {single['complaint']['accuracy']*100:.1f}%  "
          f"confound {single['confound']['accuracy']*100:.1f}%  "
          f"both {single['both_correct']}/{single['scored']}")
    print("Scoring parallel-specialist arm...")
    parallel = score(llm.extract_note_evidence_parallel, label="parallel")
    print(f"  complaint {parallel['complaint']['accuracy']*100:.1f}%  "
          f"confound {parallel['confound']['accuracy']*100:.1f}%  "
          f"both {parallel['both_correct']}/{parallel['scored']}")

    choice, why = decide(single, parallel)
    report = build_report(single, parallel, choice, why)
    out = config.DATA_DIR / "ablation_report.md"
    out.write_text(report)
    print("\n" + report)
    print(f"Wrote {out}")
    print(f"\nDECISION: {choice} — {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
