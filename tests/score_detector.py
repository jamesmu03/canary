"""
Task 2.3 — detector accuracy (single-call arm).

Runs the CURRENT single-call note extractor (llm.extract_note_evidence, forced
tool_choice) against the labeled bench (tests/note_bench.jsonl) and writes
data/detector_report.md with per-field accuracy.

Needs ANTHROPIC_API_KEY. Run:  python -m tests.score_detector
"""

from __future__ import annotations

import sys

from src import config
from src.agent import llm
from src.notes.detector_eval import field_table_md, score


def build_report(res: dict) -> str:
    c, f = res["complaint"], res["confound"]
    t = res["confound_type_soft"]
    lines = [
        "# Detector report — note-reading accuracy (single-call arm)",
        "",
        f"Extractor: **single forced-`tool_choice` call** "
        f"(`llm.extract_note_evidence`, model `{config.get_model_name()}`).",
        f"Bench: **{res['scored']}/{res['n']}** labeled notes scored "
        f"(`tests/note_bench.jsonl`), {res['errors']} error(s).",
        "",
        "| field | accuracy | detail |",
        "|-------|----------|--------|",
        f"| cognitive_complaint | **{c['accuracy']*100:.1f}%** | {field_table_md(c)} |",
        f"| confound | **{f['accuracy']*100:.1f}%** | {field_table_md(f)} |",
        "",
        f"- Both boolean fields correct on **{res['both_correct']}/{res['scored']}** notes.",
        f"- Confound-type soft match (keyword-mapped, informational): "
        f"**{t['hits']}/{t['total']}**"
        + (f" ({t['rate']*100:.0f}%)" if t["total"] else "")
        + ".",
        f"- Throughput: {res['avg_s_per_note']}s per note "
        f"({res['elapsed_s']}s total).",
        "",
        "### Per-note",
        "",
        "| id | complaint (truth/pred) | confound (truth/pred) | ok | excerpt |",
        "|----|------------------------|-----------------------|----|---------|",
    ]
    for r in res["rows"]:
        if "error" in r:
            lines.append(f"| {r['id']} | — | — | ERR | {r['error'][:60]} |")
            continue
        ok = "✅" if (r["c_ok"] and r["f_ok"]) else "❌"
        lines.append(
            f"| {r['id']} | {r['truth_c']}/{r['pred_c']} | "
            f"{r['truth_f']}/{r['pred_f']} | {ok} | {r['excerpt'].replace(chr(10),' ')} |")
    lines += [
        "",
        "Notes are synthetic and disclosed; labels are the intended clinician "
        "judgments (`src/notes/bench.py`). This measures the interpretive note step "
        "in isolation — the one place the system uses an LLM on free text.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    res = score(llm.extract_note_evidence, label="single-call")
    report = build_report(res)
    out = config.DATA_DIR / "detector_report.md"
    out.write_text(report)
    print(report)
    print(f"\nWrote {out}")
    # Loud, honest signal but do not hard-fail on small per-field misses.
    print(f"\nSUMMARY  complaint acc={res['complaint']['accuracy']*100:.1f}%  "
          f"confound acc={res['confound']['accuracy']*100:.1f}%  "
          f"errors={res['errors']}")
    return 0 if res["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
