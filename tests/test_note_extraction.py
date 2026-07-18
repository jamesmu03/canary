"""
read_clinical_note extraction test.

Confirms the REAL LLM extraction matches the intended scenario for each mocked
note — i.e. the confound note is flagged as a confound (not a complaint), the
corroboration note as a complaint, and the clean notes as neither. This is the
one genuinely interpretive step; if it regresses, the whole branch logic mis-fires.

Needs ANTHROPIC_API_KEY. Run:  python -m tests.test_note_extraction
"""

from __future__ import annotations

import sys

from src.agent import llm
from src.notes.notes import NOTES


def main() -> int:
    failures = []
    for key, note in NOTES.items():
        ev = llm.extract_note_evidence(note["text"])
        got_c = bool(ev["mentions_cognitive_complaint"])
        got_f = bool(ev["mentions_confound"])
        exp_c = note["expected_complaint"]
        exp_f = note["expected_confound"]
        ok = (got_c == exp_c) and (got_f == exp_f)
        mark = "✅" if ok else "❌"
        print(f"{mark} {key:<14} complaint {got_c} (exp {exp_c}) | "
              f"confound {got_f} (exp {exp_f})")
        print(f"     excerpt: “{ev.get('excerpt','')[:80]}”")
        if not ok:
            failures.append(key)
    if failures:
        print(f"\nFAILED extraction scenarios: {failures}")
        return 1
    print("\nAll 4 note scenarios extracted as intended.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
