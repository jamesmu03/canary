"""
Guardrail test.

Fails the build if any generated triage note is missing the required disclaimer
("screening flag, not a diagnosis") or the honest PPV framing. Also verifies the
two elevated-EEG demo subjects (corroboration vs confound) produced DIFFERENT
recommendations — the single test that proves the branching is real.

Reads the transcripts saved by `python -m src.agent.orchestrate --demo` into
tests/fixtures/. Run:  python -m tests.test_guardrails
"""

from __future__ import annotations

import json
import sys

from src import config


def _has_ppv_language(text: str) -> bool:
    low = text.lower()
    return ("1 in 5" in low or "ppv" in low or "correct roughly" in low
            or "false alarm" in low or "reason to look" in low or "% of the time" in low)


def main() -> int:
    fixtures = config.ROOT / "tests" / "fixtures"
    files = sorted(fixtures.glob("sub-*.json"))
    if not files:
        raise SystemExit("No fixtures — run `python -m src.agent.orchestrate --demo` first.")

    failures = []
    elevated = {}
    for f in files:
        data = json.loads(f.read_text())
        r = data["result"]
        text = r.get("referral_text") or ""
        pid = r["patient_id"]
        has_disc = config.REQUIRED_DISCLAIMER in text.lower()
        has_ppv = _has_ppv_language(text)
        print(f"{'✅' if has_disc and has_ppv else '❌'} {pid} "
              f"[{r.get('branch')}] disclaimer={has_disc} ppv={has_ppv}")
        if not has_disc:
            failures.append(f"{pid}: missing '{config.REQUIRED_DISCLAIMER}'")
        if not has_ppv:
            failures.append(f"{pid}: missing PPV-honesty language")
        if r.get("risk_flag") == "elevated":
            elevated[pid] = r.get("branch_key")

    # branching-is-real check
    print(f"\nElevated-EEG subjects -> branches: {elevated}")
    if len(elevated) >= 2 and len(set(elevated.values())) < 2:
        failures.append("Two elevated-EEG subjects produced the SAME branch — "
                        "branching not demonstrated.")
    elif len(elevated) >= 2:
        print("✅ Same elevated EEG flag -> different branches. Branching is real.")

    if failures:
        print("\nGUARDRAIL FAILURES:")
        for x in failures:
            print(f"  - {x}")
        return 1
    print("\nAll guardrails satisfied.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
