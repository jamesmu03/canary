"""
Freeze the TWO demo subjects and bind each to a note scenario.

The demo is the canonical two-patient beat: BOTH patients are flagged by an
elevated AD EEG pattern (same numeric flag), but the clinical note decides the
outcome:

  * ESCALATE  — corroboration note (memory/functional complaint, no confound)
                -> refer to specialist
  * HOLD      — confound note (poor sleep + daytime sedation, no complaint)
                -> address the reversible factors first, do NOT escalate

Same EEG in, different recommendation out — the single beat that proves the
branching is real, not cosmetic. We pick two DISTINCT AD subjects the classifier
flags `elevated` so the "same flag" premise is literally true in the demo.

The other branches (unexplained, eeg-negative-with-complaint, routine) stay in
the policy (config.DECISION_POLICY) as supported logic, just not frozen demo
subjects.

Run: python -m src.select_demo   (after features.csv + trained model exist)
"""

from __future__ import annotations

import json
import sys

from src import config

SCENARIO_LABELS = {"corroboration": "Escalate — EEG + note agree",
                   "confound": "Hold — flag explained by the note"}


def main() -> int:
    import joblib
    import pandas as pd

    if not config.FEATURES_CSV.exists():
        raise SystemExit("Run `python -m src.features.extract` first.")
    if not config.MODEL_PATH.exists():
        raise SystemExit("Run `python -m src.model.train` first.")

    df = pd.read_csv(config.FEATURES_CSV)
    bundle = joblib.load(config.MODEL_PATH)
    pipe = bundle["pipeline"]
    X = df[config.FEATURE_COLUMNS].to_numpy(dtype=float)
    df = df.assign(p_elevated=pipe.predict_proba(X)[:, 1])
    df = df.assign(risk_flag=(df["p_elevated"] >= config.RISK_FLAG_THRESHOLD)
                   .map({True: "elevated", False: "none"}))

    # Two DISTINCT AD subjects the classifier flags elevated, highest theta/alpha
    # first (clearest signal for the live demo).
    ad_elev = df[(df["group"] == "A") & (df["risk_flag"] == "elevated")] \
        .sort_values("theta_alpha_ratio", ascending=False)
    if len(ad_elev) < 2:
        raise SystemExit(
            f"Need 2 elevated AD subjects; only {len(ad_elev)} flagged elevated. "
            f"Elevated AD: {list(ad_elev['subject_id'])}")

    chosen = ad_elev.head(2)["subject_id"].tolist()
    picks = {  # scenario -> subject_id
        "corroboration": chosen[0],
        "confound": chosen[1],
    }

    rows_by_id = {r["subject_id"]: r for _, r in df.iterrows()}
    subjects: dict[str, dict] = {}
    for scen, pid in picks.items():
        r = rows_by_id[pid]
        subjects[pid] = {
            "scenario": scen,                 # also the note key in NOTES
            "scenario_label": SCENARIO_LABELS[scen],
            "expected_branch": scen,
            "group": r["group"],
            "group_label": config.GROUP_LABELS.get(r["group"]),
            "age": int(r["age"]) if r["age"] == r["age"] else None,
            "mmse": int(r["mmse"]) if r["mmse"] == r["mmse"] else None,
            "theta_alpha_ratio": round(float(r["theta_alpha_ratio"]), 3),
            "p_elevated": round(float(r["p_elevated"]), 3),
            "risk_flag": r["risk_flag"],
        }

    (config.ROOT / "demo_subjects.json").write_text(
        json.dumps({"subjects": subjects}, indent=2))
    write_demo_subjects_md(subjects)

    print("Frozen demo subjects (both elevated AD EEG):")
    for pid, m in subjects.items():
        print(f"  {pid}  [{m['scenario']:<14}] group={m['group']} "
              f"MMSE={m['mmse']} θ/α={m['theta_alpha_ratio']} "
              f"risk={m['risk_flag']} P(elev)={m['p_elevated']}")
    if any(subjects[p]["risk_flag"] != "elevated" for p in picks.values()):
        print("  ⚠️  a demo subject is NOT flagged elevated — check data.")
    else:
        print("  ✅ both demo subjects share an ELEVATED EEG flag — "
              "the note is what will differ.")
    return 0


def write_demo_subjects_md(subjects: dict) -> None:
    note_desc = {
        "corroboration": "family-reported memory/functional complaint, no confound",
        "confound": "poor sleep + daytime sedation (low-dose lorazepam noted), no cognitive complaint",
    }
    outcome = {
        "corroboration": "ESCALATE — refer to memory/cognitive specialist, cite both sources",
        "confound": "HOLD — address the confound first, re-test before escalating",
    }
    lines = [
        "# Frozen demo subjects",
        "",
        "**Two patients, both flagged by an elevated AD EEG pattern.** Real ds004504 "
        "subject IDs — EEG, age, and MMSE are real data. Each is paired with ONE "
        "mocked, disclosed Abridge-style note (`src/notes/notes.py`). Picked *after* "
        "feature extraction so both genuinely carry an `elevated` flag; the note is "
        "the only thing that differs.",
        "",
        "| scenario | subject | group | MMSE | θ/α ratio | EEG flag | note says | outcome |",
        "|----------|---------|-------|------|-----------|----------|-----------|---------|",
    ]
    for scen in ("corroboration", "confound"):
        pid = next((p for p, m in subjects.items() if m["scenario"] == scen), None)
        if not pid:
            continue
        m = subjects[pid]
        lines.append(
            f"| {m['scenario_label']} | {pid} | {m['group_label']} | {m['mmse']} | "
            f"{m['theta_alpha_ratio']} | {m['risk_flag']} | {note_desc[scen]} | "
            f"{outcome[scen]} |")
    lines += [
        "",
        "### Why these picks",
        "- **Both are AD subjects the classifier independently flags `elevated`.** The "
        "two patients present with the *same numeric EEG flag*.",
        "- **The only difference is the note.** One note corroborates the flag with a "
        "memory complaint (→ escalate); the other explains it away with poor sleep and "
        "daytime sedation (→ hold). A fixed rule can't make that distinction — it "
        "doesn't know poor sleep matters until it reads the note.",
        "",
        "Note: the EEG is real patient data from a public research dataset; the note "
        "is a mocked example matching the format Abridge's product produces.",
    ]
    (config.ROOT / "DEMO_SUBJECTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
