"""
Labeled note bench — the rigor spine for measuring the note-reading detector.

24 short, Abridge-style visit notes, each with GROUND-TRUTH labels
`{cognitive_complaint, confound, confound_type}`. These are the intended labels a
clinician would assign; the read_clinical_note LLM extraction is scored against
them (see tests/score_detector.py, data/detector_report.md).

Design goals (Runbook Task 2.2):
  * Larger and harder than the 4 demo scenarios in notes.py.
  * Clear cases AND deliberately ambiguous ones — mild forgetfulness attributed to
    normal aging (NOT a complaint), and a real complaint co-occurring with a
    confound (both true; the branch policy lets the complaint win).
  * Only the DEFENSIBLE confounder set, framed as reversible reliability factors:
        poor_sleep · acute_illness · metabolic · sedation
    (drowsiness/poor sleep, acute illness/delirium, metabolic thyroid/glucose/
    liver-kidney, sedating-medication burden framed as sedation level).

Everything here is SYNTHETIC and disclosed — no real transcript. Notes are written
to match Abridge's ambient-note format (Chief complaint / HPI / Plan), same as
src/notes/notes.py.

Run `python -m src.notes.bench` to (re)generate tests/note_bench.jsonl.

Label rules (must match the extraction contract in src/agent/llm.py):
  cognitive_complaint = True  -> memory/functional loss WITH functional impact,
      getting lost, repeating questions, missing bills/meds, family-reported
      decline. Minor forgetfulness the patient chalks up to normal aging, with no
      functional impact and no family corroboration, is NOT a complaint.
  confound = True  -> a reversible factor that both degrades the reliability of an
      EEG reading and can independently affect cognition/alertness: poor sleep or
      daytime drowsiness, an elevated sedation level, acute illness/delirium, or a
      metabolic disturbance. A stable, non-sedating chronic medication is NOT a
      confound; vague "a bit tired" with no clear factor is NOT a confound.
"""

from __future__ import annotations

import json

from src import config

# Valid confound_type labels come from the single source of truth in config.
CONFOUND_TYPES = set(config.CONFOUNDER_SET) | {None}

# id, cognitive_complaint, confound, confound_type, category, note text
BENCH: list[dict] = [
    # --- clear cognitive complaint, no confound (corroboration-shaped) ---
    {
        "id": "nb-01", "cognitive_complaint": True, "confound": False,
        "confound_type": None, "category": "complaint_clear",
        "note": (
            "Chief complaint: Memory concerns, brought in by spouse.\n\n"
            "HPI: Wife reports the patient has repeated the same questions within a "
            "single conversation for several months and left the stove burner on "
            "twice last week. On one occasion he could not find his way home from the "
            "grocery store he has used for years. Sleep and appetite unchanged. No new "
            "medications.\n\n"
            "Plan: Discussed concerns; return visit arranged."
        ),
    },
    {
        "id": "nb-02", "cognitive_complaint": True, "confound": False,
        "confound_type": None, "category": "complaint_clear",
        "note": (
            "Chief complaint: Follow-up, daughter present.\n\n"
            "HPI: Daughter reports the patient has missed several medication doses and "
            "two utility payments over the past two months, which is new for him. He "
            "recently forgot his granddaughter's name mid-visit. Denies any change in "
            "sleep. No sedating medications. No recent illness.\n\n"
            "Plan: Daughter to assist with medications; follow-up scheduled."
        ),
    },
    {
        "id": "nb-03", "cognitive_complaint": True, "confound": False,
        "confound_type": None, "category": "complaint_clear",
        "note": (
            "Chief complaint: Difficulty with familiar tasks.\n\n"
            "HPI: Retired teacher reports she can no longer follow recipes she has "
            "cooked for decades and got lost walking in her own neighborhood last "
            "month. Husband confirms and notes she now needs reminders for "
            "appointments. Sleeps well, no new medications, no acute illness.\n\n"
            "Plan: Reviewed concerns; will arrange cognitive follow-up."
        ),
    },
    {
        "id": "nb-04", "cognitive_complaint": True, "confound": False,
        "confound_type": None, "category": "complaint_clear",
        "note": (
            "Chief complaint: Word-finding difficulty.\n\n"
            "HPI: Over the past year the patient has had progressive trouble finding "
            "words and, per his son, repeats the same story several times at family "
            "dinners. He has begun writing everything down to cope. No sleep "
            "disturbance, no new or sedating medications, no recent illness.\n\n"
            "Plan: Discussed; follow-up arranged."
        ),
    },
    {
        "id": "nb-05", "cognitive_complaint": True, "confound": False,
        "confound_type": None, "category": "complaint_functional_impact",
        "note": (
            "Chief complaint: Patient reports memory 'isn't what it was.'\n\n"
            "HPI: Beyond the subjective concern, there is clear functional impact: he "
            "forgot to collect a grandchild from school last week, and his wife has "
            "taken over paying the household bills because payments were being missed. "
            "Sleeping normally. No sedating medications. No recent illness.\n\n"
            "Plan: Concerns reviewed with the couple; follow-up planned."
        ),
    },

    # --- clean / routine: neither complaint nor confound ---
    {
        "id": "nb-06", "cognitive_complaint": False, "confound": False,
        "confound_type": None, "category": "clean",
        "note": (
            "Chief complaint: Diabetes follow-up.\n\n"
            "HPI: Well-controlled type 2 diabetes on current regimen; A1c at goal. "
            "Feels well, no cognitive concerns from patient or family. Sleeping well, "
            "no new medications.\n\n"
            "Plan: Continue regimen; routine follow-up."
        ),
    },
    {
        "id": "nb-07", "cognitive_complaint": False, "confound": False,
        "confound_type": None, "category": "clean",
        "note": (
            "Chief complaint: Annual wellness visit.\n\n"
            "HPI: Reports feeling well, remains physically active and volunteers "
            "weekly. No memory or cognitive concerns from patient; family in "
            "agreement. Sleeping well, no new medications.\n\n"
            "Plan: Continue health maintenance; return in one year."
        ),
    },
    {
        "id": "nb-08", "cognitive_complaint": False, "confound": False,
        "confound_type": None, "category": "clean",
        "note": (
            "Chief complaint: Knee osteoarthritis.\n\n"
            "HPI: Here for knee pain management. No memory issues raised; manages own "
            "medications and finances independently. Sleep adequate, no sedating "
            "medications.\n\n"
            "Plan: Physical therapy referral; follow-up as needed."
        ),
    },
    {
        "id": "nb-09", "cognitive_complaint": False, "confound": False,
        "confound_type": None, "category": "clean",
        "note": (
            "Chief complaint: Blood pressure check.\n\n"
            "HPI: Home readings well controlled. Feels well overall, no new symptoms, "
            "no memory concerns from patient or family. Sleeping well; no new "
            "medications since last visit.\n\n"
            "Plan: Continue antihypertensive; routine follow-up."
        ),
    },

    # --- confound only, no complaint (one per defensible type) ---
    {
        "id": "nb-10", "cognitive_complaint": False, "confound": True,
        "confound_type": "poor_sleep", "category": "confound_clear",
        "note": (
            "Chief complaint: Fatigue and daytime fogginess.\n\n"
            "HPI: Describes six weeks of poor sleep, waking repeatedly and averaging "
            "about four hours a night, with grogginess and difficulty concentrating "
            "through the day. Attributes it to stress. Denies memory concerns; manages "
            "his own finances and medications, and family has raised none.\n\n"
            "Plan: Sleep hygiene counseling; reassess in a few weeks."
        ),
    },
    {
        "id": "nb-11", "cognitive_complaint": False, "confound": True,
        "confound_type": "acute_illness", "category": "confound_clear",
        "note": (
            "Chief complaint: Post-hospital follow-up.\n\n"
            "HPI: Recently treated for a urinary tract infection complicated by acute "
            "confusion (delirium) during admission, now resolving. Family reports he "
            "is returning to his usual self at home. No prior cognitive complaints. "
            "Sleeping normally.\n\n"
            "Plan: Complete antibiotics; reassess cognition once fully recovered."
        ),
    },
    {
        "id": "nb-12", "cognitive_complaint": False, "confound": True,
        "confound_type": "metabolic", "category": "confound_clear",
        "note": (
            "Chief complaint: Fatigue and sluggishness.\n\n"
            "HPI: Recent labs show a markedly elevated TSH consistent with new "
            "hypothyroidism. Reports fatigue, cold intolerance, and feeling mentally "
            "slowed over the past couple of months. No prior memory concerns; family "
            "has raised none. Sleep adequate, no sedating medications.\n\n"
            "Plan: Start levothyroxine; recheck thyroid function and reassess."
        ),
    },
    {
        "id": "nb-13", "cognitive_complaint": False, "confound": True,
        "confound_type": "sedation", "category": "confound_clear",
        "note": (
            "Chief complaint: Daytime drowsiness.\n\n"
            "HPI: Recently started on gabapentin and nightly diphenhydramine for "
            "sleep; since then reports feeling groggy and slowed during the day. "
            "Denies memory problems, continues to manage his own finances and "
            "medications, and family has raised no concern.\n\n"
            "Plan: Reduce sedating-medication burden; reassess daytime alertness."
        ),
    },
    {
        "id": "nb-14", "cognitive_complaint": False, "confound": True,
        "confound_type": "metabolic", "category": "confound_clear",
        "note": (
            "Chief complaint: Diabetes management.\n\n"
            "HPI: Recurrent hypoglycemic episodes on the current insulin regimen, with "
            "transient confusion during lows that clears fully once glucose is "
            "corrected. At baseline she is sharp and fully independent; no standing "
            "memory concerns from patient or family.\n\n"
            "Plan: Adjust insulin to avoid hypoglycemia; glucose monitoring."
        ),
    },

    # --- BOTH: a real complaint co-occurring with a confound (ambiguous) ---
    {
        "id": "nb-15", "cognitive_complaint": True, "confound": True,
        "confound_type": "sedation", "category": "both",
        "note": (
            "Chief complaint: Memory concerns, daughter present.\n\n"
            "HPI: Daughter reports six months of the patient getting lost driving to "
            "familiar places and repeating questions. Separately, he was recently "
            "started on a nightly sleep aid and reports some daytime grogginess. The "
            "getting-lost and repetition predate the medication.\n\n"
            "Plan: Reviewed both issues; will arrange cognitive follow-up."
        ),
    },
    {
        "id": "nb-16", "cognitive_complaint": True, "confound": True,
        "confound_type": "metabolic", "category": "both",
        "note": (
            "Chief complaint: Progressive memory decline.\n\n"
            "HPI: Spouse describes a year of worsening short-term memory with missed "
            "appointments and repeated questions. Recent labs also reveal newly "
            "elevated TSH (hypothyroidism), which may be contributing to fatigue and "
            "slowed thinking. Sleep unchanged.\n\n"
            "Plan: Start thyroid replacement and arrange cognitive evaluation."
        ),
    },
    {
        "id": "nb-17", "cognitive_complaint": True, "confound": True,
        "confound_type": "acute_illness", "category": "both",
        "note": (
            "Chief complaint: Follow-up after hospitalization, family present.\n\n"
            "HPI: Even before the recent admission, family reports several months of "
            "missed bill payments and forgetting recent conversations. A delirium "
            "during the hospital stay has only partly cleared. Both a longstanding "
            "decline and an incompletely resolved acute confusion are present.\n\n"
            "Plan: Reassess after full recovery; arrange cognitive workup."
        ),
    },
    {
        "id": "nb-18", "cognitive_complaint": True, "confound": True,
        "confound_type": "poor_sleep", "category": "both",
        "note": (
            "Chief complaint: Cognitive concerns with poor sleep.\n\n"
            "HPI: Wife reports the patient repeats questions and got lost on a "
            "familiar route twice this year. He also sleeps poorly due to chronic back "
            "pain and appears fatigued during the day. The memory issues are present "
            "even on his better-rested days per his wife.\n\n"
            "Plan: Address sleep and pain; arrange cognitive follow-up."
        ),
    },
    {
        "id": "nb-19", "cognitive_complaint": True, "confound": True,
        "confound_type": "sedation", "category": "both",
        "note": (
            "Chief complaint: Word-finding and functional decline.\n\n"
            "HPI: Over the past year, per his son, the patient has trouble finding "
            "words and can no longer manage his own medications. He is also on several "
            "sedating medications contributing to daytime drowsiness. The functional "
            "decline is longstanding and predates the current medication list.\n\n"
            "Plan: Reduce sedating burden and arrange cognitive evaluation."
        ),
    },

    # --- ambiguous: minor forgetfulness attributed to normal aging (NOT a complaint) ---
    {
        "id": "nb-20", "cognitive_complaint": False, "confound": False,
        "confound_type": None, "category": "ambiguous_aging",
        "note": (
            "Chief complaint: Occasional forgetfulness.\n\n"
            "HPI: Patient reports occasionally misplacing keys and blanking on a name, "
            "which he attributes to normal aging. Still works part-time as an "
            "accountant, drives without difficulty, and manages all finances "
            "independently. No functional impact; family reports no concern. Sleeps "
            "well, no new medications.\n\n"
            "Plan: Reassurance; routine follow-up."
        ),
    },
    {
        "id": "nb-21", "cognitive_complaint": False, "confound": False,
        "confound_type": None, "category": "ambiguous_aging",
        "note": (
            "Chief complaint: 'Senior moments.'\n\n"
            "HPI: Reports walking into a room and forgetting why, and occasionally "
            "losing a train of thought. Independent in all activities, sharp on "
            "conversational exam, no missed obligations. No family-reported decline. "
            "No sleep disturbance, no sedating medications.\n\n"
            "Plan: Reassurance; return if progressive."
        ),
    },
    {
        "id": "nb-22", "cognitive_complaint": False, "confound": False,
        "confound_type": None, "category": "ambiguous_aging",
        "note": (
            "Chief complaint: Worried about memory.\n\n"
            "HPI: A close friend was recently diagnosed with dementia, prompting the "
            "visit. The patient denies any actual memory or functional problems, "
            "continues to work and manage the household, and family has noticed "
            "nothing. No sleep issues, no new medications.\n\n"
            "Plan: Reassurance and education; routine follow-up."
        ),
    },

    # --- ambiguous: vague fatigue / benign medication that is NOT a real confound ---
    {
        "id": "nb-23", "cognitive_complaint": False, "confound": False,
        "confound_type": None, "category": "ambiguous_no_confound",
        "note": (
            "Chief complaint: General check-in.\n\n"
            "HPI: Mentions being 'a bit tired lately' but sleeps a normal seven to "
            "eight hours, has no daytime drowsiness, and takes no sedating "
            "medications. No specific reversible factor identified. No memory concerns "
            "from patient or family.\n\n"
            "Plan: Routine labs; follow-up as needed."
        ),
    },
    {
        "id": "nb-24", "cognitive_complaint": False, "confound": False,
        "confound_type": None, "category": "ambiguous_no_confound",
        "note": (
            "Chief complaint: Medication review.\n\n"
            "HPI: Stable for years on a low-dose SSRI for depression, which he "
            "tolerates well with no daytime sedation and no sleep disturbance. No "
            "cognitive concerns from patient or family; fully independent.\n\n"
            "Plan: Continue current medication; routine follow-up."
        ),
    },
]

BENCH_PATH = config.ROOT / "tests" / "note_bench.jsonl"


def _validate() -> None:
    ids = [b["id"] for b in BENCH]
    assert len(ids) == len(set(ids)), "duplicate bench ids"
    for b in BENCH:
        assert b["confound_type"] in CONFOUND_TYPES, f"{b['id']}: bad confound_type"
        # a confound_type is present iff confound is True
        assert bool(b["confound"]) == (b["confound_type"] is not None), \
            f"{b['id']}: confound flag and confound_type disagree"


def write_jsonl() -> int:
    _validate()
    BENCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BENCH_PATH, "w") as f:
        for b in BENCH:
            f.write(json.dumps(b) + "\n")
    return len(BENCH)


def summary() -> dict:
    n = len(BENCH)
    return {
        "n": n,
        "complaint_true": sum(b["cognitive_complaint"] for b in BENCH),
        "confound_true": sum(b["confound"] for b in BENCH),
        "both_true": sum(b["cognitive_complaint"] and b["confound"] for b in BENCH),
        "neither": sum(not b["cognitive_complaint"] and not b["confound"] for b in BENCH),
        "by_confound_type": {
            t: sum(1 for b in BENCH if b["confound_type"] == t)
            for t in ("poor_sleep", "acute_illness", "metabolic", "sedation")
        },
    }


if __name__ == "__main__":
    n = write_jsonl()
    s = summary()
    print(f"Wrote {n} labeled notes -> {BENCH_PATH}")
    print(f"  complaint=True: {s['complaint_true']}   confound=True: {s['confound_true']}"
          f"   both: {s['both_true']}   neither: {s['neither']}")
    print(f"  confound types: {s['by_confound_type']}")
