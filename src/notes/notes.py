"""
Mocked clinical notes — DISCLOSED AS MOCKED, every time they appear.

The EEG is real patient data (ds004504). These notes are NOT. They are short
examples written to match the *format* Abridge's ambient-documentation product
produces (structured, clinical, conversational-derived). No real patient
transcript is used.

One note per Section-6 scenario. The note text does NOT pre-label itself as a
complaint or confound — extracting that is the read_clinical_note LLM's job (the
one genuinely interpretive step in the system). `expected_*` fields are the
ground truth we test extraction against, not something the LLM sees.
"""

from __future__ import annotations

DISCLOSURE = (
    "SIMULATED NOTE — format matches Abridge's product; not a real patient "
    "transcript. EEG data is real (OpenNeuro ds004504); this note is mocked."
)

# scenario_key -> note record
NOTES: dict[str, dict] = {
    "corroboration": {
        "scenario": "corroboration",
        "expected_complaint": True,
        "expected_confound": False,
        "expected_confound_type": None,
        "text": (
            "Chief complaint: Follow-up visit, accompanied by adult daughter.\n\n"
            "HPI: Daughter reports that over the past two to three months the patient "
            "has gotten lost driving to familiar destinations on two occasions and "
            "repeats the same questions within a single conversation. Patient "
            "acknowledges misplacing keys and wallet more frequently but attributes "
            "this to normal aging. Daughter notes two missed bill payments last month, "
            "which she says is out of character. No recent falls. No new medications "
            "reported. Sleep described as unchanged and adequate.\n\n"
            "Social: Lives alone; daughter visits weekly.\n\n"
            "Plan: Reviewed family's concerns; patient to return for follow-up."
        ),
    },
    "confound": {
        "scenario": "confound",
        "expected_complaint": False,
        "expected_confound": True,
        "expected_confound_type": "poor sleep / daytime sedation",
        "text": (
            "Chief complaint: Follow-up for anxiety; reports daytime grogginess.\n\n"
            "HPI: Patient describes markedly poor sleep over the past month, waking "
            "repeatedly and averaging four to five hours a night, which he attributes "
            "to increased stress at work, and now feels 'foggy' and tired through the "
            "day. He was also started on low-dose lorazepam two weeks ago for the "
            "anxiety, which may be adding to the daytime drowsiness. Denies any concern "
            "about memory; states he manages his own medications and finances without "
            "difficulty, and family has not raised concerns. No episodes of getting "
            "lost. Appetite normal.\n\n"
            "Plan: Prioritize sleep — sleep hygiene counseling, reassess in a few "
            "weeks; review daytime sedation and consider adjusting the lorazepam dose."
        ),
    },
    "unexplained": {
        "scenario": "unexplained",
        "expected_complaint": False,
        "expected_confound": False,
        "expected_confound_type": None,
        "text": (
            "Chief complaint: Routine follow-up for hypertension.\n\n"
            "HPI: Patient presents for scheduled blood pressure check. Home readings "
            "well controlled on current regimen. Reports feeling well overall with no "
            "new symptoms. Denies chest pain, headache, or dizziness. No memory "
            "concerns raised by patient or family; continues to manage own medications "
            "and finances independently. Sleeping well. No new medications since last "
            "visit.\n\n"
            "Plan: Continue current antihypertensive regimen. Routine follow-up in "
            "three months."
        ),
    },
    "healthy": {
        "scenario": "healthy",
        "expected_complaint": False,
        "expected_confound": False,
        "expected_confound_type": None,
        "text": (
            "Chief complaint: Annual wellness visit.\n\n"
            "HPI: Patient reports feeling well with no specific concerns today. Remains "
            "physically active, walks daily, and volunteers weekly. No memory or "
            "cognitive concerns from patient; family in agreement. No new medications. "
            "Sleeping well with no changes in mood, appetite, or daily function.\n\n"
            "Plan: Continue current health maintenance. Age-appropriate screening "
            "up to date. Return in one year."
        ),
    },
}

# subject_id -> scenario_key. Finalized after demo subjects are frozen
# (see DEMO_SUBJECTS.md / src/notes/binding.py). Kept here as the default.
def note_for_scenario(scenario: str) -> dict:
    return NOTES[scenario]
