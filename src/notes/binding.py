"""
Binding of demo subject IDs -> note scenario.

Written by `python -m src.select_demo` into demo_subjects.json after the real
EEG features are computed (so the note scenario matches the subject's measured
EEG pattern). Read here so the rest of the system stays decoupled from it.
"""

from __future__ import annotations

import json

from src import config
from src.notes.notes import NOTES

DEMO_CONFIG_PATH = config.ROOT / "demo_subjects.json"


def _load() -> dict:
    if DEMO_CONFIG_PATH.exists():
        return json.loads(DEMO_CONFIG_PATH.read_text())
    return {}


def demo_subjects() -> dict:
    """Return {subject_id: {scenario, group, label, age, mmse, ...}}."""
    return _load().get("subjects", {})


def scenario_for(subject_id: str) -> str:
    subj = demo_subjects().get(subject_id)
    if not subj:
        raise KeyError(
            f"{subject_id} is not a frozen demo subject — run `python -m src.select_demo`."
        )
    return subj["scenario"]


def note_for(subject_id: str) -> dict:
    return NOTES[scenario_for(subject_id)]
