# Frozen demo subjects

**Two patients, both flagged by an elevated AD EEG pattern.** Real ds004504 subject IDs — EEG, age, and MMSE are real data. Each is paired with ONE mocked, disclosed Abridge-style note (`src/notes/notes.py`). Picked *after* feature extraction so both genuinely carry an `elevated` flag; the note is the only thing that differs.

| scenario | subject | group | MMSE | θ/α ratio | EEG flag | note says | outcome |
|----------|---------|-------|------|-----------|----------|-----------|---------|
| Escalate — EEG + note agree | sub-027 | Alzheimer's disease | 16 | 4.72 | elevated | family-reported memory/functional complaint, no confound | ESCALATE — refer to memory/cognitive specialist, cite both sources |
| Hold — flag explained by the note | sub-029 | Alzheimer's disease | 16 | 3.53 | elevated | poor sleep + daytime sedation (low-dose lorazepam noted), no cognitive complaint | HOLD — address the confound first, re-test before escalating |

### Why these picks
- **Both are AD subjects the classifier independently flags `elevated`.** The two patients present with the *same numeric EEG flag*.
- **The only difference is the note.** One note corroborates the flag with a memory complaint (→ escalate); the other explains it away with poor sleep and daytime sedation (→ hold). A fixed rule can't make that distinction — it doesn't know poor sleep matters until it reads the note.

Note: the EEG is real patient data from a public research dataset; the note is a mocked example matching the format Abridge's product produces.
