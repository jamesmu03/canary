<p align="center">
  <img src="assets/canary-logo.png" alt="Canary" width="620" />
</p>

<h1 align="center">Canary</h1>
<p align="center"><b>An EEG + clinical-note cognitive-decline <i>triage</i> agent.</b><br>
Not a diagnosis — a screening layer that decides who a clinician should look at first.</p>

<p align="center"><i>A canary doesn't diagnose the mine, it just tells the crew who to check first.</i></p>

---

Canary takes two independent, imperfect sources of evidence about one patient — a
numeric **EEG risk flag** (from a real, small, non-LLM classifier) and a free-text
**clinical visit note** (Abridge-style, mocked & disclosed) — and an agent reasons
about whether they **corroborate or contradict** each other, then drafts the
referral / triage artifact a clinic would actually use.

Built for the *Abridge × Anthropic × Lightspeed — Agents for Healthcare Clinics*
hackathon. The honest PPV math and what was deliberately *not* built are covered
below.

## The demo in one sentence

**Two patients, the same elevated EEG flag, opposite recommendations — because the
note decides.** One note reports a memory complaint (→ **escalate**, refer); the
other explains the flag away with a new sedative (→ **hold**, address the confound
first). A fixed script can't do that: it doesn't know a sedative matters until it
reads the note.

## The two load-bearing claims

1. **It's genuinely agentic.** The core isn't "score → template." It's
   evidence-dependent branching: the same elevated EEG flag produces a *different*
   recommendation depending on what the note says. The branch policy is inspectable
   data ([`src/config.py`](src/config.py) `DECISION_POLICY`), not prose in a prompt;
   the note interpretation is a real LLM call.
2. **Infrastructure now, capability later.** We are *not* claiming today's
   classifier (30-subject subset of an 88-subject dataset) is good enough — the PPV
   math says it isn't (**~17–33%** real-world PPV, most positives are false alarms).
   We're claiming this is the right *shape* for when a better model arrives. The
   classifier is a swappable tool behind a fixed contract;
   [`tests/test_swap_in.py`](tests/test_swap_in.py) proves the agent runs unchanged
   against a completely different classifier. **Swap the model, keep the agent.**

The clinical-note step is the **false-positive filter** that makes a
not-yet-good-enough classifier safe to put in front of an overworked clinician. And
the reason to build it *now*: anti-amyloid drugs (lecanemab 2023, donanemab 2024)
only work in early-stage disease, so early detection just became actionable.

## Verified results (real data)

| check | result |
|---|---|
| Directional check (θ/α slowing) | **PASS** — elevated (AD+FTD) mean **2.08** > HC **1.21** ([`data/directional_check.md`](data/directional_check.md)) |
| Classifier (leave-one-subject-out) | acc **0.70**, AUC **0.74**, sens 0.63, spec 0.79 ([`data/classifier_report.md`](data/classifier_report.md)) |
| Agent branching | same elevated flag → **different** recommendation (escalate vs hold) — [`tests/test_guardrails.py`](tests/test_guardrails.py) |
| Swap-in proof | agent runs unchanged against a different classifier — [`tests/test_swap_in.py`](tests/test_swap_in.py) |

## Architecture

```
Raw EEG (.set) ─► feature extraction (MNE) ─► classifier (sklearn) ─► risk JSON
                                                                         │
Clinical note (mocked) ──────────────────────────────────────────────────┤
                                                                         ▼
                          Claude agent orchestration (5 tools)
              run_eeg_classifier · get_patient_intake · read_clinical_note
                    · draft_clinical_note · log_to_triage_queue
                                                                         │
                                                                         ▼
              FastAPI + single-page UI — live reasoning feed (which branch fired)
```

The **classifier never uses an LLM**. The **note-reading step is the one place** an
LLM does real interpretive work (complaint vs. confound from free text).

## Quickstart

```bash
# 1. Install (into a venv). scipy is pinned <1.15 for MNE 1.7.1 compatibility.
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Add your Anthropic key
cp .env.example .env      # then edit .env and paste your key

# 3. Download the targeted EEG subset (~30 subjects; several minutes).
#    Required before the agent can run — raw EEG is git-ignored.
python -m src.data_download

# 4. Extract features (+ directional check), train, freeze the 2 demo subjects
python -m src.features.extract
python -m src.model.train
python -m src.select_demo

# 5. Run the agent on both demo subjects in the terminal (no UI)
python -m src.agent.orchestrate --demo

# 6. Launch the demo UI
uvicorn src.app:app --reload    # open http://localhost:8000
```

> A trained model, the extracted `features.csv`, and the frozen `demo_subjects.json`
> are committed, so steps 4 can be skipped — but step 3 (EEG download) is still
> required for live inference, since the raw recordings stay out of git.

## Repo layout

| path | what |
|------|------|
| `src/config.py` | all tunable knobs: bands, subset, thresholds, **decision policy**, pitch constants |
| `src/data_download.py` | targeted ds004504 download + `data/MANIFEST.md` |
| `src/features/` | MNE feature extraction (band powers, theta/alpha ratio) |
| `src/model/` | classifier train + `run_eeg_classifier` swappable contract + PPV math |
| `src/notes/` | mocked, disclosed Abridge-style clinical notes + demo binding |
| `src/agent/` | the 5 tools + real Claude tool-use orchestration loop |
| `src/app.py`, `src/ui/` | FastAPI server (SSE reasoning feed) + single-page UI |
| `DEMO_SUBJECTS.md` | frozen demo-subject rationale |

## Honesty notes

- **EEG is real** patient data (OpenNeuro ds004504). Only the **clinical notes are
  mocked**, and disclosed as such everywhere they appear.
- The classifier distinguishes *already-diagnosed* AD/FTD from healthy controls. It
  is **not** validated as a presymptomatic predictor.
