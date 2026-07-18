"""
Canary — central configuration.

Everything that a future maintainer might reasonably want to *tune* lives here,
NOT scattered through the code or buried in prompts:

  * EEG band definitions and PSD parameters      (feature extraction)
  * the training/demo subject subset             (data download)
  * classifier confidence thresholds
  * the five-branch decision table               (as DATA, not prose)
  * the honest PPV framing numbers

This is a deliberate design choice ("infrastructure now, capability later"): the
*policy* the agent follows should be inspectable and swappable independently of
any model.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DS_DIR = DATA_DIR / "ds004504"
DERIV_DIR = DS_DIR / "derivatives"
PARTICIPANTS_TSV = DATA_DIR / "participants.tsv"
FEATURES_CSV = DATA_DIR / "features.csv"
MODEL_DIR = ROOT / "src" / "model"
MODEL_PATH = MODEL_DIR / "canary_lr.joblib"
NOTES_DIR = ROOT / "src" / "notes"

S3_BASE = "https://s3.amazonaws.com/openneuro.org/ds004504"

# --------------------------------------------------------------------------- #
# EEG signal parameters
# --------------------------------------------------------------------------- #
# Classic EEG bands. theta/alpha is the literature-grounded slowing feature
# we foreground (elevated in AD/FTD vs healthy controls).
BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}
# Additional light cleaning on top of the already-preprocessed derivatives.
BANDPASS = (0.5, 45.0)
PSD_FMIN, PSD_FMAX = 0.5, 45.0     # range over which relative power is normalised
WELCH_N_FFT = 2048                 # ~4 s window at 500 Hz -> ~0.24 Hz resolution
TASK = "eyesclosed"

# The compact feature vector handed to the classifier (order matters — the
# trained model + scaler expect exactly these names in this order).
FEATURE_COLUMNS = [
    "rel_delta",
    "rel_theta",
    "rel_alpha",
    "rel_beta",
    "theta_alpha_ratio",
    "slowing_ratio",   # (delta+theta)/(alpha+beta)
]

# --------------------------------------------------------------------------- #
# Full ds004504 cohort — all 88 subjects.
# Positives (elevated class) = AD + FTD; negatives = healthy controls.
# Groups fall in contiguous ID ranges: AD = 001-036, HC = 037-065, FTD = 066-088.
# --------------------------------------------------------------------------- #
SUBSET_AD = [f"sub-{i:03d}" for i in range(1, 37)]      # 36 Alzheimer's
SUBSET_FTD = [f"sub-{i:03d}" for i in range(66, 89)]    # 23 frontotemporal
SUBSET_HC = [f"sub-{i:03d}" for i in range(37, 66)]     # 29 healthy control
DOWNLOAD_SUBJECTS = SUBSET_AD + SUBSET_FTD + SUBSET_HC

# Group code -> human label. From participants.tsv.
GROUP_LABELS = {"A": "Alzheimer's disease", "F": "Frontotemporal dementia", "C": "Healthy control"}
# Which groups count as the classifier's positive ("elevated") class.
POSITIVE_GROUPS = {"A", "F"}

# --------------------------------------------------------------------------- #
# Classifier decision thresholds (one place to tune as classifier quality improves).
# --------------------------------------------------------------------------- #
# Predicted P(elevated) at/above this -> risk_flag = "elevated".
RISK_FLAG_THRESHOLD = 0.50
# Confidence band labels for narration (applied to the winning-class prob).
CONFIDENCE_BANDS = {"high": 0.75, "moderate": 0.60}   # else "low"

# --------------------------------------------------------------------------- #
# Honest PPV framing. These are the numbers we say OUT LOUD.
# --------------------------------------------------------------------------- #
PPV = {
    "n_subjects": 88,
    "sensitivity": 0.85,
    "specificity": 0.85,
    "base_rate_low": 0.036,   # 8% 65+ prevalence x ~45% undiagnosed
    "base_rate_high": 0.08,   # total dementia prevalence
    # Precomputed PPV range for the plain-language line; see src/model/ppv.py.
    "ppv_low_pct": 17,
    "ppv_high_pct": 33,
}
PPV_PLAIN_LANGUAGE = (
    "A screening flag like this is correct roughly 1 in 5 to 1 in 3 times even "
    "under generous assumptions about the classifier — this is a reason to look, "
    "not a diagnosis."
)
REQUIRED_DISCLAIMER = "screening flag, not a diagnosis"

# --------------------------------------------------------------------------- #
# Pitch framing constants — one source of truth for the UI + docs.
# The note-reading step is a FALSE-POSITIVE FILTER, and there is a fresh
# treatment-timing incentive ("why now"). These are said out loud in the demo.
# --------------------------------------------------------------------------- #
FALSE_POSITIVE_FILTER = (
    "Cross-checking the EEG flag against the clinical note is what limits false "
    "positives before anything reaches a clinician. It doesn't change the "
    "base-rate PPV ceiling — it makes a not-yet-good-enough classifier safe to "
    "put in front of an overworked human by filtering flags the note explains "
    "away or contradicts."
)
WHY_NOW = {
    "headline": "Early detection only recently became actionable.",
    "detail": (
        "Anti-amyloid drugs work only in early-stage disease (MCI or mild "
        "dementia with confirmed amyloid), so the payoff for catching decline "
        "early is roughly two years old — before that, an early flag mostly "
        "bought knowing-without-acting."
    ),
    "drugs": [
        {"name": "lecanemab (Leqembi)", "approval": "full FDA approval July 2023"},
        {"name": "donanemab (Kisunla)", "approval": "full FDA approval July 2024"},
    ],
}

# --------------------------------------------------------------------------- #
# The five-branch decision policy expressed as DATA.
# Key = (eeg_elevated: bool, cognitive_complaint: bool, confound: bool)
# NOTE: when eeg is NOT elevated we only branch on complaint (confound irrelevant),
#       so those keys use confound=None as a wildcard, resolved in agent logic.
# --------------------------------------------------------------------------- #
DECISION_POLICY = {
    "corroboration": {
        "name": "Corroboration",
        "when": "EEG elevated AND note reports a cognitive/functional complaint",
        "priority": "high",
        "recommendation": "refer",
        "action": "Recommend referral to memory/cognitive specialist.",
        "rationale": (
            "Two independent sources agree: the EEG shows a slowing pattern "
            "consistent with dementia, and the visit note independently reports a "
            "cognitive or functional complaint. Cite both in the referral."
        ),
    },
    "confound": {
        "name": "Confound-explained",
        "when": "EEG elevated AND note reports a plausible confound AND no cognitive complaint",
        "priority": "low",
        "recommendation": "address_confound",
        "action": "Resolve the reversible factors first (sleep correction, review sedation), then re-test in ~4-6 weeks after they resolve for a clean signal before escalating; do not drop.",
        "rationale": (
            "Reversible factors in the note (poor sleep, sedation) degrade the "
            "reliability of this reading and independently affect cognition — "
            "resolve them and re-test for a clean signal before escalating."
        ),
    },
    "unexplained": {
        "name": "Unexplained disagreement",
        "when": "EEG elevated AND note is clean (no complaint, no confound)",
        "priority": "medium",
        "recommendation": "clinician_review",
        "action": "Flag for clinician judgment; do NOT silently resolve either way.",
        "rationale": (
            "The two sources disagree and neither explains the other. This is the "
            "hardest case — surface it for a clinician rather than dropping it or "
            "auto-escalating."
        ),
    },
    "eeg_negative_with_complaint": {
        "name": "Negative EEG, positive complaint",
        "when": "EEG NOT elevated AND note reports a cognitive complaint",
        "priority": "medium",
        "recommendation": "cognitive_testing",
        "action": "Recommend follow-up cognitive testing regardless of the EEG result.",
        "rationale": (
            "A normal EEG does not rule out early decline. The clinical complaint "
            "stands on its own and warrants follow-up cognitive testing."
        ),
    },
    "routine": {
        "name": "Routine",
        "when": "EEG NOT elevated AND note is clean",
        "priority": "routine",
        "recommendation": "routine_monitoring",
        "action": "Routine monitoring; no action indicated by this screen.",
        "rationale": (
            "Neither source raises a concern. Lowest-key output — the 'no false "
            "alarm' path."
        ),
    },
}


def resolve_branch(eeg_elevated: bool, cognitive_complaint: bool, confound: bool) -> str:
    """Pure, inspectable mapping from evidence combo -> branch key.

    This is the load-bearing 'branch logic is data, not prose' guarantee: the
    LLM narrates and drafts, but the *policy* is decided here.
    """
    if eeg_elevated:
        if cognitive_complaint:
            return "corroboration"          # complaint wins even if a confound is also present
        if confound:
            return "confound"
        return "unexplained"
    # EEG not elevated
    if cognitive_complaint:
        return "eeg_negative_with_complaint"
    return "routine"


# --------------------------------------------------------------------------- #
# The defensible confounder set — the SINGLE SOURCE OF TRUTH for which reversible
# factors count as a confound. Reversible factors that both degrade the reliability
# of an EEG reading and can independently affect cognition. Framed as sedation
# LEVEL, never as a drug class causing EEG slowing. The parallel specialists
# (src.agent.llm) and the labeled bench (src.notes.bench) both derive from here;
# extend the screen by editing this one dict.
# --------------------------------------------------------------------------- #
CONFOUNDER_SET: dict[str, str] = {
    "poor_sleep": ("poor sleep or daytime drowsiness (insomnia, short or broken "
                   "sleep, fatigue/fogginess attributable to sleep loss)."),
    "acute_illness": ("an acute illness or delirium (recent infection, "
                      "hospitalization with confusion, or a delirium that is "
                      "resolving)."),
    "metabolic": ("a metabolic disturbance that can affect cognition (thyroid, "
                  "e.g. abnormal TSH; glucose, e.g. hypoglycemia; or liver/kidney "
                  "dysfunction)."),
    "sedation": ("an elevated sedation level from sedating-medication burden — "
                 "judge by daytime sedation or grogginess, NOT by naming a drug "
                 "class, and do not assume a low-dose sedative itself alters the "
                 "EEG."),
}

# --------------------------------------------------------------------------- #
# Note-extraction path (single source of truth; see data/ablation_report.md).
#   "single"   = one forced-tool call over the whole note (LOCKED default — the
#                ablation showed parallel is within noise, so single-call wins on
#                simplicity/latency/cost, Runbook Task 2.5).
#   "parallel" = one focused specialist call per confounder + one for the
#                complaint (available via CANARY_EXTRACTION_MODE=parallel).
# --------------------------------------------------------------------------- #
EXTRACTION_MODE = os.environ.get("CANARY_EXTRACTION_MODE", "single")


# --------------------------------------------------------------------------- #
# Model / API config
# --------------------------------------------------------------------------- #
def get_model_name() -> str:
    return os.environ.get("CANARY_MODEL", "claude-sonnet-5")
