"""
run_eeg_classifier — the swappable classifier contract.

    run_eeg_classifier(file_path: str) -> dict

CONTRACT (this is load-bearing for the "swap the model, keep the agent" claim):
  input:  path to a raw/preprocessed EEG .set file
  output: {
      "risk_flag": "elevated" | "none",
      "confidence": float,                 # P(winning class), 0..1
      "p_elevated": float,                 # P(elevated), 0..1
      "confidence_band": "high|moderate|low",
      "theta_alpha_ratio": float,
      "band_powers": {"delta":.., "theta":.., "alpha":.., "beta":..},
      "top_features": [ {name, value}, ... ],
      "model": str,                        # which implementation produced this
  }

Any future classifier (10k-subject multi-site model, one that adds MCI staging,
etc.) only needs to satisfy THIS signature — zero changes to the agent layer.
`tests/test_swap_in.py` proves that with a deliberately different implementation.
"""

from __future__ import annotations

from pathlib import Path

from src import config
from src.features.extract import features_from_file


def _confidence_band(conf: float) -> str:
    if conf >= config.CONFIDENCE_BANDS["high"]:
        return "high"
    if conf >= config.CONFIDENCE_BANDS["moderate"]:
        return "moderate"
    return "low"


_CACHE: dict = {}


def _load_model():
    if "model" not in _CACHE:
        import joblib
        if not config.MODEL_PATH.exists():
            raise SystemExit("No trained model — run `python -m src.model.train`.")
        _CACHE["model"] = joblib.load(config.MODEL_PATH)
    return _CACHE["model"]


def run_eeg_classifier(file_path: str) -> dict:
    """Primary implementation: trained logistic-regression pipeline."""
    import numpy as np

    bundle = _load_model()
    pipe = bundle["pipeline"]
    feats = features_from_file(file_path)

    x = np.array([[feats[c] for c in config.FEATURE_COLUMNS]], dtype=float)
    p_elevated = float(pipe.predict_proba(x)[0, 1])
    risk_flag = "elevated" if p_elevated >= config.RISK_FLAG_THRESHOLD else "none"
    confidence = p_elevated if risk_flag == "elevated" else 1.0 - p_elevated

    # Interpretable "why": signed contribution of each standardized feature.
    scaler = pipe.named_steps["scaler"]
    lr = pipe.named_steps["lr"]
    z = (x[0] - scaler.mean_) / scaler.scale_
    contrib = z * lr.coef_[0]
    order = np.argsort(-np.abs(contrib))
    top_features = [
        {"name": config.FEATURE_COLUMNS[i],
         "value": round(float(x[0][i]), 4),
         "contribution": round(float(contrib[i]), 3)}
        for i in order[:3]
    ]

    return {
        "risk_flag": risk_flag,
        "confidence": round(confidence, 3),
        "p_elevated": round(p_elevated, 3),
        "confidence_band": _confidence_band(confidence),
        "theta_alpha_ratio": round(feats["theta_alpha_ratio"], 3),
        "slowing_ratio": round(feats["slowing_ratio"], 3),
        "band_powers": {
            "delta": round(feats["rel_delta"], 4),
            "theta": round(feats["rel_theta"], 4),
            "alpha": round(feats["rel_alpha"], 4),
            "beta": round(feats["rel_beta"], 4),
        },
        "top_features": top_features,
        "recording": {"n_channels": feats["n_channels"],
                      "sfreq": feats["sfreq"],
                      "duration_s": round(feats["duration_s"], 1)},
        "model": f"logreg-band-power (trained on {bundle['loso']['n']} subjects)",
    }


if __name__ == "__main__":
    import json
    import sys
    from src.features.extract import subject_setpath

    target = sys.argv[1] if len(sys.argv) > 1 else "sub-003"
    path = target if Path(target).exists() else str(subject_setpath(target))
    print(json.dumps(run_eeg_classifier(path), indent=2))
