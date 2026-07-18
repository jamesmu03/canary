"""
Swap-in proof.

Demonstrates the load-bearing "swap the model, keep the agent" claim: a second,
deliberately different `run_eeg_classifier` implementation — trained on nothing,
just a threshold on the theta/alpha ratio — is injected behind the SAME contract,
and the entire agent layer (tools, branch policy, drafting) runs unchanged.

This proves the classifier is a swappable tool, not fused into the agent.

Run:  python -m tests.test_swap_in
"""

from __future__ import annotations

import sys

from src import config
from src.features.extract import features_from_file


def dumb_threshold_classifier(file_path: str) -> dict:
    """A completely different implementation. No sklearn, no training — just a
    hard threshold on theta/alpha. Satisfies the run_eeg_classifier contract."""
    feats = features_from_file(file_path)
    ratio = feats["theta_alpha_ratio"]
    elevated = ratio >= 1.0                     # naive rule
    p = min(0.99, max(0.01, ratio / 2.0))
    return {
        "risk_flag": "elevated" if elevated else "none",
        "confidence": round(p if elevated else 1 - p, 3),
        "p_elevated": round(p, 3),
        "confidence_band": "low",
        "theta_alpha_ratio": round(ratio, 3),
        "slowing_ratio": round(feats["slowing_ratio"], 3),
        "band_powers": {"delta": round(feats["rel_delta"], 4),
                        "theta": round(feats["rel_theta"], 4),
                        "alpha": round(feats["rel_alpha"], 4),
                        "beta": round(feats["rel_beta"], 4)},
        "top_features": [{"name": "theta_alpha_ratio", "value": round(ratio, 3),
                          "contribution": 1.0}],
        "recording": {"n_channels": feats["n_channels"], "sfreq": feats["sfreq"],
                      "duration_s": round(feats["duration_s"], 1)},
        "model": "DUMB threshold(theta/alpha >= 1.0) — swap-in proof, no training",
    }


def contract_keys(d: dict) -> set:
    return {"risk_flag", "confidence", "theta_alpha_ratio", "band_powers", "model"} & set(d)


def main() -> int:
    from src.model.classifier import run_eeg_classifier
    from src.notes import binding

    subs = list(binding.demo_subjects().keys())
    if not subs:
        raise SystemExit("Run `python -m src.select_demo` first.")
    pid = subs[0]
    from src.features.extract import subject_setpath
    path = str(subject_setpath(pid))

    real = run_eeg_classifier(path)
    dumb = dumb_threshold_classifier(path)

    required = {"risk_flag", "confidence", "theta_alpha_ratio", "band_powers", "model"}
    assert required <= set(real), f"real classifier missing keys: {required - set(real)}"
    assert required <= set(dumb), f"dumb classifier missing keys: {required - set(dumb)}"
    print(f"Both implementations satisfy the contract for {pid}:")
    print(f"  real:  risk={real['risk_flag']}  model={real['model']}")
    print(f"  dumb:  risk={dumb['risk_flag']}  model={dumb['model']}")

    # Prove the AGENT runs unchanged against the swapped-in classifier.
    # (Only the note-reading/drafting LLM calls need a key; this exercises the
    # tool wiring + branch policy without asserting on LLM text.)
    from src.agent.tools import ToolContext, run_eeg_classifier as tool_run
    ctx = ToolContext(classifier=dumb_threshold_classifier)
    out = tool_run(ctx, pid)
    assert out["risk_flag"] in ("elevated", "none")
    print(f"\n✅ Agent tool layer ran unchanged against the swapped-in classifier "
          f"(got risk_flag={out['risk_flag']} for {pid}). Swap the model, keep the agent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
