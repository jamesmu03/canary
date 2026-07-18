"""
EEG feature extraction (MNE) — band powers + theta/alpha slowing ratio.

The classifier is a small non-LLM model over these features. `features_from_file`
is the pure, path-in / dict-out core that `run_eeg_classifier` calls, so the
whole feature+classify path has a stable contract independent of any subject-ID
bookkeeping.

Run `python -m src.features.extract` to:
  1. extract features for every downloaded subject -> data/features.csv
  2. run the directional-correctness check (AD/FTD theta/alpha > HC) and write
     data/directional_check.md  <-- the single highest-risk checkpoint.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

from src import config
from src.data_download import load_participants

# MNE is noisy on EEGLAB imports; keep the console readable.
warnings.filterwarnings("ignore")


def _relative_band_powers(psd: np.ndarray, freqs: np.ndarray) -> dict[str, float]:
    """psd: (n_channels, n_freqs). Returns channel-averaged RELATIVE band power."""
    total_mask = (freqs >= config.PSD_FMIN) & (freqs <= config.PSD_FMAX)
    total = psd[:, total_mask].sum(axis=1)          # (n_channels,)
    total = np.where(total <= 0, np.nan, total)

    rel: dict[str, float] = {}
    for band, (lo, hi) in config.BANDS.items():
        mask = (freqs >= lo) & (freqs < hi)
        band_power = psd[:, mask].sum(axis=1)       # (n_channels,)
        rel[band] = float(np.nanmean(band_power / total))
    return rel


def features_from_file(file_path: str | Path) -> dict:
    """Load one preprocessed EEG .set and return the model's feature dict.

    This is the stable path-in/dict-out contract used by run_eeg_classifier.
    """
    import mne  # imported lazily so importing this module is cheap

    file_path = str(file_path)
    raw = mne.io.read_raw_eeglab(file_path, preload=True, verbose="ERROR")
    raw.pick("eeg")
    # Light additional cleaning on top of the already-preprocessed derivatives.
    raw.filter(*config.BANDPASS, verbose="ERROR")

    spectrum = raw.compute_psd(
        method="welch",
        fmin=config.PSD_FMIN,
        fmax=config.PSD_FMAX,
        n_fft=config.WELCH_N_FFT,
        verbose="ERROR",
    )
    psd, freqs = spectrum.get_data(return_freqs=True)   # (n_channels, n_freqs)

    rel = _relative_band_powers(psd, freqs)
    theta_alpha = rel["theta"] / rel["alpha"] if rel["alpha"] > 0 else float("nan")
    slowing = (rel["delta"] + rel["theta"]) / (rel["alpha"] + rel["beta"])

    return {
        "rel_delta": rel["delta"],
        "rel_theta": rel["theta"],
        "rel_alpha": rel["alpha"],
        "rel_beta": rel["beta"],
        "theta_alpha_ratio": float(theta_alpha),
        "slowing_ratio": float(slowing),
        "n_channels": int(len(raw.ch_names)),
        "sfreq": float(raw.info["sfreq"]),
        "duration_s": float(raw.times[-1]),
    }


def subject_setpath(subject_id: str) -> Path:
    return config.DERIV_DIR / subject_id / "eeg" / f"{subject_id}_task-{config.TASK}_eeg.set"


def features_for_subject(subject_id: str) -> dict:
    return features_from_file(subject_setpath(subject_id))


# --------------------------------------------------------------------------- #
# Batch extraction + directional check
# --------------------------------------------------------------------------- #
def _downloaded_subjects() -> list[str]:
    return [s for s in config.DOWNLOAD_SUBJECTS if subject_setpath(s).exists()]


def build_feature_table() -> "list[dict]":
    participants = load_participants()
    rows: list[dict] = []
    subjects = _downloaded_subjects()
    print(f"Extracting features for {len(subjects)} downloaded subjects...")
    for i, sub in enumerate(subjects, 1):
        meta = participants.get(sub, {})
        try:
            feats = features_for_subject(sub)
        except Exception as e:  # noqa: BLE001
            print(f"  [{i:2d}/{len(subjects)}] {sub}  FAILED: {e}")
            continue
        row = {
            "subject_id": sub,
            "group": meta.get("group", "?"),
            "label": config.GROUP_LABELS.get(meta.get("group", "?"), "?"),
            "is_elevated": int(meta.get("group") in config.POSITIVE_GROUPS),
            "age": meta.get("age"),
            "mmse": meta.get("mmse"),
            **{k: feats[k] for k in config.FEATURE_COLUMNS},
        }
        rows.append(row)
        print(f"  [{i:2d}/{len(subjects)}] {sub} ({meta.get('group')})  "
              f"theta/alpha={feats['theta_alpha_ratio']:.3f}  "
              f"slowing={feats['slowing_ratio']:.3f}")
    return rows


def save_csv(rows: list[dict]) -> None:
    import csv
    if not rows:
        raise SystemExit("No feature rows extracted — did the download finish?")
    fields = list(rows[0].keys())
    with open(config.FEATURES_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} rows -> {config.FEATURES_CSV}")


def directional_check(rows: list[dict]) -> bool:
    """HIGHEST-RISK CHECKPOINT: AD/FTD should show higher theta/alpha than HC."""
    def mean(vals):
        vals = [v for v in vals if v == v]  # drop NaN
        return sum(vals) / len(vals) if vals else float("nan")

    ad = [r["theta_alpha_ratio"] for r in rows if r["group"] == "A"]
    ftd = [r["theta_alpha_ratio"] for r in rows if r["group"] == "F"]
    hc = [r["theta_alpha_ratio"] for r in rows if r["group"] == "C"]
    ad_s = [r["slowing_ratio"] for r in rows if r["group"] == "A"]
    ftd_s = [r["slowing_ratio"] for r in rows if r["group"] == "F"]
    hc_s = [r["slowing_ratio"] for r in rows if r["group"] == "C"]

    m_ad, m_ftd, m_hc = mean(ad), mean(ftd), mean(hc)
    elevated = [r["theta_alpha_ratio"] for r in rows if r["is_elevated"]]
    m_elev = mean(elevated)
    passed = (m_elev > m_hc) and (m_ad > m_hc)

    lines = [
        "# Directional check — theta/alpha slowing (highest-risk checkpoint)",
        "",
        "Expectation from the literature: AD/FTD subjects show a **higher** "
        "theta/alpha power ratio (cortical slowing) than healthy controls.",
        "",
        "| group | n | mean theta/alpha | mean slowing (δ+θ)/(α+β) |",
        "|-------|---|------------------|--------------------------|",
        f"| Alzheimer's (A) | {len(ad)} | {m_ad:.3f} | {mean(ad_s):.3f} |",
        f"| FTD (F)         | {len(ftd)} | {m_ftd:.3f} | {mean(ftd_s):.3f} |",
        f"| Control (C)     | {len(hc)} | {m_hc:.3f} | {mean(hc_s):.3f} |",
        f"| **Elevated (A+F)** | {len(elevated)} | **{m_elev:.3f}** | — |",
        "",
        f"**Elevated mean ({m_elev:.3f}) {'>' if m_elev > m_hc else '<='} "
        f"HC mean ({m_hc:.3f})** → directional check "
        f"**{'PASSED ✅' if passed else 'FAILED ❌'}**.",
        "",
        ("Proceed to classifier training." if passed else
         "STOP — re-check preprocessing before continuing."),
    ]
    out = config.DATA_DIR / "directional_check.md"
    out.write_text("\n".join(lines) + "\n")

    print("\n" + "=" * 60)
    print("DIRECTIONAL CHECK (theta/alpha):")
    print(f"  AD  mean = {m_ad:.3f}  (n={len(ad)})")
    print(f"  FTD mean = {m_ftd:.3f}  (n={len(ftd)})")
    print(f"  HC  mean = {m_hc:.3f}  (n={len(hc)})")
    print(f"  Elevated (A+F) mean = {m_elev:.3f}  vs  HC = {m_hc:.3f}")
    print(f"  --> {'PASSED ✅' if passed else 'FAILED ❌'}")
    print(f"  wrote {out}")
    print("=" * 60)
    return passed


def main() -> int:
    rows = build_feature_table()
    save_csv(rows)
    ok = directional_check(rows)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
