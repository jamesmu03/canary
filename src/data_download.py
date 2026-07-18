"""
Download a targeted subset of OpenNeuro ds004504 (preprocessed derivatives).

We deliberately do NOT pull the full multi-GB dataset. We pull:
  * participants.tsv (all 88 subjects' group/age/MMSE — tiny)
  * dataset_description.json
  * the preprocessed EEG .set for the subjects in config.DOWNLOAD_SUBJECTS

The preprocessed derivatives are already filtered / re-referenced / ICA-cleaned
per the dataset paper, which gives a cleaner slowing signal for the directional
check than the raw recordings.

Files are streamed straight from the public S3 bucket (no openneuro CLI needed),
which is faster and has fewer moving parts for a hackathon build.

Usage:
    python -m src.data_download
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

from src import config


def _deriv_url(sub: str) -> str:
    return f"{config.S3_BASE}/derivatives/{sub}/eeg/{sub}_task-{config.TASK}_eeg.set"


def _download(url: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest.stat().st_size
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        size = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            size += len(chunk)
    tmp.rename(dest)
    return size


def load_participants() -> dict[str, dict]:
    """Parse participants.tsv -> {sub: {gender, age, group, mmse}}."""
    rows: dict[str, dict] = {}
    text = config.PARTICIPANTS_TSV.read_text().strip().splitlines()
    header = text[0].split("\t")
    for line in text[1:]:
        cols = [c.strip() for c in line.split("\t")]
        rec = dict(zip(header, cols))
        rows[rec["participant_id"]] = {
            "gender": rec.get("Gender", ""),
            "age": int(rec["Age"]) if rec.get("Age") else None,
            "group": rec.get("Group", ""),
            "mmse": int(rec["MMSE"]) if rec.get("MMSE") else None,
        }
    return rows


def write_manifest(participants: dict[str, dict], downloaded: list[str]) -> None:
    lines = [
        "# ds004504 — download manifest",
        "",
        "Raw/preprocessed EEG `.set` files are git-ignored (see `.gitignore`). "
        "This manifest records exactly which subjects were pulled and their labels.",
        "",
        "Source: OpenNeuro ds004504 — *A dataset of EEG recordings from Alzheimer's "
        "disease, Frontotemporal dementia and Healthy subjects* "
        "(preprocessed `derivatives/`).",
        "",
        f"**Downloaded {len(downloaded)} of 88 subjects** (targeted subset — see "
        "`src/config.py:DOWNLOAD_SUBJECTS`).",
        "",
        "| subject | group | label | age | MMSE |",
        "|---------|-------|-------|-----|------|",
    ]
    for sub in downloaded:
        p = participants.get(sub, {})
        g = p.get("group", "?")
        lines.append(
            f"| {sub} | {g} | {config.GROUP_LABELS.get(g, '?')} | "
            f"{p.get('age', '?')} | {p.get('mmse', '?')} |"
        )
    n_ad = sum(1 for s in downloaded if participants.get(s, {}).get("group") == "A")
    n_ftd = sum(1 for s in downloaded if participants.get(s, {}).get("group") == "F")
    n_hc = sum(1 for s in downloaded if participants.get(s, {}).get("group") == "C")
    lines += [
        "",
        f"Breakdown: **{n_ad} AD + {n_ftd} FTD + {n_hc} HC** "
        f"= {n_ad + n_ftd} elevated / {n_hc} control.",
        "",
        "Full cohort is 36 AD + 23 FTD + 29 HC = 88. We train on the subset above; "
        "the honest small-n framing still applies.",
    ]
    (config.DATA_DIR / "MANIFEST.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    # dataset_description.json (small, nice to have for provenance)
    try:
        _download(f"{config.S3_BASE}/dataset_description.json",
                  config.DS_DIR / "dataset_description.json")
    except Exception as e:  # noqa: BLE001
        print(f"  (dataset_description.json skipped: {e})")

    participants = load_participants()
    print(f"Parsed participants.tsv: {len(participants)} subjects total.")

    downloaded: list[str] = []
    for i, sub in enumerate(config.DOWNLOAD_SUBJECTS, 1):
        dest = config.DERIV_DIR / sub / "eeg" / f"{sub}_task-{config.TASK}_eeg.set"
        try:
            size = _download(_deriv_url(sub), dest)
            downloaded.append(sub)
            print(f"[{i:2d}/{len(config.DOWNLOAD_SUBJECTS)}] {sub} "
                  f"({participants.get(sub, {}).get('group', '?')})  {size/1e6:5.1f} MB")
        except Exception as e:  # noqa: BLE001
            print(f"[{i:2d}/{len(config.DOWNLOAD_SUBJECTS)}] {sub}  FAILED: {e}")

    write_manifest(participants, downloaded)
    print(f"\nDone. {len(downloaded)}/{len(config.DOWNLOAD_SUBJECTS)} subjects. "
          f"Manifest -> {config.DATA_DIR / 'MANIFEST.md'}")
    return 0 if len(downloaded) == len(config.DOWNLOAD_SUBJECTS) else 1


if __name__ == "__main__":
    sys.exit(main())
