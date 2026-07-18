"""
Shared scoring for the note-reading detector against the labeled bench.

Used by:
  * tests/score_detector.py   -> data/detector_report.md   (Task 2.3, single-call)
  * tests/ablation_extract.py -> data/ablation_report.md    (Task 2.5, single vs parallel)

`score(extractor)` takes any callable with the extraction contract
(note_text -> dict with mentions_cognitive_complaint / mentions_confound /
confound_type) and scores it against tests/note_bench.jsonl. Keeping the scorer
extractor-agnostic is exactly what lets the ablation run both arms through one
code path.
"""

from __future__ import annotations

import json
import time
from typing import Callable

from src import config
from src.notes.bench import BENCH_PATH, write_jsonl

# keyword -> canonical confound category, for the (approximate, informational)
# confound_type match. The two boolean fields are the headline metrics.
_TYPE_KEYWORDS = {
    "poor_sleep": ("sleep", "insomnia", "rested", "awake", "waking"),
    "sedation": ("sedat", "sedative", "benzo", "lorazepam", "gabapentin",
                 "diphenhydramine", "drows", "groggy", "sleep aid", "medication burden"),
    "acute_illness": ("deliri", "infection", "uti", "illness", "hospital", "acute"),
    "metabolic": ("thyroid", "tsh", "hypothyroid", "glucose", "hypoglyc",
                  "diabet", "metabolic", "liver", "kidney", "renal"),
}


def load_bench() -> list[dict]:
    if not BENCH_PATH.exists():
        write_jsonl()
    return [json.loads(ln) for ln in BENCH_PATH.read_text().strip().splitlines()]


def _type_category(text: str | None) -> str | None:
    if not text:
        return None
    low = text.lower()
    for cat, kws in _TYPE_KEYWORDS.items():
        if any(k in low for k in kws):
            return cat
    return None


def _field_metrics(pairs: list[tuple[bool, bool]]) -> dict:
    """pairs: list of (truth, pred). Positive class = True."""
    tp = sum(1 for t, p in pairs if t and p)
    tn = sum(1 for t, p in pairs if not t and not p)
    fp = sum(1 for t, p in pairs if not t and p)
    fn = sum(1 for t, p in pairs if t and not p)
    n = len(pairs)
    acc = (tp + tn) / n if n else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * prec * rec / (prec + rec)
          if prec == prec and rec == rec and (prec + rec) else float("nan"))
    return {"n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def score(extractor: Callable[[str], dict], label: str = "extractor") -> dict:
    """Run `extractor` on every bench note; return per-field metrics + per-item rows."""
    bench = load_bench()
    complaint_pairs: list[tuple[bool, bool]] = []
    confound_pairs: list[tuple[bool, bool]] = []
    type_hits = 0
    type_total = 0
    rows = []
    errors = 0
    t0 = time.time()
    for b in bench:
        try:
            ev = extractor(b["note"])
        except Exception as e:  # noqa: BLE001
            errors += 1
            rows.append({"id": b["id"], "error": str(e)})
            continue
        pc = bool(ev.get("mentions_cognitive_complaint"))
        pf = bool(ev.get("mentions_confound"))
        complaint_pairs.append((bool(b["cognitive_complaint"]), pc))
        confound_pairs.append((bool(b["confound"]), pf))
        # confound_type match only where truth AND prediction both say confound
        row = {"id": b["id"], "truth_c": b["cognitive_complaint"],
               "pred_c": pc, "truth_f": b["confound"], "pred_f": pf,
               "truth_type": b["confound_type"],
               "pred_type": _type_category(ev.get("confound_type")),
               "excerpt": (ev.get("excerpt") or "")[:120]}
        if b["confound"] and pf:
            type_total += 1
            if row["pred_type"] == b["confound_type"]:
                type_hits += 1
        row["c_ok"] = (row["truth_c"] == pc)
        row["f_ok"] = (row["truth_f"] == pf)
        rows.append(row)
    elapsed = time.time() - t0
    scored = len(complaint_pairs)
    return {
        "label": label,
        "n": len(bench),
        "scored": scored,
        "errors": errors,
        "complaint": _field_metrics(complaint_pairs),
        "confound": _field_metrics(confound_pairs),
        "confound_type_soft": {
            "hits": type_hits, "total": type_total,
            "rate": (type_hits / type_total) if type_total else float("nan"),
        },
        "both_correct": sum(1 for r in rows
                            if r.get("c_ok") and r.get("f_ok")) if scored else 0,
        "elapsed_s": round(elapsed, 1),
        "avg_s_per_note": round(elapsed / scored, 2) if scored else float("nan"),
        "rows": rows,
    }


def _pct(x: float) -> str:
    return f"{x*100:.1f}%" if x == x else "n/a"


def field_table_md(m: dict) -> str:
    return (f"acc **{_pct(m['accuracy'])}** · precision {_pct(m['precision'])} · "
            f"recall {_pct(m['recall'])} · F1 {_pct(m['f1'])}  "
            f"(TP {m['tp']} / FP {m['fp']} / FN {m['fn']} / TN {m['tn']})")
