"""
Train the risk classifier: elevated (AD/FTD) vs none (healthy control).

Small dataset -> we report honest numbers:
  * leave-one-subject-out (LOSO) cross-validated accuracy / AUC / confusion matrix
  * then fit the final model on all rows and persist it (scaler + LR in one pipe).

This is deliberately a small, interpretable, NON-LLM model over band-power
features. The LLM never touches raw signal.

Run: python -m src.model.train
"""

from __future__ import annotations

import sys

import numpy as np

from src import config


def main() -> int:
    import joblib
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, confusion_matrix,
                                  roc_auc_score)
    from sklearn.model_selection import LeaveOneOut, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if not config.FEATURES_CSV.exists():
        raise SystemExit("Run `python -m src.features.extract` first (no features.csv).")

    df = pd.read_csv(config.FEATURES_CSV)
    X = df[config.FEATURE_COLUMNS].to_numpy(dtype=float)
    y = df["is_elevated"].to_numpy(dtype=int)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    print(f"Training on {len(y)} subjects: {n_pos} elevated (AD/FTD), {n_neg} control.")

    def make_pipe() -> Pipeline:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ])

    # --- honest LOSO cross-validation ---
    loo = LeaveOneOut()
    proba = cross_val_predict(make_pipe(), X, y, cv=loo, method="predict_proba")[:, 1]
    preds = (proba >= config.RISK_FLAG_THRESHOLD).astype(int)

    acc = accuracy_score(y, preds)
    try:
        auc = roc_auc_score(y, proba)
    except ValueError:
        auc = float("nan")
    cm = confusion_matrix(y, preds, labels=[1, 0])   # rows/cols order: elevated, control
    tp, fn = cm[0]
    fp, tn = cm[1]
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")

    print("\nLeave-one-subject-out cross-validation:")
    print(f"  accuracy = {acc:.3f}")
    print(f"  AUC      = {auc:.3f}")
    print(f"  sensitivity (recall of elevated) = {sens:.3f}")
    print(f"  specificity                      = {spec:.3f}")
    print(f"  confusion [ [TP FN] [FP TN] ] = {cm.tolist()}")

    # --- fit final model on ALL data, persist ---
    final = make_pipe().fit(X, y)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": final, "feature_columns": config.FEATURE_COLUMNS,
         "loso": {"accuracy": acc, "auc": auc, "sensitivity": sens,
                  "specificity": spec, "n": len(y), "n_pos": n_pos, "n_neg": n_neg}},
        config.MODEL_PATH,
    )
    print(f"\nSaved model -> {config.MODEL_PATH}")

    # --- honest report file ---
    report = [
        "# Classifier report (leave-one-subject-out)",
        "",
        f"- Subjects: **{len(y)}** ({n_pos} elevated AD/FTD, {n_neg} healthy control) "
        "— a small subset of ds004504's 88.",
        "- Model: StandardScaler + LogisticRegression (class_weight=balanced) over "
        f"`{config.FEATURE_COLUMNS}`.",
        "- Task: distinguish **already-diagnosed** AD/FTD from controls — NOT "
        "presymptomatic prediction.",
        "",
        "| metric | LOSO value |",
        "|--------|-----------|",
        f"| accuracy | {acc:.3f} |",
        f"| AUC | {auc:.3f} |",
        f"| sensitivity | {sens:.3f} |",
        f"| specificity | {spec:.3f} |",
        f"| confusion [[TP FN][FP TN]] | {cm.tolist()} |",
        "",
        "These in-sample-ish numbers are optimistic vs. a real clinical deployment. "
        "The honest real-world PPV is ~17-33% — see `src/model/ppv.py`. "
        "That gap is the whole point: this is a reason to *look*, not a diagnosis.",
    ]
    (config.DATA_DIR / "classifier_report.md").write_text("\n".join(report) + "\n")
    print(f"Wrote report -> {config.DATA_DIR / 'classifier_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
