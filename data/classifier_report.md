# Classifier report (leave-one-subject-out)

- Subjects: **30** (16 elevated AD/FTD, 14 healthy control) — a small subset of ds004504's 88.
- Model: StandardScaler + LogisticRegression (class_weight=balanced) over `['rel_delta', 'rel_theta', 'rel_alpha', 'rel_beta', 'theta_alpha_ratio', 'slowing_ratio']`.
- Task: distinguish **already-diagnosed** AD/FTD from controls — NOT presymptomatic prediction.

| metric | LOSO value |
|--------|-----------|
| accuracy | 0.700 |
| AUC | 0.741 |
| sensitivity | 0.625 |
| specificity | 0.786 |
| confusion [[TP FN][FP TN]] | [[10, 6], [3, 11]] |

These in-sample-ish numbers are optimistic vs. a real clinical deployment. The honest real-world PPV is ~17-33% — see `src/model/ppv.py`. That gap is the whole point: this is a reason to *look*, not a diagnosis.
