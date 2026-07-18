# Classifier report (leave-one-subject-out)

- Subjects: **88** (59 elevated AD/FTD, 29 healthy control) — the full ds004504 cohort.
- Model: StandardScaler + LogisticRegression (class_weight=balanced) over `['rel_delta', 'rel_theta', 'rel_alpha', 'rel_beta', 'theta_alpha_ratio', 'slowing_ratio']`.
- Task: distinguish **already-diagnosed** AD/FTD from controls — NOT presymptomatic prediction.

| metric | LOSO value |
|--------|-----------|
| accuracy | 0.716 |
| AUC | 0.793 |
| sensitivity | 0.695 |
| specificity | 0.759 |
| confusion [[TP FN][FP TN]] | [[41, 18], [7, 22]] |

These in-sample-ish numbers are optimistic vs. a real clinical deployment. The honest real-world PPV is ~17-33% — see `src/model/ppv.py`. That gap is the whole point: this is a reason to *look*, not a diagnosis.
