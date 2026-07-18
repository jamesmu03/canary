# False-positive recovery (Task 2.4)

The shipped classifier flags **7** healthy control(s) as `elevated` on their real EEG — actual false positives. For each, we attach a plausible confound note and (separately) a clean note, then run the real note-reading step and the deterministic branch policy.

> **The note-reading step recovered 7 of the classifier's 7 false positives on our data** — each confounded case was downgraded to *hold / address the confound* rather than escalated. The clean-note variants were left **surfaced for clinician review** (7/7 → unexplained), never silently cleared.

| control | P(elev) | + confound note → branch | + clean note → branch |
|---------|---------|--------------------------|-----------------------|
| sub-043 | 0.649 | nb-10 → **confound** (low) | nb-06 → **unexplained** (medium) |
| sub-045 | 0.627 | nb-11 → **confound** (low) | nb-07 → **unexplained** (medium) |
| sub-056 | 0.578 | nb-12 → **confound** (low) | nb-08 → **unexplained** (medium) |
| sub-059 | 0.671 | nb-13 → **confound** (low) | nb-09 → **unexplained** (medium) |
| sub-060 | 0.766 | nb-14 → **confound** (low) | nb-06 → **unexplained** (medium) |
| sub-063 | 0.594 | nb-10 → **confound** (low) | nb-07 → **unexplained** (medium) |
| sub-065 | 0.552 | nb-11 → **confound** (low) | nb-08 → **unexplained** (medium) |

Small n (7) — the classifier trains on the 88-subject cohort; the point is the *filter behavior*, not a population estimate. This is a claim about the note-reading filter reducing escalated false positives, not about diagnosing Alzheimer's. The clean-note cases are deliberately NOT downgraded: an elevated EEG with a clean note is an *unexplained disagreement* the agent refuses to silently resolve.

