# ds004504 — download manifest

Raw/preprocessed EEG `.set` files are git-ignored (see `.gitignore`). This manifest records exactly which subjects were pulled and their labels.

Source: OpenNeuro ds004504 — *A dataset of EEG recordings from Alzheimer's disease, Frontotemporal dementia and Healthy subjects* (preprocessed `derivatives/`).

**Downloaded 30 of 88 subjects** (targeted subset — see `src/config.py:DOWNLOAD_SUBJECTS`).

| subject | group | label | age | MMSE |
|---------|-------|-------|-----|------|
| sub-001 | A | Alzheimer's disease | 57 | 16 |
| sub-002 | A | Alzheimer's disease | 78 | 22 |
| sub-003 | A | Alzheimer's disease | 70 | 14 |
| sub-005 | A | Alzheimer's disease | 70 | 22 |
| sub-006 | A | Alzheimer's disease | 61 | 14 |
| sub-009 | A | Alzheimer's disease | 77 | 23 |
| sub-012 | A | Alzheimer's disease | 63 | 18 |
| sub-016 | A | Alzheimer's disease | 68 | 14 |
| sub-017 | A | Alzheimer's disease | 61 | 6 |
| sub-025 | A | Alzheimer's disease | 79 | 20 |
| sub-066 | F | Frontotemporal dementia | 73 | 20 |
| sub-067 | F | Frontotemporal dementia | 66 | 24 |
| sub-070 | F | Frontotemporal dementia | 67 | 22 |
| sub-072 | F | Frontotemporal dementia | 65 | 18 |
| sub-079 | F | Frontotemporal dementia | 60 | 18 |
| sub-081 | F | Frontotemporal dementia | 61 | 18 |
| sub-037 | C | Healthy control | 57 | 30 |
| sub-038 | C | Healthy control | 62 | 30 |
| sub-039 | C | Healthy control | 70 | 30 |
| sub-040 | C | Healthy control | 61 | 30 |
| sub-042 | C | Healthy control | 74 | 30 |
| sub-044 | C | Healthy control | 64 | 30 |
| sub-046 | C | Healthy control | 63 | 30 |
| sub-048 | C | Healthy control | 65 | 30 |
| sub-050 | C | Healthy control | 68 | 30 |
| sub-052 | C | Healthy control | 73 | 30 |
| sub-055 | C | Healthy control | 67 | 30 |
| sub-058 | C | Healthy control | 62 | 30 |
| sub-061 | C | Healthy control | 63 | 30 |
| sub-063 | C | Healthy control | 66 | 30 |

Breakdown: **10 AD + 6 FTD + 14 HC** = 16 elevated / 14 control.

Full cohort is 36 AD + 23 FTD + 29 HC = 88. We train on the subset above; the honest small-n framing still applies.
