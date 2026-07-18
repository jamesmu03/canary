# Detector report — note-reading accuracy (single-call arm)

Extractor: **single forced-`tool_choice` call** (`llm.extract_note_evidence`, model `claude-sonnet-5`).
Bench: **24/24** labeled notes scored (`tests/note_bench.jsonl`), 0 error(s).

| field | accuracy | detail |
|-------|----------|--------|
| cognitive_complaint | **100.0%** | acc **100.0%** · precision 100.0% · recall 100.0% · F1 100.0%  (TP 10 / FP 0 / FN 0 / TN 14) |
| confound | **100.0%** | acc **100.0%** · precision 100.0% · recall 100.0% · F1 100.0%  (TP 10 / FP 0 / FN 0 / TN 14) |

- Both boolean fields correct on **24/24** notes.
- Confound-type soft match (keyword-mapped, informational): **9/10** (90%).
- Throughput: 4.08s per note (98.0s total).

### Per-note

| id | complaint (truth/pred) | confound (truth/pred) | ok | excerpt |
|----|------------------------|-----------------------|----|---------|
| nb-01 | True/True | False/False | ✅ | On one occasion he could not find his way home from the grocery store he has used for years. |
| nb-02 | True/True | False/False | ✅ | Daughter reports the patient has missed several medication doses and two utility payments over the past two months, whic |
| nb-03 | True/True | False/False | ✅ | can no longer follow recipes she has cooked for decades and got lost walking in her own neighborhood last month |
| nb-04 | True/True | False/False | ✅ | Over the past year the patient has had progressive trouble finding words and, per his son, repeats the same story severa |
| nb-05 | True/True | False/False | ✅ | he forgot to collect a grandchild from school last week, and his wife has taken over paying the household bills because  |
| nb-06 | False/False | False/False | ✅ | Feels well, no cognitive concerns from patient or family. Sleeping well, no new medications. |
| nb-07 | False/False | False/False | ✅ | No memory or cognitive concerns from patient; family in agreement. Sleeping well, no new medications. |
| nb-08 | False/False | False/False | ✅ | No memory issues raised; manages own medications and finances independently. Sleep adequate, no sedating medications. |
| nb-09 | False/False | False/False | ✅ | Feels well overall, no new symptoms, no memory concerns from patient or family. Sleeping well; no new medications since  |
| nb-10 | False/False | True/True | ✅ | six weeks of poor sleep, waking repeatedly and averaging about four hours a night, with grogginess and difficulty concen |
| nb-11 | False/False | True/True | ✅ | Recently treated for a urinary tract infection complicated by acute confusion (delirium) during admission, now resolving |
| nb-12 | False/False | True/True | ✅ | Recent labs show a markedly elevated TSH consistent with new hypothyroidism. |
| nb-13 | False/False | True/True | ✅ | Recently started on gabapentin and nightly diphenhydramine for sleep; since then reports feeling groggy and slowed durin |
| nb-14 | False/False | True/True | ✅ | Recurrent hypoglycemic episodes on the current insulin regimen, with transient confusion during lows that clears fully o |
| nb-15 | True/True | True/True | ✅ | Daughter reports six months of the patient getting lost driving to familiar places and repeating questions. |
| nb-16 | True/True | True/True | ✅ | Recent labs also reveal newly elevated TSH (hypothyroidism), which may be contributing to fatigue and slowed thinking. |
| nb-17 | True/True | True/True | ✅ | A delirium during the hospital stay has only partly cleared. |
| nb-18 | True/True | True/True | ✅ | He also sleeps poorly due to chronic back pain and appears fatigued during the day. |
| nb-19 | True/True | True/True | ✅ | He is also on several sedating medications contributing to daytime drowsiness. |
| nb-20 | False/False | False/False | ✅ | No functional impact; family reports no concern. |
| nb-21 | False/False | False/False | ✅ | Independent in all activities, sharp on conversational exam, no missed obligations. No family-reported decline. No sleep |
| nb-22 | False/False | False/False | ✅ | The patient denies any actual memory or functional problems, continues to work and manage the household, and family has  |
| nb-23 | False/False | False/False | ✅ | sleeps a normal seven to eight hours, has no daytime drowsiness, and takes no sedating medications |
| nb-24 | False/False | False/False | ✅ | No cognitive concerns from patient or family; fully independent. |

Notes are synthetic and disclosed; labels are the intended clinician judgments (`src/notes/bench.py`). This measures the interpretive note step in isolation — the one place the system uses an LLM on free text.
