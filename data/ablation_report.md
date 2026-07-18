# Ablation report — single-call vs parallel specialists

Model `claude-sonnet-5`, bench `tests/note_bench.jsonl` (24 notes). Per-field accuracy of the note-reading step, both arms scored through the same extractor-agnostic scorer.

## Single-call (current default)

**single-call** — 1 LLM call(s)/note

| field | accuracy | detail |
|-------|----------|--------|
| cognitive_complaint | **95.8%** | acc **95.8%** · precision 90.9% · recall 100.0% · F1 95.2%  (TP 10 / FP 1 / FN 0 / TN 13) |
| confound | **100.0%** | acc **100.0%** · precision 100.0% · recall 100.0% · F1 100.0%  (TP 10 / FP 0 / FN 0 / TN 14) |

- Both fields correct: **23/24**  ·  errors 0
- Latency: 4.38s/note (105.2s total)  ·  ~24 calls total

## Parallel specialists

One focused call for the complaint + one per confounder (4 types), run concurrently, aggregated to the same contract.

**parallel** — 5 LLM call(s)/note

| field | accuracy | detail |
|-------|----------|--------|
| cognitive_complaint | **100.0%** | acc **100.0%** · precision 100.0% · recall 100.0% · F1 100.0%  (TP 10 / FP 0 / FN 0 / TN 14) |
| confound | **100.0%** | acc **100.0%** · precision 100.0% · recall 100.0% · F1 100.0%  (TP 10 / FP 0 / FN 0 / TN 14) |

- Both fields correct: **24/24**  ·  errors 0
- Latency: 2.9s/note (69.5s total)  ·  ~120 calls total

## Decision

**Chosen path: `single`.** Parallel differs by +1 notes (both-fields-correct), within the ±2-note noise band — keep single-call for simplicity and lower latency/cost.

Both numbers are reported regardless — the artifact is the comparison, not the winner. Config lives in `src.config.EXTRACTION_MODE` (env `CANARY_EXTRACTION_MODE`); the combination step stays deterministic (`config.resolve_branch`), untouched by this choice.
