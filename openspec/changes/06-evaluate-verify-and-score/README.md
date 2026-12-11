# 06-evaluate-verify-and-score

Phase 4 part 1 (plan §7.1): provenance verification before the bundle is loaded, score and comparison set rules, the fallback rule, and `predictions.csv` and `coverage.csv`, built and tested on synthetic final data.

- **Depends on:** `03-train-cohort-and-models` (code); `05-train-freeze-model` spec (format only, not the real freeze).
- **Blocks:** `07-evaluate-metrics-and-publish`, `08-run-frozen-evaluation`.
- **Owner:** pipeline lead.
- **Status:** implemented in `src/evaluate.py` and `tests/test_evaluate.py`; awaiting review.
