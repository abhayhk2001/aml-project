# 03-train-cohort-and-models

Phase 3 part 1 (plan §6.1): public cohort, chronological and order-blind history, the four model input vectors and the fixed logistic pipeline in `src/train.py`.

- **Depends on:** `build-data-pose-features` tasks 1.x–4.x (public features and QC); archived 2026-12-10 as `archive/2026-12-10-build-data-pose-features`, public route rebuilt at the locked 35° view.
- **Blocks:** `04-train-lopo-selection`, `06-evaluate-verify-and-score` (vector builders).
- **Owner:** pipeline lead.
- **Status:** implemented 2026-12-10 (`src/train.py`, `tests/test_train.py`); real public cohort checked: 194 targets (100 correct, 94 incorrect), floor passed for all five people.
