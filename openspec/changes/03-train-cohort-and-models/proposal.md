# Proposal

## Why

Phase 3 (plan §6.1) needs one definition of the training cohort and one definition of each model input before any model is compared. If the history vector, the order-blind draw or the logistic pipeline is defined in two places, the public selection and the frozen model can silently disagree. This change defines those pieces once.

## What Changes

- Add `src/train.py` with the public cohort builder: eligible labeled targets with four accepted vectors, using the shared `history_window` lookup from `src/features.py`.
- Add the order-blind training draw: three pose-valid reps from the same raw recording-orientation-camera group, excluding the target, seeded from SHA-256 as specified. It is used for training fits only.
- Define the four model input builders: `current`, `history`, `history_only` and `smoothed` (which reuses `current`).
- Define the logistic pipeline: median imputer, standard scaler, L2 logistic regression with `lbfgs`, `max_iter=2000`, `random_state=441`. It is fitted on the training fold only, reads the class-0 probability as p(incorrect), and treats a convergence warning as a failed fit.

No model selection or freezing happens in this change.

## Capabilities

### New Capabilities
- `model-inputs`: the public training cohort, chronological and order-blind history construction, the four input vectors and the logistic pipeline definition used by every later model stage.

### Modified Capabilities
None.

## Impact

- New code: `src/train.py`, `tests/test_train.py`.
- Reads: `data/derived/public/features.csv` and `qc.json` through `read_verified_features`.
- Downstream: `04-train-lopo-selection`, `06-evaluate-verify-and-score` (imports the vector builders for scoring).
