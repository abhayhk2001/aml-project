# Tasks

## 0. Preflight (stop if any check fails)

- [x] 0.1 Phase 1 feature code present. Verify: `python -c "from src.features import history_window, attach_history, read_verified_features, FEATURE_COLUMNS"` exits 0.
- [x] 0.2 Public Phase 1 tasks closed. Verify: `! grep -qE '^- \[ \] [1-4]\.' openspec/changes/archive/2026-12-10-build-data-pose-features/tasks.md` (the change is archived).
- [x] 0.3 Public artifacts exist and the floor passed. Verify: `test -f results/public/file_audit.json && test -f data/derived/public/qc.json && python -m src features --split public` exits 0.
- [x] 0.4 Test suite green before starting. Verify: `python -m unittest discover -s tests` exits 0.
- [x] 0.5 `src/train.py` not yet present, or present and matching this change. Verify: `test ! -f src/train.py || python -c "import src.train"`.

## 1. Cohort and history

- [x] 1.1 Implement `build_cohort(rows)` returning eligible labeled targets with four accepted vectors, and per-person class counts. Verify: `tests/test_train.py` checks that a gap breaks the window, an ineligible pose-valid predecessor is used as history, and a class below the floor is reported by name.
- [x] 1.2 Implement `history_vector(window, summary)` for median and mean. Verify: a hand-computed three-vector example matches within 1e-9.

## 2. Order-blind draw

- [x] 2.1 Implement `order_blind_draw(target, group)` with the SHA-256 seed rule and `default_rng`. Verify: a fixed fixture gives the same sorted indices across runs, and the target is never drawn.
- [x] 2.2 Assert that the draw is used only in training. Verify: `build_inputs` with `purpose="inference"` never calls the draw (checked with a mock).

## 3. Input vectors and pipeline

- [x] 3.1 Implement `build_inputs(model_id, rows, ...)` for `current`, `history`, `history_only` and `smoothed`. Verify: column order matches `[x, h, x-h, abs(x-h)]`, and `smoothed` with `w=1` equals the current score on a synthetic fit.
- [x] 3.2 Implement `fit_pipeline(X, y)` with the fixed pipeline and a convergence-warning check. Verify: training-fold-only preprocessing is asserted with a leakage test (a test-fold outlier does not move the scaler mean), and a forced convergence warning raises a failed-fit error.
- [x] 3.3 Implement `predict_incorrect(pipeline, X, threshold)` using `classes_`. Verify: flipping the class order in a fixture does not change the output.
