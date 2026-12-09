# Proposal

## Why

The plan's public model selection (§6.2 steps 1–4) decides the common feature configuration, the final proposed model, the history-only comparator and the smoothing weight. These choices must come from leave-one-person-out cross-validation on the five public people with fixed tie rules, and must be recorded in `cv.csv` before anything is frozen. Without the written tie rules, the selection could be tuned after the fact.

## What Changes

- Implement leave-one-person-out (LOPO) over the five public people with the same predeclared eligible targets in each fold.
- Select the current feature configuration (with and without phase features, C grid, threshold grid) by maximal person-mean balanced accuracy.
- Evaluate the eight history combinations (sampler, summary, phase) and select the proposed model, with the specified tie rules.
- Select the history-only comparator on the common features.
- Tune `smoothed` over `w` in `{0, 0.25, 0.5, 0.75, 1}`.
- Write `results/public/model/cv.csv` with one row per candidate and held-out person, and publish the phase ablation and transition hit counts as public diagnostics.

No refit on all five people and no freeze happens in this change.

## Capabilities

### New Capabilities
- `public-model-selection`: LOPO design, grids, the selection and tie rules, the `cv.csv` schema and the public diagnostic definitions.

### Modified Capabilities
None.

## Impact

- New code: `src/train.py` (selection functions), extending the module from `03-train-cohort-and-models`; tests in `tests/test_train.py`.
- Writes: `results/public/model/cv.csv` (staged, published with the freeze in `05-train-freeze-model`).
- Depends on the input builders and pipeline from `03-train-cohort-and-models`.
