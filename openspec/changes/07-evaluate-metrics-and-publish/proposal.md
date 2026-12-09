# Proposal

## Why

Plan §7.2 defines the only result the report may claim: balanced accuracy per person, one paired exact sign-flip test, transition and fault strata, and a fixed three-way decision rule. These must be computed by code that is tested in advance on synthetic cases, and published all-or-nothing, so that no partial or rerun-changed result can be presented as final.

## What Changes

- Compute per-person balanced accuracy for people with both observed classes in the comparison set, the four model means, and the paired `history minus current` differences.
- Implement the two-sided exact sign-flip p-value over all `2^n` sign assignments, using exact fractions from confusion counts, with zero differences omitted and total and nonzero n reported.
- Compute transition counts and hits in both directions (instruction sequence, observed transitions, comparison-set observed transitions), with fallback and unscored counts reported separately.
- Compute pooled incorrect recall and correct predictions stratified by fault type and by the number of observed incorrect reps in the preceding three, and the fault table with `both` and `undetermined` separate.
- Apply the decision rule: **supported in this protocol**, **no observed gain**, or **inconclusive**, with the unmet criteria listed.
- Write `metrics.csv`, `summary.json`, `person_deltas.png`, `transitions.png` and `coverage.csv` (already produced) into `results/final/` through one validated staging directory.
- Implement `evaluate.run` with the rerun rule: reuse results only if all six files exist, their output hashes verify and the input inventory matches exactly.

## Capabilities

### New Capabilities
- `final-metrics-and-decision`: metric definitions, the exact sign-flip test, transition and strata tables, the three-way decision rule and the all-or-nothing results publication.

### Modified Capabilities
None.

## Impact

- New code: metric functions and publication in `src/evaluate.py`, tests in `tests/test_evaluate.py`.
- Writes `results/final/` (once). Reuses predictions and coverage from `06-evaluate-verify-and-score`.
- Produces the only numbers the report may present as final.
