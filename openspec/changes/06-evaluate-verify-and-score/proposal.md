# Proposal

## Why

Before the single final evaluation, the scorer must prove that the model, the code, the final data and the capture lock are the ones frozen, and it must define exactly which reps are scored and how each receives its scores. Plan §7.1 sets these rules. Getting them wrong would let a stale or tampered input produce a result that looks valid.

## What Changes

- Implement provenance verification in `src/evaluate.py` that runs before the local bundle is deserialized: freeze hash map, recorded environment, capture-lock rehash, final QC match (view, source hashes, package versions, feature and coordinate conventions) and participant disjointness from the pilot manifest.
- Implement the score set (reps 4–19 with accepted current pose and three accepted predecessors, chosen without observed labels), the comparison set (known observed current label), and the fallback rule (accepted current vector outside the score set receives `current` only, with `fallback=1`).
- Score all four models for the score set, including unlabeled reps.
- Write `predictions.csv` and `coverage.csv` with the specified columns and the attrition order.

Metrics, the decision rule and publication of `results/final/` are in `07-evaluate-metrics-and-publish`.

## Capabilities

### New Capabilities
- `final-scoring`: input provenance checks, score and comparison set rules, the fallback rule, and the per-rep prediction and coverage outputs.

### Modified Capabilities
None.

## Impact

- New code: `src/evaluate.py` (verification, scoring, prediction and coverage writers), tests in `tests/test_evaluate.py`.
- Imports `build_inputs`, `history_vector`, `predict_incorrect` and `history_window` from the existing modules.
- Reads the frozen bundle only after its hash has been verified.
- Writes to a local staging directory only (no `results/final/` yet).
