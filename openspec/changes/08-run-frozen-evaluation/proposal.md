# Proposal

## Why

The final test set is scored exactly once, against exactly the frozen model and locked data (plan §7, Phase 4). This change makes the run itself a checked procedure so that the one result cannot be produced from an unverified state, rerun with different settings, or silently replaced.

## What Changes

- Define the pre-run gate: test suite green, freeze verified, capture lock matching, final QC consistent, and `results/final/` absent.
- Run `python -m src evaluate` once on the frozen inputs.
- Verify the published outputs against their recorded hashes and the input inventory.
- Hand the verified tables and plots to the report change, unchanged.
- Record any later corrected or additional analysis as a separately labeled exploratory result, never as a replacement.

No code changes. This change is a checklist with evidence.

## Capabilities

### New Capabilities
- `frozen-run-procedure`: the gate, the single run, post-run verification and the rule for exploratory follow-up.

### Modified Capabilities
None.

## Impact

- Writes `results/final/` once. Writes a run log under `results/final/` only if it is part of the six-file set; otherwise a note in the change.
- Consumes everything from `05-train-freeze-model`, `02-capture-and-label-final-recordings` and `07-evaluate-metrics-and-publish`.
