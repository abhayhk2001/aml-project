# Proposal

## Why

The plan's `train` command (§2, §6.2 steps 5–6) turns the public selections into a frozen artifact. The frozen bundle and `freeze.json` are the only model evidence the final scorer accepts. The freeze must be verifiable and must bind the final capture lock without reading the final data or any final metrics.

## What Changes

- Implement `train.run(args)`: verify the public provenance (audit, features and QC hashes, code hashes, package versions and the class floor), then refit the three logistic pipelines (`current`, `history`, `history_only`) on all five public people.
- Write `bundle.pkl` containing the three pipelines with their thresholds, smoothing setting, sampler, summary, exact feature list, seed, class convention and cohort counts.
- Write `freeze.json` with the SHA-256 map of every frozen input and output, the Python version, the sorted package list and the UTC freeze time.
- Write the three model artifacts and `cv.csv` into a temporary sibling directory, verify their hashes and shapes, and rename it to the absent `results/public/model/`. An existing freeze is preserved and never replaced.

## Capabilities

### New Capabilities
- `model-freeze`: the public provenance checks, the final public refit, the bundle and `freeze.json` contents, and the atomic publication that the scorer depends on.

### Modified Capabilities
None. The `train` subcommand is already declared by `cli-entrypoint`; this change supplies its behavior.

## Impact

- New code: `src/train.py` (`run`, `freeze`), tests in `tests/test_train.py`.
- Reads only the public artifacts and the final `capture_lock.json`. It does not read final `features.csv`, `qc.json`, observed labels or metrics.
- Writes `results/public/model/{cv.csv,freeze.json,bundle.pkl}`.
- Depends on `04-train-lopo-selection` and on `02-capture-and-label-final-recordings` (the lock file).
