# capture-lock Specification

## Purpose
Bind the final recordings and labels with a create-once hash manifest, so the frozen model and the final scorer can prove the test data did not change after capture.

## Requirements

### Requirement: Lock creation
`features --split final --lock-capture` SHALL first verify the existing final `qc.json` and `features.csv` against the current manifests and videos. It SHALL then write `data/local/final/capture_lock.json`: a SHA-256 map, keyed by project-relative path, of `sessions.csv`, `reps.csv` and every referenced final video. It SHALL stage the lock in a temporary sibling file and publish it only if the lock path is absent.

#### Scenario: Stale QC
- **WHEN** a manifest or video changed after the last `features --split final`
- **THEN** the command exits nonzero naming the changed path and writes no lock

### Requirement: Lock immutability
If a lock already exists, the command SHALL succeed without writing when the recomputed hash map is identical. Otherwise it SHALL exit nonzero without replacing the lock.

#### Scenario: Identical rerun
- **WHEN** the lock exists and nothing changed
- **THEN** the command exits 0 and the lock file is byte-identical

#### Scenario: Changed after lock
- **WHEN** `reps.csv` was edited after the lock was written
- **THEN** the command exits nonzero naming `data/local/final/reps.csv` and leaves the lock unchanged
