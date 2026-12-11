# Spec Delta

## Purpose

Define the public-only refit and the frozen model artifacts, so the final scorer can prove which code, data and configuration produced the model before it reads any final data.

## ADDED Requirements

### Requirement: Public provenance check
Before fitting, `train` SHALL recompute the SHA-256 of the public `features.csv`, `qc.json` and `file_audit.json` and verify them against the public QC. It SHALL verify that the route, angle, extraction and feature code hashes, and package versions, match the current code. It SHALL require a passing public class floor. Any mismatch SHALL exit nonzero, naming the path.

#### Scenario: Stale public features
- **WHEN** `features.csv` no longer matches the hash recorded in `qc.json`
- **THEN** the command exits nonzero naming the public features file and writes nothing

#### Scenario: Floor failure
- **WHEN** a public person has fewer than four eligible targets of either class
- **THEN** the command exits nonzero and writes nothing

### Requirement: Public-only refit
The command SHALL refit `current`, `history` and `history_only` on the matching rows from all five public people, using the selected feature set, sampler and summary. It SHALL use the thresholds and smoothing setting chosen by selection. It SHALL NOT read `data/derived/final/`, any file under `data/local/final/` (including `capture_lock.json`), or any file under `results/final/`. The freeze MAY run before final capture is closed.

#### Scenario: Final data present
- **WHEN** final derived files exist during the freeze
- **THEN** the command does not open them and the freeze record lists no final file

### Requirement: Bundle and freeze record
`bundle.pkl` SHALL contain the pipelines under `current`, `history` and `history_only`, with their thresholds, smoothing setting, sampler, summary, exact feature list, seed, class convention, trial and cohort counts, selected angle and pose route. `freeze.json` SHALL record those settings, the Python version, the sorted installed package versions, the UTC freeze time, and a SHA-256 map keyed by project-relative path for `requirements.txt`, the six training-side `src/*.py` files (`__init__`, `__main__`, `data`, `pose`, `features`, `train`), `results/public/file_audit.json`, the public `features.csv` and `qc.json`, and `cv.csv` and `bundle.pkl`.

#### Scenario: Hash map completeness
- **WHEN** `freeze.json` is written
- **THEN** every listed path exists and its SHA-256 matches the file on disk

### Requirement: Atomic publication
The three model artifacts and `cv.csv` SHALL be written to a temporary sibling directory, verified for hashes and shapes, and then renamed to `results/public/model/`. The rename SHALL only occur if that directory does not exist.

#### Scenario: Interrupted freeze
- **WHEN** the process stops before the rename
- **THEN** `results/public/model/` does not exist

### Requirement: Existing freeze preserved
If `results/public/model/` already exists, the command SHALL exit nonzero without modifying it.

#### Scenario: Rerun after freeze
- **WHEN** `train` runs and the freeze directory exists
- **THEN** the command exits nonzero and every file in the directory is unchanged
