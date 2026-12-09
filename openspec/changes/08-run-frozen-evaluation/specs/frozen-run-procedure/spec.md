# Spec Delta

## Purpose

Define the conditions under which the single final evaluation is run, and how its outcome is verified and reported, so that the primary result is produced once from verified inputs.

## ADDED Requirements

### Requirement: Pre-run gate
The final evaluation SHALL NOT run unless all hold: the full unit test suite passes; `results/public/model/` exists and its freeze verifies; `data/local/final/capture_lock.json` exists and matches the current manifests and videos; final `qc.json` matches the freeze; and `results/final/` does not exist.

#### Scenario: Tests failing
- **WHEN** the unit test suite does not pass
- **THEN** the evaluation does not start

#### Scenario: Results already present
- **WHEN** `results/final/` exists before the run
- **THEN** the run is not started and the existing results are verified under the rerun rule instead

### Requirement: Single run
The primary evaluation SHALL be run once per frozen analysis. If it fails before publication, it MAY be re-run against the same frozen inputs after the cause is fixed. The run SHALL NOT be repeated with changed analysis settings to change the outcome.

#### Scenario: Failure before publication
- **WHEN** the run fails before the results rename
- **THEN** the cause is fixed and the run repeats only with identical frozen inputs

### Requirement: Post-run verification
After publication, the six files in `results/final/` SHALL be verified against the hashes recorded in `summary.json`, and the input inventory SHALL be recomputed from disk. Any mismatch SHALL be reported as a failed verification.

#### Scenario: Output edited after publication
- **WHEN** a result file's hash differs from `summary.json`
- **THEN** the verification fails and the report SHALL NOT cite the results

### Requirement: Reporting the outcome
The report SHALL state the decision from `summary.json` exactly as produced, including the unmet criteria for an inconclusive or no-gain outcome, and SHALL include the interpretation limit.

#### Scenario: Negative result
- **WHEN** the outcome is no observed gain
- **THEN** the report states that outcome and does not describe the experiment as failed

### Requirement: Exploratory analysis
Any analysis after the primary result SHALL be written under a separately labeled exploratory location and SHALL NOT alter `results/final/`. It SHALL be labeled exploratory wherever it is cited.

#### Scenario: Post-hoc subgroup analysis
- **WHEN** a team member wants a subgroup view after the primary result
- **THEN** it is produced as an exploratory result with its own label
