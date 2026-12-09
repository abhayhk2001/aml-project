# Spec Delta

## Purpose

Define the training cohort, the history construction and the model input vectors once, so every later model comparison and the frozen scorer use the same definitions.

## ADDED Requirements

### Requirement: Chronological history
For each candidate target `i`, the system SHALL build ordered history from physical rep indices `i-3`, `i-2` and `i-1` within the same source, person, recording, orientation and camera group. Each target and predecessor SHALL have accepted pose. History SHALL be formed before target-label filtering, and historical labels and eligibility SHALL NOT enter any predictor input. A missing rep SHALL break the window and SHALL NOT be bridged.

#### Scenario: Gap in rep indices
- **WHEN** rep `i-2` is absent from the group
- **THEN** target `i` has no history window and is excluded from history-dependent models

#### Scenario: Ineligible predecessor
- **WHEN** a predecessor is pose-valid but is not a supervised target
- **THEN** it still serves as history

### Requirement: Common training cohort
The public training and validation cohort SHALL be the set of eligible labeled targets with four accepted vectors (the current rep and its three predecessors). Every candidate fit, preprocessing step and comparison SHALL use this same set of targets.

#### Scenario: Cohort with a class below the floor
- **WHEN** a public person has fewer than four eligible targets of either class after pose and history checks
- **THEN** the cohort builder reports that person and the class counts, and the public QC cohort floor fails

### Requirement: Order-blind training draw
For training fits only, the system SHALL draw three distinct pose-valid reps from the same raw recording-orientation-camera group, excluding the target and ignoring labels and chronology. The draw SHALL use NumPy `default_rng` seeded from the first eight bytes of SHA-256 of `441|source|person_id|recording_id|orientation_deg|camera_id|rep_index`, interpreted as an unsigned big-endian integer. The drawn indices SHALL be sorted for persistence.

#### Scenario: Reproducible draw
- **WHEN** the draw runs twice for the same target on the same data
- **THEN** the drawn indices are identical and the target index is never included

#### Scenario: Held-out inference
- **WHEN** a held-out or final vector is built
- **THEN** it uses chronological history only and never the order-blind draw

### Requirement: Model input vectors
With current vector `x` and history summary `h` (coordinate-wise median or mean of the three history vectors), the system SHALL build these inputs: `current` uses `x`; `history` uses `[x, h, x-h, abs(x-h)]`; `history_only` uses `h`; `smoothed` reuses the `current` model. The `smoothed` score SHALL be `w*p_current(x) + (1-w)*mean(p_current(x[i-3:i]))`, where prior scores use the same fitted current model.

#### Scenario: Smoothing endpoints
- **WHEN** `w` is 1
- **THEN** the smoothed score equals the current-only score

### Requirement: Logistic pipeline
Each logistic model SHALL use `SimpleImputer(strategy="median", keep_empty_features=True)`, `StandardScaler` and `LogisticRegression(penalty="l2", solver="lbfgs", max_iter=2000, random_state=441)`, in that order. Preprocessing SHALL be fitted only on the training fold. Whole missing reps SHALL be unavailable and SHALL NOT enter imputation. The predicted probability of incorrect SHALL be read from the class-0 column of `classes_`, and a prediction SHALL be incorrect when `p >= threshold`.

#### Scenario: Convergence warning
- **WHEN** a fit emits a convergence warning
- **THEN** the fit is reported as failed and is not used

#### Scenario: Class convention
- **WHEN** a fitted pipeline scores a vector
- **THEN** the returned value is the probability of the incorrect class, regardless of the order in `classes_`
