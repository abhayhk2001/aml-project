# Spec Delta

## Purpose

Define how the public-data model choices are made by leave-one-person-out cross-validation, with written tie rules, so that the frozen configuration is determined before the final test set is touched.

## ADDED Requirements

### Requirement: Leave-one-person-out design
Cross-validation SHALL use all five held-out public people, with the same predeclared eligible chronological targets in each fold. Each fold's balanced accuracy SHALL be computed on that person's targets, and the score SHALL be the mean across the five people. Target and column order SHALL be deterministic.

#### Scenario: Person with one class in a fold
- **WHEN** a held-out person has targets of only one class
- **THEN** the cohort floor fails before selection, and selection does not run

### Requirement: Common feature configuration
The system SHALL search the current model over phase and no-phase feature sets, `C` in `{0.01, 0.1, 1, 10, 100}`, and thresholds in `{0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70}`. It SHALL select the maximal person-mean balanced accuracy. Ties within `1e-12` SHALL be resolved by the threshold closest to 0.50, then no phase, then smaller `C`, then lower threshold.

#### Scenario: Tied scores
- **WHEN** two configurations are within `1e-12` on person-mean balanced accuracy
- **THEN** the configuration with the threshold nearest 0.50 is chosen, then the no-phase configuration, then the smaller `C`, then the lower threshold

### Requirement: Proposed model selection
The system SHALL evaluate all eight combinations of training sampler (ordered or order-blind), summary (median or mean) and phase inclusion, using the common feature configuration and the same `C` and threshold grids. It SHALL select the combination with maximal person-mean balanced accuracy. Ties within `1e-12` SHALL be resolved by greater total transition hits on actual adjacent public labels, then the threshold closest to 0.50, then median over mean, then ordered over order-blind, then smaller `C`, then lower threshold.

#### Scenario: Transition tie-break
- **WHEN** two combinations tie on balanced accuracy and differ in transition hits
- **THEN** the combination with more transition hits is chosen

### Requirement: History-only comparator
The system SHALL select the `history_only` comparator using chronological histories, the common features and the summary chosen for the proposed model. It SHALL use the same `C` and threshold grids and maximize person-mean balanced accuracy. Ties SHALL be resolved by the threshold closest to 0.50, then smaller `C`, then lower threshold.

#### Scenario: Comparator summary
- **WHEN** the proposed model uses the median summary
- **THEN** the history-only comparator also uses the median summary

### Requirement: Smoothing tuning
The system SHALL keep the selected current fit for each public fold and tune `smoothed` over `w` in `{0, 0.25, 0.5, 0.75, 1}` and the threshold grid, maximizing person-mean balanced accuracy. Ties SHALL prefer larger `w`, then the threshold closest to 0.50, then lower threshold.

#### Scenario: Current-only endpoint
- **WHEN** `w = 1` ties with other settings
- **THEN** `w = 1` is chosen, since it is the current-only control

### Requirement: Diagnostic outputs
The phase ablation and the pooled observed-transition hit counts SHALL be reported as public diagnostics. They SHALL NOT change any selection. Public transitions SHALL use the raw previous label, even when that previous rep was ineligible as a supervised target.

#### Scenario: Ablation disagrees with selection
- **WHEN** the phase ablation shows a different winner from the selected configuration
- **THEN** the selection is unchanged and the disagreement is recorded as a diagnostic

### Requirement: CV output schema
The system SHALL write one `cv.csv` row per candidate and held-out person with the columns: model, sampler, summary, phase flag, C, threshold, current weight, held-out person, correct and incorrect totals and hits, and totals and hits for both transition directions. Inapplicable settings SHALL be blank. The file SHALL be written to a staging path and published only with the freeze.

#### Scenario: Inapplicable setting
- **WHEN** a row is for `current` and has no sampler
- **THEN** the sampler cell is blank
