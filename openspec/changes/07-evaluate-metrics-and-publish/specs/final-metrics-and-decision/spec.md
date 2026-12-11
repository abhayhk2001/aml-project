# Spec Delta

## Purpose

Define the statistics, the paired test, the decision rule and the all-or-nothing publication of the final results, so that the single reported outcome is computed and verified the same way every time.

## ADDED Requirements

### Requirement: Per-person balanced accuracy
Balanced accuracy SHALL be `(recall_correct + recall_incorrect) / 2` computed per person over the comparison set, for people with both observed classes. The same participant set SHALL be used for every model, for the model means and for the paired test. Each person's class counts, balanced accuracies and paired difference in percentage points SHALL be reported. People with one or zero classes SHALL be listed with NA for balanced accuracy and kept in pooled counts.

#### Scenario: No qualifying participants
- **WHEN** no participant has both observed classes
- **THEN** the means and the paired test report NA and the paired plot shows a no-comparable-participants label

### Requirement: Primary paired test
The primary statistic SHALL be the signed mean of per-person `history minus current` differences. The two-sided exact sign-flip p-value SHALL be the proportion of all `2^n` sign assignments whose absolute permuted mean is at least the absolute observed mean, counting ties, computed with exact fractions. Zero differences SHALL be omitted from enumeration. Total n and nonzero n SHALL be reported. An empty paired set SHALL yield NA.

#### Scenario: Six same-direction differences
- **WHEN** six nonzero paired differences all have the same sign
- **THEN** the reported two-sided p-value is 0.03125

#### Scenario: Mixed signs with ties
- **WHEN** the permutation distribution contains ties with the observed mean
- **THEN** the ties are counted in the numerator

### Requirement: Transition reporting
For each direction and reps 4–19, the system SHALL report three counts: scheduled-instruction transitions; observed transitions at exact adjacent indices in the same recording with different known observed labels, before pose filtering; and the comparison-set subset of those, which is the denominator for every model. A hit SHALL be a correct prediction on that current rep. Observed transitions that received fallback or no score SHALL be counted separately. History composition SHALL use actual observed labels, with an unknown-composition bucket when any predecessor is unavailable.

#### Scenario: Empty transition stratum
- **WHEN** a transition direction has no comparison-set rows
- **THEN** its hit rate is NA and its denominator is reported as zero

### Requirement: Strata and fault table
The system SHALL report pooled incorrect recall, actual class counts and correct predictions over eligible reps, stratified by fault type and by the number of observed incorrect reps among the preceding three. The fault table SHALL report incorrect-rep recall separately for shallow, inward, both and undetermined. A zero denominator SHALL be NA.

#### Scenario: Zero denominator stratum
- **WHEN** a stratum has no incorrect reps
- **THEN** its recall is NA

### Requirement: Decision rule
The outcome SHALL be **supported in this protocol** only when all hold: at least six nonzero paired differences; a positive mean gain with p < .05; history beats both controls on common person-mean balanced accuracy; both observed transition directions have nonzero denominators on the common metric set; and history has at least as many hits as current in each direction. The outcome SHALL be **no observed gain** when at least six people are paired and the mean gain is zero or negative. Otherwise it SHALL be **inconclusive**, with the unmet criteria listed. Every outcome SHALL carry the interpretation that the experiment cannot isolate personalization from other information in history.

#### Scenario: Pooled gain hides a directional loss
- **WHEN** pooled transition hits favour history but history has fewer hits in one direction
- **THEN** the outcome is not **supported**, and the directional loss is listed among the unmet criteria

### Requirement: Metrics file
`metrics.csv` SHALL have the columns `metric,model,group,person_id,numerator,denominator,value` and SHALL leave cells blank where a count does not apply.

#### Scenario: Person-level row
- **WHEN** a balanced accuracy is reported per person
- **THEN** the `person_id` column is filled and `group` is blank

### Requirement: All-or-nothing publication
`results/final/` SHALL contain `predictions.csv` (kept local), `metrics.csv`, `coverage.csv`, `summary.json`, `person_deltas.png` and `transitions.png`. The files SHALL be written to a temporary sibling directory, validated, and renamed into place only when `results/final/` does not exist. `summary.json` SHALL record the recomputed input SHA-256 inventory and the output SHA-256 of the other five files.

#### Scenario: Interrupted publication
- **WHEN** the process stops before the rename
- **THEN** `results/final/` does not exist

### Requirement: Input inventory
`summary.json` SHALL record an input inventory: the SHA-256 of `freeze.json`, `data/local/final/capture_lock.json`, final `qc.json` and `features.csv`, and every `src/*.py` file including `src/evaluate.py`. The freeze does not hash `src/evaluate.py` or the capture lock, so this inventory is what pins them.

#### Scenario: Scorer edited after the run
- **WHEN** `src/evaluate.py` changes after publication
- **THEN** post-run verification reports an inventory mismatch

### Requirement: Rerun rule
If `results/final/` exists, `evaluate` SHALL reuse it only when all six files exist, their recorded output hashes verify and the input inventory matches exactly. Otherwise it SHALL exit nonzero without modifying the directory.

#### Scenario: Changed input on rerun
- **WHEN** an input file's hash differs from the recorded inventory
- **THEN** the command exits nonzero and `results/final/` is unchanged
