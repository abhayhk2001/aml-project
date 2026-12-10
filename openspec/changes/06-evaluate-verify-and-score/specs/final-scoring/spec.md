# Spec Delta

## Purpose

Define the provenance checks and the per-rep scoring rules that the single final evaluation depends on, so that every scored row is traceable to the frozen model and the locked data.

## ADDED Requirements

### Requirement: Provenance before loading the bundle
`evaluate` SHALL verify, before deserializing `bundle.pkl`, that every path in the freeze hash map exists and matches its recorded SHA-256, that the recorded environment matches the current environment, and that the final capture lock hash map matches the current manifests and videos. It SHALL recompute final QC inputs and match the selected view, source hashes, package versions and conventions to the freeze. Regenerated QC SHALL NOT replace the frozen capture-lock evidence.

#### Scenario: Tampered bundle
- **WHEN** `bundle.pkl` no longer matches its freeze hash
- **THEN** the command exits nonzero before the file is opened for loading

#### Scenario: Changed final video after lock
- **WHEN** a video in the capture lock has a different SHA-256
- **THEN** the command exits nonzero naming the video path

### Requirement: Source-specific validation
Released public poses and video-extracted final poses SHALL each be validated against their own source rules. Extractor settings SHALL be required to match only where both sides use shared video extraction.

#### Scenario: Released public poses
- **WHEN** the public side uses released poses and the final side uses video extraction
- **THEN** no extractor-setting equality is required across the two sides

### Requirement: Pilot overlap disclosure
The pilot volunteer MAY appear in the final set (project-lead decision, 2026-12-10). No pilot manifest is read. The overlap SHALL be disclosed in the report from `docs/capture_protocol.md`.

#### Scenario: Pilot volunteer scored
- **WHEN** the pilot volunteer's final session is in the score set
- **THEN** it is scored like any other session, and the report names the overlap as a limitation

### Requirement: Score set
The score set SHALL be reps 4–19 that have accepted current pose and all three immediate preceding accepted vectors. The score set SHALL be determined without observed labels. All four models SHALL be scored on every score-set rep, including unlabeled reps.

#### Scenario: Unlabeled rep in score set
- **WHEN** a rep in the score set has no observed label
- **THEN** it receives all four scores and is excluded from the comparison set

### Requirement: Comparison set and fallback
The comparison set SHALL be the subset of the score set with a known observed current label. An accepted current vector outside the score set SHALL receive only the `current` score with `fallback=1`, regardless of its label. An unavailable current vector SHALL receive blank scores and `unscorable`. Fallback reps SHALL be excluded from every comparison metric.

#### Scenario: Labeled rep outside score set
- **WHEN** rep 2 has an accepted vector and an observed label
- **THEN** it gets only the `current` score with `fallback=1`, and it is not in the comparison set

### Requirement: Prediction output
`predictions.csv` SHALL have one row per scheduled rep with the person, recording and rep keys, score-set and comparison-set flags (0 or 1), observed label and fault, observed prior label when present, ordered history IDs when available, fallback flag, exclusion reason, and `<model>_p_incorrect` and `<model>_pred` columns. Unavailable scores SHALL be blank.

#### Scenario: Unavailable score
- **WHEN** a model cannot score a rep
- **THEN** its `_p_incorrect` and `_pred` cells are blank

### Requirement: Coverage and attrition
`coverage.csv` SHALL count scheduled and labeled targets, current pose failures, history failures, unlabeled scores, comparison rows and fallback, by person and overall. Warm-up reps 1–3 SHALL be counted separately. Attrition SHALL report overlapping failures and exclusive attrition in the order: missing target bounds, target pose unavailable, history unavailable, target label unavailable. People with zero comparison rows and people with one class only SHALL be listed.

#### Scenario: Person with zero comparison rows
- **WHEN** a participant has no labeled score-set reps
- **THEN** the person appears in the coverage listing with zero comparison rows
