# capture-manifests Specification

## Purpose
Define and validate the local pilot and final manifests (`sessions.csv`, `reps.csv`) so every scheduled rep has a checked key, bounds, instruction and observed label before features are built.

## Requirements

### Requirement: Sessions manifest
`data/local/<split>/sessions.csv` SHALL be UTF-8 CSV with header `person_id,recording_id,video_file,fps,view_deg,sequence_arm,first_fault`. Keys `(person_id, recording_id)` SHALL be unique. `video_file` SHALL be a relative path that resolves to an existing file inside the split directory. `fps` SHALL be 30, `sequence_arm` `A` or `B`, and `first_fault` `shallow` or `inward`. For the final split, `view_deg` SHALL equal the angle recorded in the public audit.

#### Scenario: Path escapes split
- **WHEN** `video_file` is absolute or resolves outside `data/local/<split>/`
- **THEN** validation fails naming the session key and path

#### Scenario: Wrong final angle
- **WHEN** a final session's `view_deg` differs from `file_audit.json`
- **THEN** validation fails naming the session

### Requirement: Reps manifest
`reps.csv` SHALL have header `person_id,recording_id,rep_index,start_frame,end_frame,instructed_label,instructed_fault,observed_label,observed_fault,annotation_status`. Keys SHALL be unique and SHALL join to a session. Each session SHALL have exactly rep indices 1–19. Bounds SHALL be 0-based inclusive with `start <= end`, and annotated intervals in a recording SHALL not overlap. Rows SHALL follow these status rules:
- `ok` requires bounds and either observed 1 with fault `none`, or observed 0 with fault `shallow`, `inward`, `both` or `undetermined`.
- `ambiguous` requires bounds and blank observed fields.
- `missing` requires blank bounds and blank observed fields.

#### Scenario: Missing scheduled rep
- **WHEN** a session lacks a row for rep index 7
- **THEN** validation fails naming the session and index

#### Scenario: Overlapping bounds
- **WHEN** two reps in one recording have overlapping frame intervals
- **THEN** validation fails naming both rep keys

#### Scenario: Invalid status combination
- **WHEN** an `ambiguous` row has an observed label
- **THEN** validation fails naming the rep key

### Requirement: Instruction schedule
Instructed labels SHALL equal arm A `0 0 0 0 1 0 0 1 1 0 1 0 1 1 1 1 0 0 0` or arm B (its complement), as assigned to the session. Instructed faults SHALL be `none` on instructed 1s and SHALL alternate between `shallow` and `inward` on instructed 0s, starting with the session's `first_fault`.

#### Scenario: Wrong alternation
- **WHEN** two consecutive instructed-0 reps share the same instructed fault
- **THEN** validation fails naming the second rep key
