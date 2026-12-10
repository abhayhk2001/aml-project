# Spec Delta

## Purpose

Define how the self-recorded final test set is recruited, recorded, labeled and locked, so that the single final evaluation runs on data collected under the pilot-approved protocol.

## ADDED Requirements

### Requirement: Consent and participant identity
Every recorded participant SHALL have written consent recorded under `data/local/admin/` before any recording starts. Participant IDs SHALL be stable project-wide. The pilot volunteer MAY take part in the final set (project-lead decision, 2026-12-10); this SHALL be recorded in `docs/capture_protocol.md` and disclosed as a limitation in the report.

#### Scenario: Recording without consent
- **WHEN** a participant has no consent record dated before their first recording
- **THEN** the session is not entered into `sessions.csv`

#### Scenario: Pilot volunteer also in final set
- **WHEN** the pilot volunteer records a final session
- **THEN** the session is kept, its participant ID is listed in `docs/capture_protocol.md` as the pilot volunteer, and the report states that one final participant also recorded the pilot takes

### Requirement: Session assignment and continuity
The first eight usable recordings SHALL be assigned in blocks of four to `(A, shallow)`, `(B, shallow)`, `(A, inward)`, `(B, inward)`. Each recording SHALL be one continuous 19-rep take. Only the first protocol-valid complete take per person SHALL be included. A reserve replacing a void recording SHALL take the same assignment.

#### Scenario: Interrupted take
- **WHEN** a recording is interrupted mid-sequence
- **THEN** the void take is kept as documented, a new full take is recorded only if the participant agrees, and history restarts within the new take

#### Scenario: Unbalanced final block
- **WHEN** an odd number of recordings finish
- **THEN** the arm counts may differ by one and the difference is recorded

### Requirement: Scripted sequence
Each session SHALL follow arm A `0 0 0 0 1 0 0 1 1 0 1 0 1 1 1 1 0 0 0` or arm B, with the two scripted faults alternating on instructed 0s starting from the assigned first fault. A repeat SHALL NOT be requested because an observed label differs from the instruction.

#### Scenario: Observed label differs from instruction
- **WHEN** the observed label of a rep differs from its instructed label
- **THEN** the rep keeps its observed label and the participant is not asked to repeat it

### Requirement: Blinded segmentation and labeling
Rep bounds SHALL run from the first frame of intentional descent to the last frame of return to standing, inclusive. Clips SHALL be presented in a seeded shuffle with opaque filenames, no audio and no instruction, session position or prediction. A rep SHALL be `ok` with observed 1 when both faults are assessable and absent, `ok` with observed 0 when either is clearly present, and `ambiguous` with blank observed fields when neither can be established. A rep that cannot be identified SHALL be `missing` with no bounds.

#### Scenario: One fault established, the other unassessable
- **WHEN** a present fault establishes the label and the other fault cannot be judged
- **THEN** the rep is `ok` with observed 0 and fault `undetermined`

#### Scenario: No fault established and a criterion unassessable
- **WHEN** no fault is established and either criterion is unassessable
- **THEN** the rep is `ambiguous` with blank observed fields

### Requirement: Second-labeler review
A second labeler SHALL independently score four bounded final reps per participant, sampled without replacement from sorted opaque IDs with seed 441, or all bounded reps when fewer than four exist. The review report SHALL state the number reviewed, binary agreement on jointly gradable reps, the agreement denominators and the gradability disagreements. Disagreements SHALL be re-reviewed by both labelers on the same blinded inputs, and clips still unresolved SHALL be marked ambiguous.

#### Scenario: Independent labeler unavailable
- **WHEN** no independent labeler is available by the review cutoff
- **THEN** the shuffled procedure is used with the available labeler and the limitation is recorded in `docs/capture_protocol.md`

### Requirement: Coverage gate before lock
Before locking, the capture lead SHALL run `features --split final` without a model. The run SHALL report the number of people with both observed classes among complete windows for reps 4–19. Fewer than six such people SHALL be recorded as a descriptive-evaluation decision, and the lock SHALL still be created only after manifests and videos are final.

#### Scenario: Fewer than six qualifying people
- **WHEN** the preflight finds fewer than six people with both classes
- **THEN** the count is recorded and the evaluation is planned as descriptive, with no comparison metrics published

### Requirement: Lock and access control
The capture lead SHALL run `features --split final --lock-capture` once manifests and videos are final. After locking, observed labels and final derived files SHALL be accessible only to capture staff until the freeze is written. The pipeline lead SHALL receive only the hash manifest.

#### Scenario: Reserve used after lock
- **WHEN** a session must change after `capture_lock.json` exists
- **THEN** the change is refused by the lock command and is recorded as a documented unavailable rep instead
