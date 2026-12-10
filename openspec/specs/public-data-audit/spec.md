# public-data-audit Specification

## Purpose
Validate the REHAB26-ViewAngles release, apply the supervised-target and camera-selection rules for the pilot-approved angle, and publish one audit artifact that every later stage trusts.

## Requirements

### Requirement: Release integrity
`check-public` SHALL verify the MD5 of `Segmentation.csv`, `Segmentation.txt`, `Error_types.csv` and `joint_names.txt` against the values on Zenodo record 23018128. With `--pose-source released` it SHALL also verify `jointSequences-mediapipe.zip`. With either pose source it SHALL also verify `videos.zip`. Either source needs the selected video streams: the released route uses them for frame dimensions and the re-extraction route uses them for poses.

#### Scenario: Checksum mismatch
- **WHEN** any required release file is absent or its MD5 differs from the recorded value
- **THEN** the command exits nonzero naming the file and writes no audit

#### Scenario: Joint order
- **WHEN** `joint_names.txt` does not list the 33 MediaPipe landmarks in the documented order
- **THEN** the command exits nonzero naming the first mismatching index

### Requirement: Squat annotation parsing
The system SHALL parse `Segmentation.csv` as semicolon-separated UTF-8 and keep rows with `exercise_id=6`. It SHALL validate unique `(video_id, person_orientation, repetition_number)` keys and 0-based inclusive frame bounds with `first_frame <= last_frame`. It SHALL allow correctness scores 1 or 5 only and orientations in `{0,10,20,30,40,45,50,60,70,80,90}`. Score 1 SHALL map to label 1 (correct) and score 5 to label 0 (incorrect).

#### Scenario: Invalid row
- **WHEN** a squat row has an unknown orientation, a score other than 1 or 5, reversed bounds or a duplicate key
- **THEN** the command exits nonzero naming that rep key

### Requirement: Supervised-target rule
A rep SHALL be target-eligible if it is correct, or if the union of its primary `error_description` and its comma-split, whitespace-trimmed `additional_errors` contains `ERR_KNEES_INSIDE` or `ERR_SHALLOW_SQUAT`. Its fault SHALL be `none`, `shallow`, `inward`, `both` or `other`. Ineligible reps SHALL remain in the timeline as unlabeled context and SHALL keep their raw correctness. The audit SHALL report how many rubric matches come from intended codes only, additional codes only, or both.

#### Scenario: Other-fault rep
- **WHEN** an incorrect rep's only code is `ERR_LIFTED_HEELS`
- **THEN** it is not target-eligible, its fault is `other`, and it still appears in the timeline

### Requirement: Expected annotation counts
Before any pose check, the audit SHALL count 554 squat reps (276 correct, 278 incorrect), 5 people and 55 recording-orientation groups. It SHALL count 388 eligible targets (276 correct, 112 incorrect; 56 per fault, all from intended codes, none from additional codes), and 223 eligible targets with three physical predecessors in their raw group (111 correct, 112 incorrect). It SHALL count 56 targets (all incorrect) where all three predecessors are also eligible. Any difference SHALL stop the command.

#### Scenario: Counts reproduce
- **WHEN** `check-public` runs on the verified release
- **THEN** every count above is recorded in `file_audit.json` and matches

#### Scenario: Counts differ
- **WHEN** any count differs from the expected value
- **THEN** the command exits nonzero reporting expected and observed values and writes no audit

### Requirement: Camera selection per orientation
For person orientation `o`, cams 1, 2 and 3 SHALL have signed viewing angles `-o`, `45-o` and `90-o`. For the selected angle `DEG`, the system SHALL pick the camera minimising `abs(abs(view)-DEG)`, breaking ties by lower camera number. It SHALL use that one camera for every rep of the orientation and keep one row per physical rep.

#### Scenario: Orientation 20
- **WHEN** `o = 20`
- **THEN** cam2 is selected for 45° and cam3 for 55°

#### Scenario: Tie
- **WHEN** two cameras are equally close to `DEG`
- **THEN** the lower-numbered camera is selected

### Requirement: Audit artifact
`check-public` SHALL write `results/public/file_audit.json` atomically. The file SHALL record `view_deg`, `pose_source`, release MD5s, and the annotation counts by person, class and fault. It SHALL record the selected camera and signed view per group, and each selected pose or video member name with its SHA-256. For each selected stream it SHALL record the measured frame width and height, rotation and frame count. It SHALL also record the documented-format deviation (released 2D x/y are normalized, not pixels; missing detections are all-zero rows). No other file under `results/public/` SHALL be written.

#### Scenario: Rerun with different angle
- **WHEN** `check-public` is rerun with a different `--view`
- **THEN** the audit is replaced as a whole and downstream readers detect the change through its hash
