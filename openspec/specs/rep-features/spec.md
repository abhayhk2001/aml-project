# rep-features Specification

## Purpose
Turn each annotated rep into a fixed vector of image-plane geometry features with a single quality status, expose the shared chronological history lookup, and publish `features.csv` and `qc.json` with provenance that later stages can verify.

## Requirements

### Requirement: Valid frame rule
A frame SHALL be valid only if shoulders 11/12, hips 23/24, knees 25/26 and ankles 27/28 have finite pixel coordinates and visibility ≥ 0.5. With torso length `T = |mid(S) − mid(H)|`, it SHALL also have `T ≥ 1` px, ankle separation ≥ `0.05·T`, and each side's hip–ankle vertical separation ≥ `0.05·T`. Every angle vector SHALL be at least 1 px long. Frames SHALL keep their original order and SHALL not be interpolated.

#### Scenario: Low visibility frame
- **WHEN** a frame's left knee has visibility 0.4
- **THEN** the frame is invalid and counts toward the current invalid run

### Requirement: Feature status
Each rep SHALL get the first applicable status from this list: `missing_bounds`, `source_unusable`, `frame_bounds_outside_source`, `too_few_valid_frames` (<10), `low_valid_fraction` (<0.80 of the inclusive span), `long_invalid_run` (>6 consecutive missing or invalid frames), `no_two_phases` (<3 valid frames strictly before or after the bottom), `ok`. Feature values SHALL be blank unless status is `ok`. Missing bounds SHALL have zero valid frames and a blank total. An unusable source or out-of-source bounds SHALL have zero valid frames and the annotated span as total.

#### Scenario: Mixed invalid run
- **WHEN** three missing-detection frames are followed by four low-visibility frames
- **THEN** the run length is 7 and the status is `long_invalid_run` unless an earlier status applies

#### Scenario: Bounds past array end
- **WHEN** a rep's `last_frame` exceeds the last pose row
- **THEN** the status is `frame_bounds_outside_source` and the rep key is retained

### Requirement: Feature definitions
For `ok` reps the system SHALL write these columns in this order, computed exactly as §4.3 of the implementation plan defines them:
- `knee_flex_max`, `knee_flex_range`, `hip_flex_max`, `hip_flex_range`
- `torso_tilt_max`, `torso_tilt_mean`
- `hip_drop_range`
- `knee_ankle_ratio_min`, `knee_ankle_ratio_bottom`
- `duration_seconds`
- `hip_above_knee_bottom`, `worst_inward_max`
- the six descent/ascent means of knee, hip and torso angles

Angles SHALL be unsigned degrees with cosine clipped to [-1, 1]. The bottom SHALL be the earliest valid frame with minimum `q = (mid(A).y − mid(H).y)/T`. Duration SHALL be `(end − start + 1)/fps`.

#### Scenario: Earliest bottom tie
- **WHEN** two valid frames share the minimum q
- **THEN** the earlier frame is the bottom

#### Scenario: Equal ankle x
- **WHEN** both ankles have identical x in a frame
- **THEN** that frame contributes zero inward signal

#### Scenario: Known geometry
- **WHEN** a synthetic rep has a straight standing pose and a bottom frame with known knee and hip angles
- **THEN** the computed features equal hand-derived values within 1e-9

### Requirement: Feature table
`features.csv` SHALL contain these key, metadata and status columns, followed by the 18 features:
- keys: `source`, `person_id`, `recording_id`, `orientation_deg`, `rep_index`
- metadata: `camera_id`, `view_deg`, `start_frame`, `end_frame`, `fps`, `raw_label`, `target_eligible`, `fault`, `annotation_status`
- status: `feature_status`, `valid_frames`, `total_frames`

It SHALL hold one row per public rep or scheduled local rep, including `missing` local rows. Rows SHALL be sorted by source, person, recording, orientation and numeric rep index. Local orientation SHALL be 0 and local camera `phone`.

#### Scenario: Round trip
- **WHEN** a written `features.csv` is read back
- **THEN** keys, blanks, integers and floats equal the in-memory rows

### Requirement: Shared history lookup
One lookup SHALL serve QC, training and scoring. A target at physical index `i` SHALL have history only if reps `i-3`, `i-2` and `i-1` all exist with the same source, person, recording, orientation and camera, and all have `feature_status=ok`. Target eligibility and labels of predecessors SHALL not matter. A gap SHALL never be bridged.

#### Scenario: Ambiguous context
- **WHEN** a pose-valid local predecessor is `ambiguous`, or a public predecessor is not target-eligible
- **THEN** it still counts as history

#### Scenario: Missing pose breaks window
- **WHEN** any of the three predecessors lacks `ok` features
- **THEN** the target has no history

### Requirement: QC artifact and provenance
The `features` command SHALL stage `features.csv` and `qc.json` on the same filesystem, replace the CSV, then replace `qc.json` last. `qc.json` SHALL record:
- split, selected view and pose source
- SHA-256 of the CSV and of every upstream input keyed by project-relative path (for the public split, including `file_audit.json`)
- package and FFmpeg versions, and SHA-256 of `data.py`, `pose.py` and `features.py`
- the pose, coordinate and feature conventions
- counts after pose and history by person, class, fault, angle and first exclusion reason

Readers SHALL reject a CSV whose hash differs from QC.

#### Scenario: Tampered CSV
- **WHEN** `features.csv` is edited after QC was written
- **THEN** any reader exits nonzero naming the file

#### Scenario: Stale audit
- **WHEN** `file_audit.json` changed since `features --split public` ran
- **THEN** a reader comparing recorded and current hashes exits nonzero

### Requirement: Public cohort floor
After pose and history checks, the public QC SHALL record per person the eligible targets with complete history by class. It SHALL flag the cohort as failing when any person has fewer than four per class.

#### Scenario: Below floor
- **WHEN** a public person has three incorrect eligible targets with history
- **THEN** QC records the cohort floor as failed and names that person

### Requirement: Final split preflight
For the final split, QC SHALL record each person's observed class counts on complete windows for reps 4–19, and the number of people with both classes. It SHALL run no model.

#### Scenario: Preflight count
- **WHEN** `features --split final` runs
- **THEN** `qc.json` holds per-person class counts and the count of people with both classes
