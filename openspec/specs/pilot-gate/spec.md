# pilot-gate Specification

## Purpose
Decide, from one pilot recording, whether the chosen camera angle and pose pipeline can see both rubric faults well enough to start final capture.

## Requirements

### Requirement: Pilot acceptance counts
`features --split pilot` SHALL report, for the active 19-rep take, the number of pose-valid targets among reps 4–19 that have complete history. It SHALL also report whether at least one pose-valid, labeled correct, shallow and inward rep exists. The gate SHALL pass only with ≥14 of 16 such targets and all three categories present.

#### Scenario: Missing category
- **WHEN** no pose-valid rep is observed as `inward`
- **THEN** QC marks the gate failed and names the missing category

#### Scenario: Too few valid targets
- **WHEN** 13 of 16 targets have complete history
- **THEN** QC marks the gate failed with the count

### Requirement: Landmark overlay panel
The pilot run SHALL write `data/derived/pilot/landmark_check.png`. It SHALL use the earliest accepted, labeled example of each category (correct, shallow, inward) and show hips, knees and ankles drawn on the first valid, bottom and last valid frames. It SHALL render with a headless backend.

#### Scenario: Panel content
- **WHEN** all three categories are present
- **THEN** the panel has a 3×3 grid labeled by category and frame role

### Requirement: Recorded decision
`docs/capture_protocol.md` SHALL provide fields for each attempted angle with pass/fail notes, the locked angle, height, distance, framing marks, pose settings, final rubric wording, label examples and any video normalization.

#### Scenario: Locking the angle
- **WHEN** the capture lead approves the panel and counts
- **THEN** the locked angle in the protocol equals the `--view` later passed to `check-public`
