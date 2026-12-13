# Tasks

## 0. Preflight (stop if any check fails)

- [x] 0.1 Angle locked. Verify: `! grep -q 'Locked angle:\*\* PENDING' docs/capture_protocol.md` exits 0. _(Deviation, 2026-12-10: the pilot gate did not pass at any angle; the project lead locked 35° without re-piloting. Task 2.0 replaces the gate check. See `docs/capture_protocol.md` §Gate deviation.)_
- [ ] 0.2 Upstream team task closed. Verify: `! grep -qE '^- \[ \] (5\.3|7\.2)' openspec/changes/build-data-pose-features/tasks.md`. If it fails, finish `build-data-pose-features` 5.3 first.
- [ ] 0.3 Final-split and lock code present. Verify: `python -c "from src.features import lock_capture, run"` exits 0.
- [ ] 0.4 Consent folder exists. Verify: `test -d data/local/admin`.

## 1. Participants and scripts

- [ ] 1.1 Book four sessions and record consent for each. Verify: admin roster lists 4 IDs, each with a consent date earlier than the recording date.
- [ ] 1.2 Generate a private script per participant (arm, first fault, alternating faults on instructed 0s). Verify: `python -c "from src.data import ARM_A; print(ARM_A)"` prints the arm A pattern and each script's arm pattern matches A or B.

## 2. Recording

- [ ] 2.0 First-session pose check (replaces the pilot gate). Record the first participant only, segment the take, and run `python -m src features --split final` (pose validity does not need observed labels; use `ambiguous` with bounds as placeholders if labels are not ready). Verify: in `data/derived/final/features.csv`, at least 14 of reps 4–19 have `feature_status=ok` together with their three immediate predecessors. If not, correct framing (both knees and ankles visible, upright torso) and repeat before recording anyone else.
- [ ] 2.1 Record each session under the locked setup, continuous, 30 fps. Verify: every `sessions.csv` row has `fps=30` and `view_deg` equal to the locked angle.
- [ ] 2.2 Retake a void or incomplete take with the same participant and assignment; if that is not possible, record it as unavailable. Verify: block counts (A-shallow, B-shallow, A-inward, B-inward) differ by at most one.

## 3. Segmentation and blinded labeling

- [ ] 3.1 Segment each rep and mark unidentifiable reps `missing`. Verify: `reps.csv` has indices 1–19 per session and `python -m src features --split final` reaches the schema checks without error.
- [ ] 3.2 Build the seeded shuffled clip set with opaque filenames, no audio and no session text; keep the mapping local. Verify: clip filenames contain no participant, session or instruction text.
- [ ] 3.3 Primary labeler scores each clip with the locked rubric. Verify: every `reps.csv` row passes the status/label combination rules.

## 4. Second-labeler review

- [ ] 4.1 Second labeler scores four bounded reps per participant, sampled from sorted opaque IDs with seed 441. Verify: the selected list is reproducible from the seed.
- [ ] 4.2 Compute agreement, re-review disagreements blind with both labelers, and mark unresolved clips ambiguous. Verify: the review note reports reviewed count, agreement denominators and gradability disagreements.
- [ ] 4.3 If no independent labeler is available, record the limitation. Verify: `docs/capture_protocol.md` contains the limitation with a date.

## 5. Coverage gate and lock

- [ ] 5.1 Run `python -m src features --split final` with no model and read the private preflight. Verify: the count of people with both observed classes on complete windows is recorded. If fewer than six, record the descriptive-evaluation decision.
- [ ] 5.2 Run `python -m src features --split final --lock-capture`, then run it again. Verify: `data/local/final/capture_lock.json` exists, and the second run exits 0 and leaves the file byte-identical.
- [ ] 5.3 Restrict observed labels and final derived files to capture staff until the freeze. Verify: the pipeline lead holds only `capture_lock.json`.
