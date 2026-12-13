# KineSquat capture protocol

Status: **angle locked at 35° by project-lead decision on 2026-12-10, without a passing pilot gate** (see Gate deviation below). Fields still marked `PENDING` are filled in by the capture lead at the first final session. The locked angle here must equal the `--view` passed to `check-public` and recorded in `data/local/final/sessions.csv`.

## Pilot angle decisions

| Attempt | Angle | Result (pass/fail) | Gate counts (valid targets of 16, categories present) | Notes |
| --- | --- | --- | --- | --- |
| 1 | 45° | fail | at most 5 of 16 (pose only, before labels) | 15 of 19 reps pose-valid. Reps 2, 5: far knee/ankle visibility < 0.5 for 9–12 consecutive frames at the bottom (`long_invalid_run`). Reps 10, 12: `no_two_phases`; rep 19 bottom picked at a standing frame. |
| 2 | 35° | fail | at most 9 of 16 (pose only, before labels) | 15 of 19 reps pose-valid. Reps 2, 4, 7 (instructed inward): far leg occluded (`low_valid_fraction` / `long_invalid_run`). Rep 3 (shallow): `no_two_phases`. |
| 3 | 55° | fail | 0 of 16 | Far leg occluded through most reps; 1 of 19 reps pose-valid. |
| 4 | 35° (re-shoot, `data/trial/trial.MOV`, normalized to `data/local/pilot/trial_35.norm.mp4`, FFmpeg 9.1) | fail | 6 of 16 with observed labels; categories present (reps 4–19: correct 8, shallow 4, inward 4) | 19 of 19 reps pose-valid. Reps 2, 6, 10: `no_two_phases`, which removes history for reps 5–13. Labels: as instructed (arm A, first fault shallow), confirmed by the project team from the video. |

All three takes were recorded on 2026-12-10 by one volunteer (`data/pilot/35.MOV`, `45.MOV`, `55.MOV`), 19 reps each, arm A with first fault shallow. Gate ceilings were computed from pose validity alone; observed labels were not annotated because no angle could reach 14 of 16.

**Failure causes.** (1) At the bottom of inward reps the far knee and ankle are occluded, so visibility drops below 0.5. (2) On shallow reps with a strong forward lean, the 2D torso length shrinks roughly as fast as the hip drops, so `q = (ankle.y - hip.y) / torso` barely changes and the bottom is not found.

**Gate deviation.** The project lead locked 35° (best of the three) without re-piloting, under deadline pressure. The feature definitions are unchanged. Mitigations for final capture: participants keep the torso upright, and the camera is framed so that both knees and ankles stay visible throughout, including on inward reps. The first final session is run through `features --split final` and checked for pose validity before any further participant is recorded; if it shows the same failures, framing is corrected before continuing.

**Cohort deviation (2026-12-13).** The final test set is four participants, not the planned eight plus two reserves. This was decided before any final scoring. The decision rule is unchanged: it needs at least six paired people for any other outcome, so the result will be inconclusive and the per-person numbers are descriptive only.

Only the first passing angle is locked. One framing correction and repeat at a failed angle is allowed while the volunteer is comfortable. If no angle passes, final capture pauses for a scope decision.

**Locked angle:** 35° (project-lead decision, 2026-12-10; pilot gate not passed, see above)

**Pilot volunteer in the final set.** The pilot volunteer also records a final session (project-lead decision, 2026-12-10). The pilot takes were not annotated or used to tune any model or threshold, but the camera set-up was chosen from them. Pilot volunteer's final participant ID: PENDING. Disclose this as a limitation in the report.

## Set-up

- Camera: one phone, fixed on a tripod, level.
- Height and distance: PENDING (record the values used in the passing pilot take).
- Framing marks: PENDING (tape marks for feet and camera position).
- Frame rate: 30 fps, upright, whole body visible from head to feet throughout the rep.
- Participant: bodyweight squats only, comfortable depth, may stop at any time.
- Written consent is recorded under `data/local/admin/` before any recording.

## Pose settings

MediaPipe 0.10.20 legacy `Pose` with `model_complexity=1`, `static_image_mode=False`, `smooth_landmarks=False`, `enable_segmentation=False`, `min_detection_confidence=0.5`, `min_tracking_confidence=0.5`. A fresh tracker per video. No smoothing after pose. The same settings are used for the public re-extraction route.

## Final rubric wording

Fix the wording after the pilot. Current draft, to be replaced only by a recorded clarity edit that keeps the same two faults:

- **Shallow:** at the lowest point of the rep, the hip crease clearly stays above knee level.
- **Inward:** during the rep, either knee clearly moves inside the line from hip to foot.
- A rep is **correct** (observed 1) only when both faults are assessable and absent.
- A rep with one fault clearly present is incorrect (observed 0).
- If one fault is established and the other cannot be judged: `undetermined`.
- If both are present: `both`. If neither is established and a criterion is unassessable: `ambiguous` (blank observed fields).
- Rep bounds: first frame of intentional descent to last frame of return to standing, inclusive. Rest frames stay outside.

Label examples (for the labeler's training, with permission before any example leaves the team): PENDING.

## Labeling procedure

- Primary labeler who did not see the script, if available. Label before any model prediction.
- Clips are presented in a seeded shuffle with opaque filenames and no audio, instruction, session position or predictions.
- A second labeler independently scores four bounded final reps per participant, sampled from sorted opaque IDs with seed 441. Report the count reviewed, agreement and disagreements. Re-review disagreements blind. If no independent labeler is available, state that limitation.

**Labeling deviation (2026-12-13).** Labels were not blind. One team member, who was also a participant and knew the script, watched the videos and reported that every rep matched its instruction; observed labels were entered from that report. No independent second labeler reviewed them. Rep bounds were drafted automatically from the knee-flexion angle, not segmented by hand.

**Labeling deviation (2026-12-13).** Labels were not blind. A team member who was also a participant and knew the script reported that every rep matched its instruction, and observed labels follow that report. An AI assistant made a separate depth-only check from face-blurred still frames, which were sent to the AI service; it did not judge inward knee movement. No independent human second labeler reviewed the reps. Rep bounds were drafted automatically from the knee-flexion angle, not segmented by hand. All four sessions used arm A; first fault was inward for three and shallow for one.

## Video normalization

Local video must be one upright stream at constant 30 fps. `features` rejects anything else and prints the normalization command:

```sh
ffmpeg -i <input> -map 0:v:0 -vf fps=30 -c:v libx264 -pix_fmt yuv420p -an <output>
```

Normalization is applied before annotation, so `reps.csv` frame indices refer to the normalized file. Record here any normalized file and the FFmpeg version: pilot takes normalized with FFmpeg 9.1 to `data/local/pilot/pilot_{35,45,55}.norm.mp4` (iPhone source: rotation -90, variable frame rate, audio).

Final takes (2026-12-13): four videos normalized with FFmpeg 9.1 to `data/local/final/*.norm.mp4`.

## Public overlay check

`check-public --pose-source released` writes one overlay per selected stream to `data/derived/public/overlay_<stream>.png`. Check that the landmarks sit on the hips, knees and ankles in each one, and record the result here: 2026-12-10, `--view 35 --pose-source released`: 15 overlays (cam1, cam2 and cam3 for each of 5 people). Spot-checked Vasil cam3 and Terka cam1; landmarks sit on hips, knees and ankles. An earlier 45° run (10 overlays) also passed.

## Manifest column reference

`data/local/<split>/sessions.csv`

| Column | Meaning |
| --- | --- |
| `person_id`, `recording_id` | Key. Stable project-wide participant ID. |
| `video_file` | Relative path inside the split directory. |
| `fps` | Must be 30. |
| `view_deg` | Locked angle (final must match the public audit). |
| `sequence_arm` | `A` or `B` (B swaps 0 and 1 in the instructed sequence). |
| `first_fault` | `shallow` or `inward`, the first instructed fault on an instructed 0. |

`data/local/<split>/reps.csv`

| Column | Meaning |
| --- | --- |
| `rep_index` | 1–19, all present per session. |
| `start_frame`, `end_frame` | 0-based inclusive; blank for `missing`. |
| `instructed_label`, `instructed_fault` | From the arm schedule; faults alternate from `first_fault`. |
| `observed_label`, `observed_fault` | From video; blank for `ambiguous` and `missing`. |
| `annotation_status` | `ok`, `ambiguous` or `missing`. |
