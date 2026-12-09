# KineLift capture protocol

Status: **draft, pilot not yet recorded.** Fields marked `PENDING` are filled in by the capture lead from the pilot (task 5.3). The locked angle here must equal the `--view` passed to `check-public` and recorded in `data/local/final/sessions.csv`.

## Pilot angle decisions

| Attempt | Angle | Result (pass/fail) | Gate counts (valid targets of 16, categories present) | Notes |
| --- | --- | --- | --- | --- |
| 1 | 45° | PENDING | PENDING | PENDING |
| 2 (if needed) | 35° | PENDING | PENDING | PENDING |
| 3 (if needed) | 55° | PENDING | PENDING | PENDING |

Only the first passing angle is locked. One framing correction and repeat at a failed angle is allowed while the volunteer is comfortable. If no angle passes, final capture pauses for a scope decision.

**Locked angle:** PENDING (35, 45 or 55)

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

## Video normalization

Local video must be one upright stream at constant 30 fps. `features` rejects anything else and prints the normalization command:

```sh
ffmpeg -i <input> -map 0:v:0 -vf fps=30 -c:v libx264 -pix_fmt yuv420p -an <output>
```

Normalization is applied before annotation, so `reps.csv` frame indices refer to the normalized file. Record here any normalized file and the FFmpeg version: PENDING.

## Public overlay check

`check-public --pose-source released` writes one overlay per selected stream to `data/derived/public/overlay_<stream>.png`. Check that the landmarks sit on the hips, knees and ankles in each one, and record the result here: PENDING (not yet run; needs `videos.zip`).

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
