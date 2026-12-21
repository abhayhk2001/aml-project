# KineSquat capture protocol

The pilot helped us choose a camera angle. Only the four final sessions
counted toward the held-out evaluation. Each participant performed bodyweight
squats in front of a single phone at a fixed 35° view. The REHAB26-ViewAngles audit
used the same target angle when selecting public camera streams.
The [web validation set](data_card_web_validation.md) provided a separate
check on footage from other camera angles.

## Camera angle and pilot

The pilot acceptance rule required at least 14 of reps 4–19 to have an observed
label, usable pose features, and three consecutive preceding reps with usable
features. The pilot also needed at least one usable example each of correct form,
a shallow squat, and inward knee movement.

| Take | View | Eligible targets out of 16 | Main limitation |
| --- | --- | --- | --- |
| Initial | 45° | At most 5 | The far knee and ankle lost visibility near the bottom, and some reps lacked a usable descent or ascent. |
| Initial | 35° | At most 9 | The far leg was occluded on some inward-knee reps. |
| Initial | 55° | 0 | The far leg was occluded through most of the take. |
| Labeled retake | 35° | 6 | Three reps lacked a usable descent or ascent, interrupting later history windows. All three label categories were present. |

One volunteer recorded the three initial takes with the same 19-rep instruction
sequence. Their counts are upper bounds based on pose and history availability
before labeling. In shallow reps with a pronounced forward lean, the projected
torso length sometimes shrank along with hip height, flattening the normalized
height signal used to find the bottom.

The team selected 35° on December 10, 2026, after the initial takes. The pilot
and the labeled retake both fell short of the acceptance threshold. For the
final sessions, the protocol called for an upright torso and framing that kept
both knees and ankles visible. The pilot volunteer also recorded a final
session. Pilot recordings informed camera setup. Model and threshold selection
used the public training data.

## Final capture

The setup used one level, tripod-mounted phone with the participant's whole body
in frame. The protocol required written consent before recording and allowed
participants to use a comfortable depth and stop at any time. The capture notes
leave camera height and distance unspecified. The protocol called for checking
the first session with `python -m src features --split final` before recording
the remaining participants.

Each participant recorded 19 reps using a fixed instruction sequence (arm A).
Three participants started with an inward-knee fault and one started with a
shallow fault. The cohort was reduced from eight planned participants plus two
reserves to four before scoring. The decision rule requires at least six paired
participants for a conclusive outcome, so the final comparison was inconclusive.

### Which reps counted?

All four models could score **56 of the 76 recorded reps** (4 × 19).
The comparison excluded 20 reps for three reasons.

- **12 warm-ups.** Reps 1–3 of each session had fewer than three prior reps.
- **2 unavailable target poses.** P01 and P04 each lacked usable pose
  features for rep 12.
- **6 incomplete histories.** For both participants, reps 13–15 had usable
  poses, but each three-rep history included rep 12. The single-rep model
  could still score them. The comparison resumed at rep 16.

## Rep boundaries and labeling

A rep spans the first frame of intentional descent through the last frame of
return to standing, inclusive. Rest frames stay outside the rep. For the final
recordings, the team drafted rep boundaries from the knee-flexion signal.

- **Shallow.** At the bottom of the rep, the hip crease clearly stays above
  knee level.
- **Inward.** During the rep, either knee clearly travels inside the line from
  hip to foot.
- **Correct (`1`).** Both faults are assessable and absent. The observed fault
  is `none`.
- **Incorrect (`0`).** Record `shallow` or `inward` when one fault is present
  and the other is absent, `both` when both are present, or `undetermined`
  when one fault is present and the other cannot be assessed.
- **Ambiguous.** No fault is clear and at least one criterion cannot be
  assessed. Leave the observed fields blank.

The original plan called for labeling before model scoring, with reviewers
blind to the instructions. A second reviewer would independently label four
reps per participant, sampled with seed 441. A team member who participated and
knew the instructions reviewed the recordings and reported that every rep
matched its instruction. The observed labels were entered from that review.
Face-blurred still frames were sent to an AI service for a separate depth-only
check. The labels had no independent human second review.

## Video and pose processing

The team used FFmpeg 9.1 to normalize recordings to one upright, silent stream
at a constant 30 fps before annotation. The manifest frame indices refer to the
normalized videos.

```sh
ffmpeg -i input.mov -map 0:v:0 -vf fps=30 -c:v libx264 -pix_fmt yuv420p -an output.mp4
```

Local pose extraction and optional public re-extraction use MediaPipe 0.10.20
legacy Pose with a fresh tracker per video. Settings are `model_complexity=1`,
`static_image_mode=False`, `smooth_landmarks=False`,
`enable_segmentation=False`, and detection and tracking confidence thresholds
of `0.5`. Landmarks receive no post-extraction smoothing.

`python -m src check-public --view 35 --pose-source released` writes overlays
to `data/derived/public/`. The 35° audit produced 15 overlays across five
people. The team spot-checked two streams for alignment at the hips, knees, and
ankles.

## Local manifests

The pipeline reads `sessions.csv` and `reps.csv` under
`data/local/<split>/`. These manifests and the underlying recordings are
kept in team storage.

| Manifest | Field | Meaning |
| --- | --- | --- |
| Both | `person_id`, `recording_id` | Together identify a recording. |
| Sessions | `video_file` | Path to the normalized video, relative to the split directory. |
| Sessions | `fps`, `view_deg` | Frame rate must be 30. The final view must match the public audit. |
| Sessions | `sequence_arm` | Instruction sequence `A` or `B`. Arm B flips each correct/incorrect instruction in arm A. |
| Sessions | `first_fault` | `shallow` or `inward` for the first instructed fault. |
| Reps | `rep_index` | One row per rep from 1 through 19, including missing reps. |
| Reps | `start_frame`, `end_frame` | Zero-based, inclusive frame indices. Leave both blank for missing reps. |
| Reps | `instructed_label`, `instructed_fault` | Scheduled label and fault. Fault types alternate across instructed incorrect reps. |
| Reps | `observed_label`, `observed_fault` | Label and fault from video review. Leave both blank for ambiguous or missing reps. |
| Reps | `annotation_status` | `ok`, `ambiguous`, or `missing`. |
