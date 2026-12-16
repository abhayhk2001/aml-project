# Data card: KineSquat web-scraped squat validation set

We used public YouTube clips to check how the frozen KineSquat models handled unfamiliar people and camera views. We kept this check separate from the [final evaluation](capture_protocol.md) and never used the clips for training or tuning.

| Stage | Count |
|---|---:|
| Videos screened | 41 |
| Windows selected from 17 videos | 19 |
| Clips contributing labeled reps after review | 16 |
| Reps drafted across all windows | 100 |
| Labeled reps retained | 92 |
| Reps scored by the single-rep model | 91 |
| Reps scored by each history model | 43 |

One retained shallow rep (`s01` rep 5) failed the pose quality check (see §6). History models also needed three consecutive usable prior reps in the same clip (see §7).

| Dataset | Details |
|---|---|
| Collected | 13 December 2026 (downloads) |
| Final size | 92 labeled reps, 16 clips, 14 people, about 6.2 minutes of 30 fps video |
| Labels | 59 correct, 33 incorrect (29 shallow, 2 inward, 2 both) |
| Published form | Derived data only (landmarks, features, labels, source URLs) on Zenodo, DOI [10.5281/zenodo.25166739](https://doi.org/10.5281/zenodo.25166739), CC BY 4.0 |
| Not published | Video. Clips stay local and are excluded by `.gitignore` |
| Code | `tools/validate_web.py` (fetch, score), `tools/draft_reps.py` (draft, merge) |

## 1. Motivation and intended use

The KineSquat models train on REHAB26-ViewAngles and are tested on four of our own participants, all filmed at one 35° view by one phone. We wanted a check on footage none of that covered: other people, cameras, rooms, view angles and clothing. Public exercise videos provide that variety.

**Intended use:** score the frozen models once, report the results apart from the final evaluation, and look for failure modes under domain shift.

**Not intended for:** training, model selection, threshold tuning, or any claim about clinical or coaching accuracy. The set is too small and too imbalanced for any of those (see §9).

## 2. Source selection

We searched YouTube by hand for squat videos that met these criteria:

- the whole body, including both knees and ankles, stays in frame;
- the camera is fixed, with no cuts during the reps we used;
- the exercise is a bodyweight squat or a close variant (one loaded barbell clip, `i06`, is flagged below);
- one person is squatting, although a second person may be visible (`i05`);
- the video shows correct reps, shallow reps, or knees collapsing inward.

We downloaded 41 candidate videos during screening. We kept 19 windows from 17 videos and listed them in `data/local/web/sources.csv` with these columns: `clip_id, url, licence, person_id, start_s, end_s, view_deg, notes`. The clip ID prefix records the class each clip was chosen to show (`w` correct, `s` shallow, `i` inward). This was only a guess at selection time. Rep labels were assigned later and separately (§5), and several clips ended up with labels that differ from their prefix.

All 17 videos carry the standard YouTube licence. Two of the screened videos we did not use had a CC BY licence. We estimated each window's camera angle (`view_deg`) by eye, where 0 is frontal and 90 is side-on. One video (PostureFlow, `rL9nLMSfWkY`) supplies three windows (`w07`, `w08`, `i01`), so its presenter is the only person who appears more than once.

| Clip | Source video | Window (s) | View | Chosen as | Drafted | Dropped | Kept | Observed labels |
|---|---|---|---|---|---|---|---|---|
| w01 | [zhGVm7IBPuY](https://www.youtube.com/watch?v=zhGVm7IBPuY) | 9.0–45.0 | 15° | correct | 9 | 0 | 9 | 9 correct |
| w02 | [a_fb6Kz7FQg](https://www.youtube.com/watch?v=a_fb6Kz7FQg) | 0.5–30.5 | 60° | correct | 6 | 1 | 5 | 5 correct |
| w03 | [iiKn5FiVUjI](https://www.youtube.com/watch?v=iiKn5FiVUjI) | 0.0–8.0 | 45° | correct | 3 | 0 | 3 | 3 correct |
| w04 | [3F-p3BYBHRg](https://www.youtube.com/watch?v=3F-p3BYBHRg) | 26.0–60.0 | 30° | correct | 20 | 0 | 20 | 20 correct |
| w05 | [MnboqiN-4ng](https://www.youtube.com/watch?v=MnboqiN-4ng) | 40.0–60.0 | 0° | correct | 11 | 0 | 11 | 11 correct |
| w06 | [NGttLyYktTw](https://www.youtube.com/watch?v=NGttLyYktTw) | 2.0–9.0 | 0° | correct | 2 | 0 | 2 | 2 correct |
| w07 | [rL9nLMSfWkY](https://www.youtube.com/watch?v=rL9nLMSfWkY) | 93.0–104.0 | 0° | correct | 2 | 0 | 2 | 2 shallow |
| w08 | [rL9nLMSfWkY](https://www.youtube.com/watch?v=rL9nLMSfWkY) | 225.0–245.0 | 45° | correct | 5 | 1 | 4 | 4 shallow |
| s01 | [r3zzx6tVj3I](https://www.youtube.com/watch?v=r3zzx6tVj3I) | 27.5–77.0 | 30° | shallow | 8 | 0 | 8 | 8 shallow |
| s02 | [UR0kcxH6BDs](https://www.youtube.com/watch?v=UR0kcxH6BDs) | 0.0–11.0 | 40° | shallow | 12 | 0 | 12 | 12 shallow |
| s03 | [0k677NTYQKs](https://www.youtube.com/watch?v=0k677NTYQKs) | 0.0–28.0 | 0° | shallow | 3 | 0 | 3 | 3 shallow |
| s04 | [0YAFlev6AYg](https://www.youtube.com/watch?v=0YAFlev6AYg) | 4.0–22.0 | 0° | shallow | 2 | 2 | 0 | none |
| s05 | [jaPzvgZFQBI](https://www.youtube.com/watch?v=jaPzvgZFQBI) | 33.5–40.0 | 0° | shallow | 0 | 0 | 0 | none |
| i01 | [rL9nLMSfWkY](https://www.youtube.com/watch?v=rL9nLMSfWkY) | 60.0–72.0 | 0° | inward | 2 | 0 | 2 | 2 both |
| i02 | [iATRcgt2kwI](https://www.youtube.com/watch?v=iATRcgt2kwI) | 22.0–35.0 | 30° | inward | 3 | 0 | 3 | 3 correct |
| i03 | [Rq5hxJPt50Y](https://www.youtube.com/watch?v=Rq5hxJPt50Y) | 28.0–50.0 | 0° | inward | 3 | 0 | 3 | 2 correct, 1 inward |
| i04 | [4D_uowsj4vk](https://www.youtube.com/watch?v=4D_uowsj4vk) | 5.0–62.0 | 0° | inward | 5 | 2 | 3 | 3 correct |
| i05 | [vg1lsXPU--w](https://www.youtube.com/watch?v=vg1lsXPU--w) | 78.0–102.0 | 30° | inward | 2 | 2 | 0 | none |
| i06 | [GK84GSUGUW4](https://www.youtube.com/watch?v=GK84GSUGUW4) | 59.0–71.5 | 10° | inward | 2 | 0 | 2 | 1 correct, 1 inward |
| **Total** | 17 videos | | | | **100** | **8** | **92** | 59 correct, 33 incorrect |

`s04`, `s05` and `i05` contributed no reps. The rep detector found no reps in `s05` (a very small partial squat to a chair, filmed at 320×240). All drafted reps in `s04` and `i05` were dropped during review.

## 3. Scraping pipeline

`python tools/validate_web.py fetch` reads `sources.csv` and writes one normalized clip per row.

1. **Download.** Each source video is downloaded once with `yt-dlp -f "bv*[ext=mp4]/bv*/b" --remux-video mp4` into `data/local/web/raw/<video_id>.mp4`. Windows that share a video (the three PostureFlow windows) reuse the same download. yt-dlp also writes `<video_id>.info.json`, which records the upload date, resolution, frame rate and licence.
2. **Cut and normalize.** ffmpeg cuts `[start_s, end_s]` and re-encodes to one upright H.264 stream (`yuv420p`) at a constant 30 fps with no audio. This is the same normalization as our [own recordings](capture_protocol.md#video-and-pose-processing). The output goes to `data/local/web/clips/<clip_id>.mp4`, and all frame indices refer to this 30 fps clip.
3. **Skip existing.** A clip that already exists is not downloaded or cut again.

Source properties (from the yt-dlp metadata of the 17 videos used):

- Resolution: mostly 1280×720. Four are lower: 854×480 (`i05`), 854×470 (`w01`), 640×480 (`i04`) and 320×240 (`s05`).
- Native frame rate: 24, 25, 30 or 60 fps. All were resampled to 30 fps.
- Upload dates: 2010 to 2026.

**Reproducibility caveat.** A video can be removed, made private, or re-encoded by YouTube, and yt-dlp may then pick a different format. A re-download can therefore differ from the original by a few frames. The original cut clips and pose caches are kept in a team-only archive (`kinesquat_web_validation.zip`, with `SHA256SUMS`). Reproduce results from that archive, and use `fetch` only if the clips are lost.

## 4. Processing

**Pose extraction.** MediaPipe 0.10.20 legacy Pose runs on every frame with `model_complexity=1`, `static_image_mode=False`, `smooth_landmarks=False`, `enable_segmentation=False`, and detection and tracking confidence of 0.5. The tracker restarts for each clip, and nothing is smoothed afterwards. These are the same settings as the training and test pipelines (`src/pose.py`). Landmarks are cached in `data/local/web/pose_cache/<clip_id>.npy`.

**Rep drafting** (`python tools/draft_reps.py draft`):

- Signal: `q = (ankle_mid.y − hip_mid.y) / median torso length`, with one torso scale per clip. A per-frame scale cancels the signal when the torso leans forward, which is what went wrong in our pilot. Frames where any hip, knee or ankle has visibility ≤ 0.5 are left as gaps.
- The signal is gap-filled by linear interpolation and smoothed with a 5-frame moving average.
- Bottoms are found as peaks of `−q` with `scipy.signal.find_peaks`, using prominence ≥ max(0.06 torso, 0.3 × the 5–95 percentile span) and at least 20 frames between peaks.
- Each rep starts where the hip has dropped 10% of the way from the preceding top to the bottom, and ends where it is back within 10% of the following top. Both ends are padded by 2 frames. Reps never overlap, and reps shorter than 15 frames are discarded.
- The detector drafted 100 reps across 18 clips (none in `s05`).

**Blind labeling sheets.** For each drafted rep, one JPEG sheet shows four frames: start, mid-descent, bottom and end. Sheets are named by a shuffled opaque ID (`r001`–`r100`, `random.Random(441)`), so the labeler cannot see which clip a rep came from or which class it was chosen to show.

**Merge** (`python tools/draft_reps.py merge`). This step joins `labels.csv` onto `reps_draft.csv` to produce `reps.csv`. Reps labeled `drop` are removed. The drafted `rep_index` is kept, so a dropped rep leaves a gap, and the history models never bridge a gap.

**Features.** At scoring time, each rep goes through the same `score_rep` used for the public and final data (`src/features.py`). That gives per-frame validity checks, rep quality status and 18 kinematic features.

## 5. Annotation

| Field | Values |
|---|---|
| `observed_label` | `1` correct, `0` incorrect, `drop` (not a usable squat rep) |
| `observed_fault` | `none` for correct reps. For incorrect reps: `shallow` (not deep enough), `inward` (knees collapse inward) or `both` |

**Process.** An AI model drafted a label, fault and short reason for each of the 100 blind sheets. In `labels.csv`, each comment starts with `AI draft:` and names the cue used, for example "quarter squat, hip clearly above knee". The authors then reviewed every draft against the sheet and, where needed, the clip. They corrected labels where needed and marked 8 reps `drop`: 4 where the person was standing with no squat in the rep window, 2 single-leg band drills, 1 knee raise, and 1 rep hidden by a video transition overlay. The `AI draft:` prefix was left in the comments as a record of where each label started.

**What a label means.** A label is a visual judgment from one camera view and a few frames. It is not a clinical or coaching assessment. A rep counts as deep enough when the hip reaches about parallel or below, and knees count as inward when they fall inside the hip–ankle line. Heel-elevated and wide-stance squats were judged on depth and knee tracking, not on stance. Reps near parallel were flagged in the drafts for a closer depth check.

**Agreement.** We did not measure inter-rater agreement. The labels come from one review pass.

## 6. Composition

| Class | Reps | Clips | Notes |
|---|---|---|---|
| correct | 59 | 10 | 45 of them come from four follow-along or demo clips (`w01`, `w02`, `w04`, `w05`) |
| shallow | 29 | 5 | `s01`, `s02` and the PostureFlow presenter's windows dominate |
| inward | 2 | 2 | `i03`, `i06` |
| both | 2 | 1 | `i01` |
| **total** | **92** | **16** | 14 people. The PostureFlow presenter appears in 3 windows (8 reps) |

- Rep length: median 1.33 s.
- Quality status: 91 `ok` and 1 `no_two_phases` (`s01` rep 5, which has too few valid frames on one side of the bottom).
- View angles of the 16 clips: 0° (7), 10–15° (2), 30° (3), 40–45° (3), 60° (1). This range is wider than the single 35° view used for model selection and testing.
- People: 3 women and 11 men in the final 14, from the apparent-gender tag in the working IDs we assigned at selection time (e.g. `madfit_f1`). Released IDs are pseudonymous (`web_p01`–`web_p14`). We did not record age, ethnicity or body type.

## 7. Use in this project

`python tools/validate_web.py score` scores every rep with the frozen bundle. It tries `results/public/model/` first and then `model/`, and writes `results/web/predictions.csv` and `results/web/summary.json`. History models need the three preceding reps in the same clip with no gap. The first reps of each clip are scored by the single-rep fallback, so the history models score only 43 reps.

Results with `model/bundle.pkl` (pooled over reps, not averaged per person):

| Model | Scored | Balanced accuracy | Recall (correct) | Recall (incorrect) |
|---|---|---|---|---|
| current (single rep) | 91 | 0.601 | 0.983 | 0.219 |
| history | 43 | 0.406 | 0.813 | 0.000 |
| history_only | 43 | 0.594 | 0.188 | 1.000 |
| smoothed | 43 | 0.575 | 0.969 | 0.182 |

The single-rep model scored 59 correct reps and 32 faults. It caught 7 faults and missed 25, including 22 shallow squats.

The history subset contained 32 correct reps and 11 shallow squats. The `history` model caught none of those 11 faults. No inward faults qualified, including reps with both faults. Because the models scored different subsets, these results cannot tell us whether adding history improves performance. The demo reports only aggregate web results.

## 8. Licensing, consent and redistribution

- **Video is not redistributed.** The source videos belong to their creators under the standard YouTube licence. Raw downloads, cut clips and labeling sheets stay in `data/local/web/` (git-ignored) and in a team-only archive whose name is also git-ignored.
- **What is published.** The Zenodo record ([10.5281/zenodo.25166739](https://doi.org/10.5281/zenodo.25166739)) contains only derived data: per-frame landmarks normalized to an ankle-midpoint origin and torso-length units, 18 features per rep, labels and quality status, and each clip's source URL and time window. Our licence (CC BY 4.0) covers only these derived data.
- **Consent.** The people in these videos did not consent to this use. We reduced the impact by sharing no pixels, using pseudonymous IDs, and keeping only the apparent-gender tag in unpublished working IDs.
- **Takedown.** If a creator asks for a clip to be removed, we will publish a new Zenodo version without that clip's rows and update this card.

## 9. Known limitations and biases

- **Size and imbalance.** 92 reps with only 4 inward-knee examples. Inward-knee recall cannot be estimated reliably.
- **Selection bias.** Clips were chosen by hand because they clearly showed each class. Instructional videos often exaggerate faults or use cues (bands, PVC pipes, chairs) that everyday footage lacks.
- **Few people dominate.** Four clips account for 45 of the 59 correct reps, and one presenter appears in three windows.
- **Labels.** AI-drafted labels from single-view stills, reviewed in one pass, with no agreement measurement. Depth near parallel is the most uncertain call.
- **Estimated views.** View angles were judged by eye, and several clips are frontal, where the model has trouble judging depth.
- **Off-protocol content.** `i06` is a loaded barbell squat, and `i04`/`i02` use resistance bands.
- **Pose quality.** All results depend on MediaPipe. Low resolution, dark scenes (`w02`) and a hidden far leg cause invalid frames.
- **Link rot.** Source URLs can stop working, and re-downloads may differ (§3).

## 10. Files and maintenance

| Path | Tracked? | Contents |
|---|---|---|
| `tools/validate_web.py`, `tools/draft_reps.py` | yes | Pipeline code |
| `data/local/web/sources.csv` | no | Clip list (19 rows) |
| `data/local/web/raw/` | no | 41 screened downloads with yt-dlp `.info.json` |
| `data/local/web/clips/` | no | Cut, normalized 30 fps clips |
| `data/local/web/pose_cache/` | no | MediaPipe landmarks per clip |
| `data/local/web/labeling/`, `labels.csv`, `reps_draft.csv` | no | Blind sheets, reviewed labels, drafted bounds |
| `data/local/web/reps.csv` | no | Final 92 labeled reps |
| `results/web/` | no | Predictions and summary |

This card describes version 1.0.0 of the Zenodo record. Any change to labels or clips requires a new Zenodo version and an update here.

**Citation:** Kashyap, A. H., & Gurikar, A. S. (2026). *KineSquat squat reps: body-normalized pose landmarks and per-rep features from web and self-recorded video* (1.0.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25166739
