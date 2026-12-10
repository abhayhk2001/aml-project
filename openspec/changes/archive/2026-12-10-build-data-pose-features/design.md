# Design

## Context

Phase 0 provides `src/__main__.py`, which lazily dispatches `check-public` to `src.data.check_public(args)` and `features` to `src.features.run(args)`. It also provides `src.ValidationError`, which `main()` turns into a nonzero exit. This change fills those handlers. See proposal.md for motivation.

The downloaded release differs from what is documented:
- `video_id` is `ex6_<person>`: one long recording per person that covers all 11 orientations. Groups are `(video_id, orientation)`, 55 in total, and repetition numbers restart per orientation.
- The 15 squat `_2d.npy` arrays are float64 `(frames, 33, 4)` but hold normalized x/y (observed range about −0.22 to 1.28). Missing detections are all-zero rows, with 0–284 per stream.
- The three cameras of one person have slightly different frame counts (for example 17378, 17339 and 17354). The record notes that trailing frames can lack rows, so annotation bounds can fall past the array end.
- Neither the record nor `Segmentation.txt` gives the video resolution.

The plan (§4) governs where this design is silent.

## Goals / Non-Goals

**Goals:** one landmark representation (pixel x/y, NaN for missing) for every source. One feature and history implementation for every split. Every artifact verifiable by hash. Everything testable on synthetic arrays.

**Non-Goals:** model code, final scoring, a download script, GUI annotation tooling, parallel extraction.

## Decisions

### Module split
- `data.py`: release constants (MD5s and joint names), annotation parsing, the eligibility rule, camera selection, manifest validation, `check_public`, and shared hashing and atomic-write helpers.
- `pose.py`: the released-array adapter, the FFprobe probe, the MediaPipe video extractor and the overlay drawing.
- `features.py`: the frame validity rule, the feature math, the status, the history lookup, the CSV/QC writer and reader, the pilot gate, the capture lock and `run`.

Hashing and atomic-write helpers live in `data.py` and are reused by `features.py`, which avoids a fourth module. Phase 3 imports the reader and the history lookup from `features.py`.

### Rescaling the released poses (team decision)
The released route needs true pixel aspect, because the angle and 1-px rules assume isotropic pixels. The alternatives were:
- treat the release as a format failure and re-extract every stream;
- work in normalized units with a configured aspect ratio.

The team chose to rescale each released stream by its own measured `(width, height)`.

- Dimensions come from FFprobe on the selected ex6 members extracted from the MD5-verified `videos.zip` into `data/public/rehab26/videos/ex6/`. Only the selected streams (at most 15) are extracted. The width and height used are those after display rotation is applied, since MediaPipe saw the displayed frame.
- `check-public` records the dimensions, rotation and frame count per stream in `file_audit.json`. The public feature run reads the dimensions only from the audit, so the audit hash binds them.
- The adapter rejects released arrays whose x/y fall outside about [−0.5, 1.5], so a future pixel-unit release fails loudly instead of being rescaled twice.
- Because the source videos are present, `check-public` also renders one public overlay per selected camera on a mid-rep frame. It writes them to `data/derived/public/overlay_<stream>.png` (team-local, not `results/`) as a check on the rescaling. This partly closes the "overlays unverified" limitation.
- Alternative for dimensions: an HTTP-range read of the zip central directory to fetch only the needed members. This was rejected because it adds network code to the pipeline. The full download is needed by the fallback route anyway.

### Missing-detection encoding
All-zero rows become NaN in the adapter. Because the zero visibility already fails the ≥0.5 rule, this changes no status, but it keeps the "missing" meaning explicit and lets QC count missing frames separately from rejected ones.

### Out-of-source bounds
If `last_frame >= len(array)`, the rep gets `frame_bounds_outside_source` and its row is kept. A trailing gap invalidates only the reps it touches.

### Feature math
Features are vectorised in NumPy per rep over the frames in its span. All eight joints are gathered into an `(n, 8, 2)` array, the validity mask is computed once, and every summary uses the mask. Bottom detection uses `argmin` on the masked q, which returns the earliest frame on ties. Phase means use valid frames strictly before and strictly after the bottom.

### History lookup
`history_window(rows_by_key, key) -> tuple[key, key, key] | None` is a pure function over a dict keyed by `(source, person, recording, orientation, camera, rep_index)`. QC uses it now. Train and evaluate import it later, which satisfies "one lookup" by construction.

### Artifact writing
`atomic_publish(pairs)` writes every file to `<dir>/.tmp-<name>-<pid>` on the same filesystem. It then calls `os.replace` in the order given: CSV first, `qc.json` last. Readers recompute the CSV SHA-256 and compare it with `qc.json`. The capture lock instead uses `os.link(tmp, final)`. This fails if the target exists, which gives "publish only if absent" without a race.

### CSV encoding
The CSV uses the stdlib `csv` module with explicit column order and `lineterminator="\n"`. Floats are written with `repr` for exact round trips, and None is written as an empty string. Integers stay integers. The reader converts by column type, so the round-trip test compares typed rows.

### Local video
The FFprobe check reads `avg_frame_rate`, `r_frame_rate`, the rotation side data, and the per-frame `pts_time` for constant 1/30 spacing. Failures raise and do not normalize automatically: normalization happens before annotation, so the frame indices in `reps.csv` must refer to the normalized file. The message gives the exact FFmpeg command. Decoding is sequential with `cv2.VideoCapture`. The decoder frame count is checked against the last annotated rep end.

### Pilot overlay
The overlay uses Matplotlib with the `Agg` backend, a 3×3 grid (category × first, bottom and last valid frames), and frames re-decoded by index. Phase 0 already pins one headless-capable OpenCV.

### Tests
Tests use synthetic fixtures only: tiny CSVs written to a `tempfile` directory, NumPy arrays built from a parametric stick figure (standing to squat to standing), and a fake MediaPipe and FFprobe injected through module-level function references. No test opens a real video or the release zip.

## Risks / Trade-offs

- [The measured dimensions may not be the ones MediaPipe used, for example if a rotation was applied differently] → Render public overlays on the extracted frames and require a visual pass before `features --split public`. A mismatch then triggers the documented re-extraction fallback.
- [`videos.zip` adds 8.4 GB and download time on Dec 9] → Start the download now, in parallel with coding. The code paths are testable without it.
- [Released arrays from different cameras have different lengths, so trailing reps may be lost] → Out-of-source reps are counted per person in QC, and the cohort floor reveals any material loss.
- [Pixel thresholds (1 px, 0.05·T) behave differently across resolutions] → The thresholds are relative to T except the 1-px guards, which only reject degenerate frames.
- [Schedule: Phase 1 was due Dec 4] → Order the tasks so the public route (needed by Phase 3 training) and the pilot gate (needed by capture) can land independently.

## Open Questions

- Whether any selected public stream carries rotation metadata. The answer only changes which width and height pair the audit records, not the approach.
