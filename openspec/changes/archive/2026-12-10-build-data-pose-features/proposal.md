# Proposal

## Why

Phase 0 delivered the environment and the `python -m src` entry point, but `check-public` and `features` have no handlers. Phase 1 of `planning/kinesquat_implementation_plan.md` (§4) must prove the data path before participant capture: the public audit, the pose adapters, the per-rep feature contract and the pilot gate that fixes the camera angle. Capture (Phase 2) and training (Phase 3) both consume `features.csv` and `qc.json`. Until these exist, neither phase can start.

Inspecting the downloaded release found one contradiction with the plan. The plan and the Zenodo record say the released 2D arrays hold pixel coordinates. All 15 squat arrays actually hold normalized [0,1] image coordinates. The record does not state the video resolution, and missing detections are stored as all-zero rows (up to 284 frames per stream), not NaN. The team chose to keep the released route and rescale each stream by its measured video width and height. The team will record this deviation from the documented format.

The annotation-only counts in §4.1 reproduce exactly from the downloaded `Segmentation.csv`: 554 reps, 388 supervised targets, 223 with three predecessors and 56 under the strict rule.

## What Changes

- Implement `check-public --view DEG --pose-source {released,reextract}`. It verifies release MD5s, parses and validates squat annotations, applies the supervised-target rule, selects one camera per orientation, measures selected video dimensions, asserts the expected audit counts and writes `results/public/file_audit.json`.
- Add the public pose adapter. It loads each released array safely, checks its structure, converts all-zero rows to missing frames and rescales normalized x/y to pixels. Add the shared MediaPipe 0.10.20 video extractor used by pilot, final and the re-extraction fallback, with FFprobe frame-rate and orientation checks.
- Validate local `sessions.csv` and `reps.csv` manifests (keys, joins, bounds, label/status combinations, 19-rep schedule, arm and fault alternation, in-split video paths).
- Compute the 18 per-rep features and the per-rep quality status. Implement the shared ordered-history lookup. Write `features.csv` and `qc.json` atomically with full input and code provenance.
- Add the pilot gate. Count pose-valid targets and per-category examples, then render `landmark_check.png` for manual review.
- Implement `features --split final --lock-capture`, which writes the create-once `capture_lock.json` hash map. (Phase 2 adds no code, so the lock must exist before capture ends.)
- Add `docs/capture_protocol.md` for recording the pilot decision, angle, framing, rubric wording and normalization.
- Tests for all of the above on synthetic fixtures, with no videos or network.

Out of scope: model fitting, selection and freezing (Phase 3), final scoring (Phase 4), automated rep segmentation, REHAB24-6 modelling.

## Capabilities

### New Capabilities
- `public-data-audit`: Validates the REHAB26 release, its annotation rules and camera choice for the selected angle, and the audit artifact that later stages trust.
- `pose-landmarks`: Turns the released arrays or local video into per-frame pixel landmarks with explicit missing frames. Covers video timing and orientation checks.
- `capture-manifests`: Schema and validation rules for the local pilot and final `sessions.csv` and `reps.csv`.
- `rep-features`: Per-rep geometry features, quality status, the shared chronological history lookup, and the `features.csv`/`qc.json` artifacts with provenance.
- `pilot-gate`: The pilot acceptance checks and overlay panel that fix the capture angle.
- `capture-lock`: The create-once hash manifest that binds the final recordings and labels before model freeze.

### Modified Capabilities
<!-- None. cli-entrypoint already defines the arguments and failure reporting these handlers plug into. -->

## Impact

- New code: `src/data.py`, `src/pose.py`, `src/features.py`. New tests: `tests/test_data.py`, `tests/test_features.py`. New doc: `docs/capture_protocol.md`.
- New outputs: `results/public/file_audit.json`, `data/derived/{pilot,public,final}/{features.csv,qc.json}`, `data/derived/pilot/landmark_check.png`, `data/local/final/capture_lock.json`.
- Data: the released route now also needs `videos.zip` (8.4 GB, MD5 `f21dc596f4ef84e21060a43a65c2f30b`), extracted only for the selected ex6 streams, to measure frame dimensions. The same files also allow a public overlay spot check.
- Tools: FFprobe for video dimension and timing checks; FFmpeg only for local normalization.
- Schedule: the plan dated Phase 1 to Dec 4. It is now Dec 9, so the pilot gate and the public route are on the critical path for capture and freeze.
