# Handoff: running the offline tests and the final evaluation

Audience: the team member who holds the frozen model and will run the test set.
Scope: setup, the checks `evaluate` performs, and what must match this machine.

## Status

- **Offline unit tests:** ready. They need no data, no videos and no network.
- **Final evaluation (`python -m src evaluate`):** not ready to run yet. It needs the locked test set, the frozen model, and a matching environment and commit, as listed below.
- **Angle:** 35°, locked by project-lead decision on 2026-12-10 without a passing pilot gate. See "Gate deviation" in `docs/capture_protocol.md`. Report this with any results.

## 1. Use the exact commit

- Clone the repository and check out the commit the model was frozen with.
- Commit or otherwise record the current `docs/capture_protocol.md` edits before handing off, or the hashes will not match.
- Do not edit anything under `src/`, `requirements.txt` or `docs/` before the final run. Any change to those files changes the hashes checked by `evaluate`.

## 2. Create the environment

Requires Python 3.12. The pinned environment was resolved on macOS ARM64.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src --help
python -c "import mediapipe, numpy, cv2, sklearn, matplotlib"
python -m pip list | grep -i opencv   # must show only opencv-contrib-python 4.11.0.86
```

- Do not install `opencv-python` or `opencv-python-headless` alongside the pinned OpenCV.
- On macOS ARM64, `pip check` reports `mediapipe 0.10.20 is not supported on this platform`. This is a false positive.
- On any other platform, the `evaluate` package check may fail if the packages resolve differently. Report the first differing package rather than changing versions.

## 3. Run the offline tests

```sh
python -m unittest discover -s tests
```

Expected: `Ran 214 tests`, then `OK`. This confirms the code and environment, and needs no data.

## 4. Place the private files

These are gitignored and must come from team-controlled storage. Do not send them by email or chat.

| Path | Needed for |
| --- | --- |
| `data/public/rehab26/` (release metadata, pose archive, `videos.zip`) | Public audit and public features |
| `results/public/file_audit.json` | Public audit (hash-checked) |
| `data/derived/public/features.csv`, `qc.json` | Public features (hash-checked) |
| `results/public/model/` (`cv.csv`, `freeze.json`, `bundle.pkl`) | The frozen model |
| `data/local/pilot/sessions.csv` | Pilot manifest (hash-checked) |
| `data/local/final/` (`sessions.csv`, `reps.csv`, test videos, `capture_lock.json`) | The locked test set |
| `data/derived/final/features.csv`, `qc.json` | Final features (hash-checked) |

Use the exact files. Do not re-export, re-encode or re-normalize any video.

## 5. What `evaluate` checks before it runs

It stops and names the first failing file or item if any of these do not match:

1. **Code and inputs:** SHA-256 of every file listed in `freeze.json`.
2. **Python version:** must equal the version recorded in `freeze.json`.
3. **Installed packages:** must equal the package list recorded in `freeze.json`.
4. **Capture lock:** every listed file in `capture_lock.json` must exist and match.
5. **Final QC:** `data/derived/final/qc.json` must match the current inputs.

If a check fails, do not patch the file to pass. Report the path and the mismatch. A mismatch usually means the wrong commit, environment or copy of the data.

## 6. Run the final evaluation once

```sh
python -m src evaluate
```

- Run it once on the locked test set. Running it again after any change is a new analysis and must be reported as one.
- Results are written to `results/final/`. Per-person predictions stay private; only approved aggregates go in the report.
- Do not commit anything under `data/` or `results/`.

## Privacy

- `data/local/`, `data/derived/final/` and `results/final/` are private. Do not share them outside the team.
- Only code, tests, this checklist, `requirements.txt`, the capture protocol and approved aggregates belong in the repository.
- `bundle.pkl` is a Python pickle. Load it only from the team's own copy, through `evaluate`, after the hash checks pass.

## Open items

- Task 5.3 in `build-data-pose-features` (pilot gate) is open because the gate did not pass.
- Task 0.1 in `02-capture-and-label-final-recordings` depends on the same gate and is unchecked.
- Record the final session's observed labels and annotation status in `reps.csv` before running `features --split final`.
