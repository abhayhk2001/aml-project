# Proposal

## Why

KineSquat has a detailed implementation plan (`planning/kinesquat_implementation_plan.md`) but no source tree. The project is due Dec 13, 2026, and capture, public-data work and model code all depend on one reproducible environment, one command entry point and strict rules for where private data lives. Phase 0 (due Dec 4) must land first so Phase 1 adapters and the pilot can start.

## What Changes

- Create the `codebase/` project root with `.gitignore`, pinned `requirements.txt`, `README.md`, and the `src/` package.
- Add `python -m src` with four subcommands (`check-public`, `features`, `train`, `evaluate`) whose handlers are imported lazily, so `--help` works before later modules exist.
- Define the storage boundaries (`data/public`, `data/local`, `data/derived`, `results/`) and ignore all of them in git so videos, poses, manifests, consent and individual predictions never leave the team.
- Document setup, the public REHAB26 download with MD5 verification, and the command sequence in the README.
- Add a minimal test layout so `python -m unittest discover -s tests` runs offline.

Out of scope: data parsing, pose extraction, features, training, evaluation (Phases 1–4), and the capture protocol document.

## Capabilities

### New Capabilities
- `cli-entrypoint`: the `python -m src` command line, its four subcommands, lazy handler dispatch and failure exit behavior.
- `project-environment`: pinned Python environment, repository ignore rules, local storage layout and setup/submission documentation.

### Modified Capabilities
<!-- None: no specs exist yet. -->

## Impact

- New files under `codebase/`: `.gitignore`, `requirements.txt`, `README.md`, `src/__init__.py`, `src/__main__.py`, `tests/`.
- Dependencies: Python 3.12, `mediapipe==0.10.20`, `numpy==1.26.4`, `opencv-contrib-python==4.11.0.86`, `scikit-learn==1.6.1`, `matplotlib==3.10.0`; FFmpeg/FFprobe with libx264 installed on the capture machine.
- Team-run steps (not code): confirm roles and the course clearance record; download release files (and optionally the 8.4 GB `videos.zip`).
