## 1. Environment and repository hygiene

- [x] 1.1 Create `.gitignore` ignoring `data/`, `results/`, `.venv/`, `__pycache__/`. Verify: in a git repo, a dummy `data/local/final/x.mp4` and `results/final/y.csv` do not appear in `git status`.
- [x] 1.2 Create a Python 3.12 venv (`python3.12 -m venv .venv`) and install the five pinned direct dependencies. Verify: `python -c "import mediapipe, numpy, cv2, sklearn, matplotlib"` succeeds and `pip list` shows the pinned versions and exactly one OpenCV distribution.
- [x] 1.3 Write `requirements.txt` with direct pins first, followed by the full resolved `pip freeze` for the macOS ARM64 run. Verify: a fresh venv installs from it without errors.

## 2. CLI entry point

- [x] 2.1 Create `src/__init__.py` and `src/__main__.py` with an `argparse` parser containing `check-public` (`--view`, `--pose-source released|reextract`), `features` (`--split pilot|public|final`, `--lock-capture`), `train`, `evaluate`. Verify: `python -m src --help` and each `<cmd> --help` exit 0.
- [x] 2.2 Implement lazy dispatch to `data.check_public`, `features.run`, `train.run`, `evaluate.run`, with `--lock-capture` rejected unless `--split final`, and a `main()` that prints errors (including the failing path or rep key) to stderr and returns nonzero. Verify: `features --split public --lock-capture` exits nonzero; invoking a subcommand whose module is missing exits nonzero naming the module.
- [x] 2.3 Add `tests/test_cli.py` covering help success, argument validation, missing-module failure and error exit codes, using no videos or network. Verify: `python -m unittest discover -s tests` passes on a checkout with no `data/` directory.

## 3. Documentation

- [x] 3.1 Write `README.md` with setup commands, storage layout table (marking team-private paths), the REHAB26 files to download with `md5` verification steps, FFmpeg/FFprobe (libx264) install note, and the run-command sequence from the plan. Verify: a teammate follows it from a clean machine through `python -m src --help`.

## 4. Team-run steps (no code, listed so they are not lost)

- [x] 4.1 Project lead confirms Gradescope submission status and the course clearance for the topic pivot, saves the record under `data/local/admin/`, and assigns capture, pipeline and report owners. Verify: record file exists; owners written down.
- [x] 4.2 Download `Segmentation.csv`, `Segmentation.txt`, `Error_types.csv`, `joint_names.txt`, `jointSequences-mediapipe.zip` from Zenodo record 23018128 into `data/public/rehab26/` and verify MD5s against the record. Optionally fetch `videos.zip` (8.4 GB) as fallback. Verify: all MD5s match.
- [x] 4.3 Capture lead books volunteers (target 8, two reserves). Verify: schedule exists.
