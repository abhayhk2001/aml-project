# project-environment Specification

## Purpose

Define the reproducible Python environment, version-control privacy rules, storage layout and setup documentation that keep KineSquat runs repeatable and private data off shared storage.

## Requirements

### Requirement: Reproducible pinned environment
The project SHALL provide a `requirements.txt` that pins the direct dependencies (`mediapipe==0.10.20`, `numpy==1.26.4`, `opencv-contrib-python==4.11.0.86`, `scikit-learn==1.6.1`, `matplotlib==3.10.0`) and the full resolved environment of the reference macOS ARM64 run, and SHALL install under Python 3.12.

#### Scenario: Fresh install
- **WHEN** a user creates a Python 3.12 virtual environment and runs `pip install -r requirements.txt`
- **THEN** installation succeeds and `mediapipe`, `numpy`, `cv2`, `sklearn` and `matplotlib` import at the pinned versions

#### Scenario: Single OpenCV distribution
- **WHEN** the installed packages are listed
- **THEN** exactly one OpenCV distribution is present

### Requirement: Private data never tracked
The project SHALL ignore `data/`, `results/`, `.venv/` and Python caches in version control, so videos, poses, manifests, consent records and individual predictions are not published.

#### Scenario: Data files are ignored
- **WHEN** files are created under `data/local/final/` or `results/final/`
- **THEN** `git status` does not list them

### Requirement: Documented storage layout
The README SHALL document the directories `data/public/rehab26/`, `data/local/admin/`, `data/local/{pilot,final}/`, `data/derived/{pilot,public,final}/`, `results/public/` and `results/final/`, and which are team-private.

#### Scenario: New teammate onboarding
- **WHEN** a teammate reads the README
- **THEN** they can identify where each input and output belongs and which paths must not be shared

### Requirement: Setup and public-data instructions
The README SHALL give the setup commands, the list of REHAB26-ViewAngles files to place under `data/public/rehab26/` with their MD5 verification step, and the run-command sequence from the plan.

#### Scenario: Checksum verification
- **WHEN** a user follows the README to verify a downloaded release file
- **THEN** the documented MD5 command reports whether it matches the DOI record

### Requirement: Offline test runner
The project SHALL run `python -m unittest discover -s tests` without videos or a network.

#### Scenario: Tests on a clean checkout
- **WHEN** the command is run with no `data/` directory present
- **THEN** it exits with status 0
