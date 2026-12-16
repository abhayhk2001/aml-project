# KineSquat

**Does seeing the last three squats help a model judge the next one?** The result
was **inconclusive**. Adding history let four more good reps pass but caught four
fewer shallow squats.

Four participants performed 19 squats each in front of one phone at 35°.
All four frozen models could score **56 of 76 reps**. On those reps, the paired
difference in mean balanced accuracy was **+0.20 percentage points** (two-sided
p = 1.00).

| Metric | Single rep | Three-rep history |
| --- | ---: | ---: |
| Mean balanced accuracy | 84.82% | 85.02% |
| Good reps passed | 21/26 | 25/26 |
| Shallow reps caught | 10/14 | 6/14 |
| Inward-knee reps caught | 16/16 | 16/16 |

Balanced accuracy averages the rate of passing good reps and the rate of catching
faulty reps for each person. The mean gives each person equal weight. The last
three rows pool reps across people.

Only four people had nonzero differences. The study required at least six to
claim an improvement. The results also can't establish equivalence. Participants
performed instructed faults in a fixed order, so the model could learn the
sequence instead of adapting to the person. The team reviewed the labels without
a recorded independent second review.

## Explore the comparison

- **Watch** — Clone the repository with `demo/media/` and open `demo/index.html`
  locally in a browser. No Python or server is needed. GitHub shows the
  [HTML source](demo/index.html). Select **P02**, then play **rep 4** and **rep 5**.
  The single-rep model flags both. History passes both, missing a shallow squat
  on rep 4 and clearing a false alarm on rep 5.
- **Inspect** — Read the [capture protocol](docs/capture_protocol.md) and
  [web validation data card](docs/data_card_web_validation.md). The
  [published dataset](https://doi.org/10.5281/zenodo.25166739) covers 92 web reps
  and 19 reps from one consenting participant. On the web clips, the single-rep
  model scored 91 reps and the history model scored 43, so their scores describe
  different subsets.
- **Run** — The [offline tests](#tests) need only the [Python setup](#setup).
  With the [public training data](#public-data-rehab26-viewangles), run
  `check-public --view 35 --pose-source released`, `features --split public` and
  `train`. Pilot and final feature
  extraction require private files. The [bundled model](model/bundle.pkl) alone
  cannot reproduce the final evaluation, which requires the frozen run artifacts
  and locked private inputs.

## Experimental model

The [single-camera MotionBERT-Lite experiment](docs/motion_probe.md)
trains separate shallow and inward-knee classifiers and tests whether similarity
to the previous three movements helps. TabPFN is the backup option. The results
above describe the original frozen models.

## How it works

1. [Feature extraction](src/features.py) uses supplied rep boundaries and pose
   landmarks to measure each squat, including knee and hip flexion, torso tilt
   and knee spacing relative to ankle spacing.
2. [Training](src/train.py) selects logistic regression models by holding out one
   person at a time on REHAB26-ViewAngles. The history model adds a summary of
   three other reps and the signed and absolute differences from that summary.
   Training samples history without using rep order. At test time the model
   uses the three preceding reps.
3. [Evaluation](src/evaluate.py) compares frozen predictions on the same reps.
   The first three reps per person account for 12 warm-ups. Two more reps lack
   usable pose data, leaving six subsequent reps without complete history.
   **History only** tests how much the previous reps predict without the current
   movement. **Smoothed** tests whether simply blending the current single-rep
   probability with the previous three probabilities achieves the same gain.

All commands start in the project root unless a block changes directories.

## Published data

Our labeled squat reps are on Zenodo: [KineSquat squat reps](https://zenodo.org/records/25166739),
DOI [10.5281/zenodo.25166739](https://doi.org/10.5281/zenodo.25166739), CC BY 4.0.
It holds 92 reps from 16 public web clips (14 people) and 19 reps from one
self-recorded participant who agreed to publication. Each rep has its label, fault,
quality status and 18 features. Per-frame MediaPipe landmarks are normalized to the
ankle-midpoint origin and torso-length units. No video is included. The web clips
are listed by source URL and time window.

> Kashyap, A. H., & Gurikar, A. S. (2026). *KineSquat squat reps: body-normalized
> pose landmarks and per-rep features from web and self-recorded video* (1.0.0)
> [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25166739

How the web clips were found, downloaded, labeled and used is documented in the
[web validation data card](docs/data_card_web_validation.md).

## Setup

Requires Python 3.12. The pinned environment was resolved on macOS ARM64.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src --help
```

Check the install:

```sh
python -c "import mediapipe, numpy, cv2, sklearn, matplotlib"
python -m pip list | grep -i opencv   # must show only opencv-contrib-python 4.11.0.86
```

`requirements.txt` lists the five direct pins first, followed by the rest of the
resolved environment. Do not install another OpenCV package (`opencv-python`,
`opencv-python-headless`) alongside it. Plots use a headless Matplotlib backend.

`pip check` reports `mediapipe 0.10.20 is not supported on this platform` on
macOS ARM64. This is a false positive caused by the wheel's platform tag; the
package installs and imports correctly.

### FFmpeg (capture machine)

The capture machine needs FFmpeg and FFprobe built with libx264, used to check
frame timing and to normalize local videos to constant 30 fps.

```sh
brew install ffmpeg          # macOS; on Debian/Ubuntu: sudo apt install ffmpeg
ffprobe -version
ffmpeg -hide_banner -encoders | grep libx264
```

## Public data: REHAB26-ViewAngles

Download these files from the [Zenodo record 23018128](https://zenodo.org/records/23018128)
into `data/public/rehab26/`:

| File | Size | MD5 |
| --- | ---: | --- |
| `Segmentation.csv` | 83 KB | `3d1cf6b552f60ef03eb8f5db977c139f` |
| `Segmentation.txt` | 2 KB | `502475f709390d96b599da65fa45ffd3` |
| `Error_types.csv` | 1 KB | `2f89da48c2c26b4868a59deaa4fb3ed9` |
| `joint_names.txt` | 1 KB | `2d6999cedf3775d3e9dded2e87b8d035` |
| `jointSequences-mediapipe.zip` | 686 MB | `303ba8e1c236ee52dac7c0b8ac23789f` |
| `videos.zip` | 8.4 GB | `f21dc596f4ef84e21060a43a65c2f30b` |

`videos.zip` is required for both pose routes. The released route uses it only to
measure each selected stream's frame size, rotation and timing: `check-public`
extracts just the selected ex6 members into `data/public/rehab26/videos/ex6/`.
The re-extraction route uses the same files as its pose source.

```sh
mkdir -p data/public/rehab26
cd data/public/rehab26
for f in Segmentation.csv Segmentation.txt Error_types.csv joint_names.txt jointSequences-mediapipe.zip; do
  curl -fL -o "$f" "https://zenodo.org/records/23018128/files/$f?download=1"
done
# videos.zip is 8.4 GB; it is required for both pose routes.
curl -fL -o videos.zip "https://zenodo.org/records/23018128/files/videos.zip?download=1"
```

Verify the checksums. The values above were copied from the record; if in doubt,
compare against the MD5s shown on the record page.

```sh
cat > MD5SUMS <<'EOF'
3d1cf6b552f60ef03eb8f5db977c139f  Segmentation.csv
502475f709390d96b599da65fa45ffd3  Segmentation.txt
2f89da48c2c26b4868a59deaa4fb3ed9  Error_types.csv
2d6999cedf3775d3e9dded2e87b8d035  joint_names.txt
303ba8e1c236ee52dac7c0b8ac23789f  jointSequences-mediapipe.zip
f21dc596f4ef84e21060a43a65c2f30b  videos.zip
EOF
# macOS
while read -r sum f; do
  [ "$(md5 -q "$f")" = "$sum" ] && echo "OK       $f" || echo "MISMATCH $f"
done < MD5SUMS
# Linux
md5sum -c MD5SUMS
```

Every file must report `OK`. Re-download any mismatch. `check-public` checks
the hashes again before use.

**Deviation from the documented format.** The released 2D arrays hold normalized
x/y in [0, 1] image coordinates, not pixels as the record states, and missing
detections are all-zero rows, not NaN. The pipeline converts zero rows to NaN and
rescales each stream by its measured displayed width and height. The audit
records this deviation. A stream whose values fall outside the normalized range
is rejected rather than rescaled again.

The dataset is licensed CC BY-NC 4.0.

Return to the project root before running the CLI.

## Storage layout

`data/` and `results/` are ignored by git. Paths marked **private** must stay on
team-controlled storage and must never be committed, uploaded or shared outside
the team.

| Path | Contents | Access |
| --- | --- | --- |
| `data/public/rehab26/` | Official release metadata, pose archive, and `videos.zip` | Public source, not redistributed |
| `data/local/admin/` | Consent forms, participant key | **Private** |
| `data/local/pilot/` | `sessions.csv`, `reps.csv`, pilot videos, annotation material | **Private** |
| `data/local/final/` | `sessions.csv`, `reps.csv`, test videos, annotation material, `capture_lock.json` | **Private** |
| `data/derived/pilot/` | `features.csv`, `qc.json`, `landmark_check.png` | **Private** |
| `data/derived/public/` | `features.csv`, `qc.json` | Team |
| `data/derived/final/` | `features.csv`, `qc.json` | **Private** (capture staff only until freeze) |
| `results/public/` | `file_audit.json` | Team |
| `results/public/model/` | `cv.csv`, `freeze.json`, `bundle.pkl` | Team |
| `results/final/` | `predictions.csv`, `metrics.csv`, `coverage.csv`, `summary.json`, `person_deltas.png`, `transitions.png` | **Private** (per-person predictions); only approved aggregates go in the report |

Commands create these directories as needed. Publish only code, tests, this
README, `requirements.txt`, the capture protocol, public dataset references and
approved report aggregates. Show any participant example only with that
person's specific permission.

## Commands

Run the setup commands first, then the rest as their inputs become available.
The [capture protocol](docs/capture_protocol.md) documents the 35° camera angle,
labeling criteria, and required manifests for the final evaluation.

```sh
python -m unittest discover -s tests
python -m src features --split pilot
python -m src check-public --view 35 --pose-source released
python -m src features --split public
python -m src features --split final
python -m src features --split final --lock-capture
python -m src train
python -m src evaluate
```

| Command | What it does |
| --- | --- |
| `check-public --view DEG --pose-source {released,reextract}` | Validates the public release files and writes `results/public/file_audit.json` |
| `features --split {pilot,public,final}` | Builds per-rep features and QC under `data/derived/<split>/` |
| `features --split final --lock-capture` | Writes `data/local/final/capture_lock.json`, hashing the final manifests and videos (final split only) |
| `train` | Selects models by leave-one-person-out on public data and freezes them in `results/public/model/` |
| `evaluate` | Scores the locked test set once and writes `results/final/` |

Each command exits nonzero on failure and names the failing path or rep key.

## Tests

```sh
python -m unittest discover -s tests
```

Tests need no videos, no `data/` directory and no network.
