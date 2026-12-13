# Handoff: website, web-scraped data and next tests

Date: 2026-12-13. This covers three things: the local demo website, the web-scraped validation zip and the next tests. It also lists what has been published.
State at hand-off: `python -m unittest discover -s tests` passes (214 tests, OK).

## 0. Already published (do not re-upload)

The web-scraped reps and the self-recorded take are public on Zenodo as derived data only:
[KineSquat squat reps](https://zenodo.org/records/25166739), DOI [10.5281/zenodo.25166739](https://doi.org/10.5281/zenodo.25166739), CC BY 4.0.

- The record contains `reps.csv` (labels, faults, quality status and 18 features per rep), `clips.csv` (source URL, cut window, view angle) and per-frame landmarks normalized to an ankle-midpoint origin and torso-length units. **No video is included.**
- Zenodo files cannot be changed after publication. For a correction, use **New version** on the record. The build script and the uploaded package are in the project folder outside this repo, under `zenodo_release/` (`build_release.py`, `KineLift_squat_reps_v1.zip`).
- Use the plain record URL or the DOI in the report. Do not share any `?token=` link.

## 1. Website (local demo page)

The page shows the final test run: the four test videos, each labelled with its file name, and their results. The four videos (about 133 MB) are committed in `demo/media/`. The older pilot/trial videos are still committed there but the page no longer shows them.

| File | What it is |
|---|---|
| `demo/index.html` | The built page. Open it directly in a browser, or serve it with `python -m http.server -d demo 8000` and go to `http://localhost:8000` |
| `demo/media/` | Copies of the videos (`*.norm.mp4`) |
| `demo/template.html` | Page template |
| `demo/make_demo.py` | Rebuilds `index.html` and `media/` |

Rebuild it from the codebase root:

```sh
.venv/bin/python demo/make_demo.py
```

The script reads `results/final/`, `data/derived/final/features.csv` and `data/local/final/`, plus `results/web/summary.json` if present. It does not re-score anything: probabilities come from `results/final/predictions.csv`. It writes only inside `demo/`.

Rules:
- Add no other person's video without that person's consent to public release.
- The page shows only aggregate web-validation numbers. Keep it that way: no per-clip web predictions and no web video.

## 2. Web-scraped validation zip

The file is `kinesquat_web_validation.zip` (46 MB), in the project folder outside this repo. Share it on team storage only, and **never commit or redistribute it**, because the clips are third-party YouTube content.

The zip contains the 19 cut clips plus orphans, pose caches, `sources.csv`, `reps.csv` (92 labeled reps), `tools/validate_web.py`, `tools/draft_reps.py`, the reference results and `SHA256SUMS`. Its `README.txt` has the full list.

To reproduce the external validation:

```sh
# from the codebase root (tools/ is already in git)
unzip ../kinesquat_web_validation.zip -d /tmp/kv
cp -R /tmp/kv/kinelift_web_validation/data/local/web data/local/
.venv/bin/python tools/validate_web.py score    # uses results/public/model/, then model/
.venv/bin/python -c "import json,sys; a,b=(json.load(open(p)) for p in sys.argv[1:]); a.pop('model_dir'); b.pop('model_dir'); print('match' if a==b else 'DIFFERENT')" results/web/summary.json /tmp/kv/kinelift_web_validation/results_web_reference/summary.json
```

Expected result with `model/bundle.pkl`: 92 reps from 16 clips and 14 people, 91 with status `ok`.

| Model | Scored | Balanced accuracy | Recall (incorrect) |
|---|---|---|---|
| current | 91 | 0.601 | 0.219 |
| history | 43 | 0.406 | 0.000 |
| history_only | 43 | 0.594 | 1.000 |
| smoothed | 43 | 0.575 | 0.182 |

This is an **external check, not the test set**. Nothing was tuned on it. Report it separately from the final evaluation. `validate_web.py fetch` re-downloads the clips with `yt-dlp` and `ffmpeg`. It is only needed if the clips are lost, and a re-download can differ from the original.

## 3. Next tests (final evaluation)

The full checklist is in `docs/handoff_test_run.md`. In short:

1. **Capture** at the locked 35° view, following `docs/capture_protocol.md`. Participants keep an upright torso, and the framing must keep both knees and ankles visible. Get written consent first. Fill in the protocol's `PENDING` fields at the first session, including the pilot volunteer's final participant ID.
2. **Check the first session before recording more.** Run `python -m src features --split final` and check pose validity. If the pilot failures repeat (far leg hidden, shallow-rep bottom missed), fix the framing and continue.
3. **Label** the observed label, fault and annotation status in `data/local/final/reps.csv`.
4. **Lock** the capture with `python -m src features --split final --lock-capture`. This writes `data/local/final/capture_lock.json`.
5. **Evaluate once** with `python -m src evaluate`. Results go to `results/final/`. Running it again after any change counts as a new analysis.

**Blockers to clear before step 5** (details in `2026-12-11_DRIFT_REPORT.md`):
- `results/public/model/` (`cv.csv`, `freeze.json`, `bundle.pkl`) is **not in this checkout**, and `evaluate` requires it. Copy the exact freeze directory from the machine that froze the model, or re-freeze with `python -m src train` in the pinned environment.
- The committed `model/bundle.pkl` was pickled with scikit-learn **1.4.2**, but `requirements.txt` pins **1.6.1**. Use the pinned environment, and do not swap `model/bundle.pkl` in for the freeze.
- `data/local/final/` does not exist yet. No final data has been captured.

## Do not

- Do not commit anything under `data/`, or `results/`, or the scraped zip.
- Do not edit `src/`, `requirements.txt` or `docs/capture_protocol.md` between freezing and evaluating, because `evaluate` checks their hashes.
- Do not change the bottom (q) definition or the visibility rules. This is a project-lead decision from 2026-12-10.
