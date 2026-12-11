# Tasks

## 0. Preflight (stop if any check fails)

- [x] 0.1 Selection code present. Verify: `python -c "from src.train import build_cohort, fit_pipeline, predict_incorrect, select_current, select_proposed, select_history_only, tune_smoothed"` exits 0.
- [x] 0.2 `04-train-lopo-selection` complete. Verify: `! grep -q '\[ \]' openspec/changes/04-train-lopo-selection/tasks.md`.
- [x] 0.3 No freeze yet, or the freeze is intentionally being recreated. Verify: `test ! -d results/public/model`.
- [x] 0.4 Test suite green. Verify: `python -m unittest discover -s tests` exits 0.
- [x] 0.5 No final data is touched. Verify: the freeze does not require `data/local/final/capture_lock.json` or `src/evaluate.py` (decision 2026-12-10: freeze before capture; the lock is checked by `06`/`08`, and `evaluate.py` by the `07` input inventory).

## 1. Provenance and refit

- [x] 1.1 Implement `check_public_provenance()` for audit, features, QC, code hashes, package versions and the class floor. Verify: tests check that a tampered CSV and a stale audit each exit nonzero naming the path.
- [x] 1.2 Implement the public-only refit of the three pipelines using the chosen settings. Verify: a test with synthetic public rows confirms no file under `data/derived/final/` or `results/final/` is opened (checked with a path-tracking wrapper).

## 2. Freeze artifacts

- [x] 2.1 Build `bundle.pkl` with the pipelines and metadata, and `freeze.json` with the SHA-256 map, environment, UTC time and settings. Verify: the bundle loads, has exactly the three keys, and each frozen setting equals the selection output.
- [x] 2.2 Write the staging directory with `cv.csv`, `bundle.pkl` and `freeze.json`, verify hashes and shapes, then rename. Verify: a simulated failure before rename leaves `results/public/model/` absent, and an existing directory is left byte-identical.

## 3. Entry point

- [x] 3.1 Implement `run(args)` for `train` and wire it into `src/__main__.py` handler resolution (already declared). Verify: `python -m src train` on synthetic inputs exits 0 and the same command rerun exits nonzero without changes.
- [x] 3.2 Run `python -m src train` on the real public data after the tests pass. Verify: `results/public/model/` contains the three artifacts and `freeze.json` lists every hashed path, and `openspec` change notes record the freeze time.
  - Freeze recorded 2026-12-11T16:07:00Z (UTC): `results/public/model/{cv.csv,bundle.pkl,freeze.json}`; 12 hashed paths, all verified; rerun exits 1 with the directory unchanged. Frozen: current C=1 thr 0.35; history (order_blind, mean) C=100 thr 0.50; history_only (ordered, mean) C=100 thr 0.35; smoothing w=1 thr 0.35; no phase features; 35°, released poses.
