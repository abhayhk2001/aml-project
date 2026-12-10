# Tasks

## 0. Preflight (stop if any check fails)

- [ ] 0.1 Selection code present. Verify: `python -c "from src.train import build_cohort, fit_pipeline, predict_incorrect, select_current, select_proposed, select_history_only, tune_smoothed"` exits 0.
- [ ] 0.2 `04-train-lopo-selection` complete. Verify: `! grep -q '\[ \]' openspec/changes/04-train-lopo-selection/tasks.md`.
- [ ] 0.3 Capture lock exists and the final capture is closed. Verify: `test -f data/local/final/capture_lock.json` and `! grep -q '\[ \]' openspec/changes/02-capture-and-label-final-recordings/tasks.md`.
- [ ] 0.4 No freeze yet, or the freeze is intentionally being recreated. Verify: `test ! -d results/public/model`.
- [ ] 0.5 Test suite green. Verify: `python -m unittest discover -s tests` exits 0.
- [ ] 0.6 `src/evaluate.py` present, so the freeze hashes the scorer that `08` will run. Verify: `test -f src/evaluate.py` (from `06-evaluate-verify-and-score`). The pilot `sessions.csv` is not hashed: the pilot gate was waived on 2026-12-10 and no pilot manifest exists.

## 1. Provenance and refit

- [ ] 1.1 Implement `check_public_provenance()` for audit, features, QC, code hashes, package versions and the class floor. Verify: tests check that a tampered CSV and a stale audit each exit nonzero naming the path.
- [ ] 1.2 Implement the public-only refit of the three pipelines using the chosen settings. Verify: a test with synthetic public rows confirms no file under `data/derived/final/` or `results/final/` is opened (checked with a path-tracking wrapper).

## 2. Freeze artifacts

- [ ] 2.1 Build `bundle.pkl` with the pipelines and metadata, and `freeze.json` with the SHA-256 map, environment, UTC time and settings. Verify: the bundle loads, has exactly the three keys, and each frozen setting equals the selection output.
- [ ] 2.2 Write the staging directory with `cv.csv`, `bundle.pkl` and `freeze.json`, verify hashes and shapes, then rename. Verify: a simulated failure before rename leaves `results/public/model/` absent, and an existing directory is left byte-identical.

## 3. Entry point

- [ ] 3.1 Implement `run(args)` for `train` and wire it into `src/__main__.py` handler resolution (already declared). Verify: `python -m src train` on synthetic inputs exits 0 and the same command rerun exits nonzero without changes.
- [ ] 3.2 Run `python -m src train` on the real public data after the tests pass. Verify: `results/public/model/` contains the three artifacts and `freeze.json` lists every hashed path, and `openspec` change notes record the freeze time.
