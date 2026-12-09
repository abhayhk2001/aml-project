# Tasks

## 0. Preflight (stop if any check fails)

- [ ] 0.1 All implementation changes complete. Verify: `for c in 02-capture-and-label-final-recordings 05-train-freeze-model 06-evaluate-verify-and-score 07-evaluate-metrics-and-publish; do ! grep -q '\[ \]' openspec/changes/$c/tasks.md || echo "open: $c"; done` prints nothing. Note: archived changes are also complete.
- [ ] 0.2 Test suite green. Verify: `python -m unittest discover -s tests` exits 0.
- [ ] 0.3 Freeze present and verified. Verify: `test -f results/public/model/freeze.json && test -f results/public/model/bundle.pkl && test -f results/public/model/cv.csv`.
- [ ] 0.4 Capture lock matches. Verify: `python -m src features --split final --lock-capture` exits 0 with no change to the lock.
- [ ] 0.5 No final results yet. Verify: `test ! -d results/final`.

## 1. Run

- [ ] 1.1 Run `python -m src evaluate` once. Verify: exit code 0 and `results/final/` has all six files.
- [ ] 1.2 If the run fails before publication, fix the cause in its own change and repeat with identical frozen inputs. Verify: the failure note is recorded in this change's README with the date.

## 2. Verification

- [ ] 2.1 Recompute output and input hashes from disk and compare with `summary.json`. Verify: every hash matches.
- [ ] 2.2 Record the decision and unmet criteria exactly as produced. Verify: the decision line in `summary.json` is copied verbatim into the report notes.

## 3. Hand-off

- [ ] 3.1 Hand the verified tables and plots to `09-report-and-submission`, unchanged. Verify: report figure files are byte-identical to `results/final/` files.
- [ ] 3.2 Record any exploratory analysis under a labeled path. Verify: nothing under `results/final/` changed after 1.1.
