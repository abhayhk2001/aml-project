# Tasks

## 0. Preflight (stop if any check fails)

- [ ] 0.1 Cohort and input builders present. Verify: `python -c "from src.train import build_cohort, history_vector, order_blind_draw, build_inputs, fit_pipeline, predict_incorrect"` exits 0.
- [ ] 0.2 `03-train-cohort-and-models` complete. Verify: `openspec list` shows it with 4/4 tasks, or `! grep -q '\[ \]' openspec/changes/03-train-cohort-and-models/tasks.md`.
- [ ] 0.3 Public cohort floor passed. Verify: `python -m src features --split public` exits 0 and the QC floor reports pass for all five people.
- [ ] 0.4 Test suite green. Verify: `python -m unittest discover -s tests` exits 0.

## 1. Folds and scoring

- [ ] 1.1 Implement `lopo_folds(cohort)` with five held-out people and deterministic ordering. Verify: a synthetic cohort gives five folds, each held-out person's rows are absent from training, and a person-order shuffle gives identical output.
- [ ] 1.2 Implement `person_mean_balanced_accuracy(scores)` with `1e-12` comparisons. Verify: a hand-computed two-person example matches exactly, and a one-class person raises the cohort-floor error.

## 2. Selection stages

- [ ] 2.1 Implement `select_current(cohort)` over the grid with the stated tie rules. Verify: a tie fixture picks the threshold nearest 0.50, then no phase, then smaller `C`, then the lower threshold.
- [ ] 2.2 Implement `select_proposed(cohort, current_config)` over the eight combinations with the transition tie-break. Verify: a fixture where two combinations tie on accuracy picks the one with more transition hits.
- [ ] 2.3 Implement `select_history_only(cohort, summary)`. Verify: the output summary equals the proposed model's summary in a fixture.
- [ ] 2.4 Implement `tune_smoothed(folds)` over `w` and threshold. Verify: a fixture where `w = 1` ties picks `w = 1`.

## 3. Diagnostics and output

- [ ] 3.1 Implement the phase ablation and pooled transition hits using raw previous labels. Verify: an ineligible previous rep is counted in the transition, and the selected model is unchanged when the ablation disagrees.
- [ ] 3.2 Write `cv.csv` rows with the specified columns and blanks. Verify: the header matches the spec order, one row per candidate and person, and inapplicable cells are blank.
- [ ] 3.3 Write the result to a staging path only; do not publish to `results/public/model/`. Verify: the staging file exists, and `test ! -d results/public/model` before `05-train-freeze-model` runs.
