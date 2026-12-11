# Design

## Context

`04-train-lopo-selection` decides the configuration; `03-train-cohort-and-models` defines how each model is built. This change performs the one final public refit and writes the freeze. The freeze is the boundary between development (public data only) and the single final evaluation.

## Decisions

- **Refit on all five public people** using the selected features, sampler and summary. Store `current`, `history` and `history_only` pipelines under those keys in `bundle.pkl`.
- **Hash the whole frozen input set.** `freeze.json` maps `requirements.txt`, the six training-side `src/*.py` files (`__init__`, `__main__`, `data`, `pose`, `features`, `train`), `results/public/file_audit.json`, the public `features.csv` and `qc.json`, and `cv.csv` and `bundle.pkl`. Keys are project-relative paths.
- **Verify before publishing.** Artifacts are written to a sibling temporary directory. Hashes and shapes are checked there, and only then is the directory renamed to `results/public/model/`, which must not exist.
- **Existing freeze is preserved.** If `results/public/model/` exists, the command exits without writing, so a second run cannot silently change the frozen model.
- **Freeze before capture (2026-12-10).** The freeze is public-only and may run before final capture closes. It neither reads nor hashes `capture_lock.json`. A freeze that predates the test set is a stronger blindness guarantee; the lock is verified independently at evaluation time by `06` (capture-lock rehash) and `08` (pre-run gate). `src/evaluate.py` is not in the freeze; it is pinned by the `07` input inventory in `summary.json`.
- **Blindness.** The command never opens `data/local/final/` or final `features.csv`, `qc.json`, `reps.csv` labels or any `results/final/` file.

## Risks

- `bundle.pkl` is a pickle. The scorer loads it only after the freeze hash check, and only from the team-controlled path.
- Changing any frozen input after the freeze invalidates the evaluation; a new freeze requires a new change, not an edit.
