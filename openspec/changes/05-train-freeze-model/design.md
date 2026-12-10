# Design

## Context

`04-train-lopo-selection` decides the configuration; `03-train-cohort-and-models` defines how each model is built. This change performs the one final public refit and writes the freeze. The freeze is the boundary between development (public data only) and the single final evaluation.

## Decisions

- **Refit on all five public people** using the selected features, sampler and summary. Store `current`, `history` and `history_only` pipelines under those keys in `bundle.pkl`.
- **Hash the whole frozen input set.** `freeze.json` maps `requirements.txt`, the seven `src/*.py` files (`__init__`, `__main__`, `data`, `pose`, `features`, `train`, `evaluate`), `results/public/file_audit.json`, the public `features.csv` and `qc.json`, the final `capture_lock.json`, and `cv.csv` and `bundle.pkl`. Keys are project-relative paths.
- **Verify before publishing.** Artifacts are written to a sibling temporary directory. Hashes and shapes are checked there, and only then is the directory renamed to `results/public/model/`, which must not exist.
- **Existing freeze is preserved.** If `results/public/model/` exists, the command exits without writing, so a second run cannot silently change the frozen model.
- **Blindness.** The command reads the lock file only to hash it. It never opens final `features.csv`, `qc.json`, `reps.csv` labels or any `results/final/` file.

## Risks

- `bundle.pkl` is a pickle. The scorer loads it only after the freeze hash check, and only from the team-controlled path.
- Changing any frozen input after the freeze invalidates the evaluation; a new freeze requires a new change, not an edit.
