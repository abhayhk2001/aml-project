# Design

## Context

`src/features.py` already provides `history_window(rows_by_key, key)`, `attach_history`, `read_verified_features(split)` and `FEATURE_COLUMNS`. The public split has 554 reps, 388 supervised targets and 223 with three predecessors (plan §4.1). Those counts precede pose checks. At the locked 35° view with released poses, 527 reps are pose-valid and the cohort after pose and history is 194 targets (100 correct, 94 incorrect; 47 shallow, 47 inward). The smallest person is Terka, with 16 per class. The smallest group has 4 pose-valid reps, so the order-blind draw (3 reps excluding the target) always has enough candidates. This change adds the training-side modules on top of those.

## Decisions

- **Public functions, one module.** `src/train.py` exports `build_cohort`, `history_vector`, `order_blind_draw`, `build_inputs` and `fit_pipeline`. Selection and freezing are separate changes and import these functions unchanged.
- **Cohort before filtering.** History is formed from physical rep indices `i-3..i-1`, and the target and each predecessor must have accepted pose. The predictor never reads historical labels or eligibility. A gap is never bridged.
- **Order-blind draw is train-only.** The per-target seed is the first eight bytes of SHA-256 of `441|source|person_id|recording_id|orientation_deg|camera_id|rep_index`, read as an unsigned big-endian integer. Drawn indices are sorted for diagnostics. Held-out and inference always use chronological history.
- **Fixed pipeline.** `SimpleImputer(strategy="median", keep_empty_features=True)`, then `StandardScaler`, then `LogisticRegression(penalty="l2", solver="lbfgs", max_iter=2000, random_state=441)`. Preprocessing is fitted on the training fold only.
- **Probability convention.** The semantic label is 1 for correct and 0 for incorrect. Read the class-0 column through `classes_` and predict incorrect when `p >= threshold`.

## Risks

- A convergence warning blocks the fit. It is diagnosed and not suppressed.
- Public classes per person might not match the floor after history. The cohort builder reports the count and does not silently drop people.
