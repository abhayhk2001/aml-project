# Design

## Context

Phase 1 (`build-data-pose-features`) delivers manifest validation, the final-split preflight and the create-once capture lock. This change is the team procedure that fills those manifests. It adds no source code, so its verification is the existing validators plus documented evidence.

## Decisions

- **Process, not code.** Consent, scheduling, labeling and review are recorded in `data/local/admin/` and `docs/capture_protocol.md`. The validators in `src/data.py` and `src/features.py` are the automated gate.
- **Four participants, no reserves** (changed 2026-12-13 from eight plus two). Four is below the six that the decision rule needs, so the evaluation is descriptive and the outcome is inconclusive. The rule itself is unchanged. A void take is retaken by the same participant before the freeze.
- **Blocks of four.** `(A, shallow)`, `(B, shallow)`, `(A, inward)`, `(B, inward)` balance arm and first fault across the cohort.
- **Blind labeling.** Clips are shuffled with a seed and renamed opaque, so labelers cannot use session order, audio or instructions.
- **Lock after review, before any model.** The preflight counts observed classes only for the coverage check. No model is loaded and no comparison metric is published.

## Risks and fallbacks

- **Fewer than six people with both classes.** Report a descriptive self-recorded evaluation and do not request repeats because an observed label differs from the instruction (plan §5.4).
- **No independent labeler by the review cutoff.** Use the shuffled procedure with the available labeler and report the limitation.
- **Schedule.** Phase 2 was due Dec 7. Any unfinished participant is recorded as a documented unavailable rep, not silently dropped.
