# Design

## Context

Phase 4 scores the frozen models once. This change covers everything up to the per-rep prediction table. It deliberately builds and tests this path on synthetic final data before the real freeze exists, so the scorer can be checked in advance.

## Decisions

- **Verify, then load.** `verify_provenance` recomputes every hash in `freeze.json` and the capture lock, and checks the recorded environment. Only after it passes is `bundle.pkl` opened. `pickle` on an unverified file is never run.
- **Two sources, validated separately.** Released public poses and video-extracted final poses have different sources by design. Extractor settings must match only where both sides use shared video extraction (the re-extraction fallback).
- **Score set is blind to labels.** It is determined from pose and history alone. Labels decide only the comparison set, which is a subset.
- **Fallback is not a score.** An accepted current vector outside the score set gets `current` only and `fallback=1`. Fallback rows are excluded from every comparison metric.
- **Unavailable is blank.** An unavailable current vector gets blank scores and `unscorable`.
- **Reuse the existing lookup.** Histories come from `history_window` in `src/features.py`. No second implementation.

## Risks

- Pickle loading is the one unsafe operation. The hash check must precede it, and the test suite covers a tampered bundle.
- Warm-up reps 1–3 are reported separately so they do not inflate scoring coverage.
