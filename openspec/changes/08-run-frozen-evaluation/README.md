# 08-run-frozen-evaluation

Phase 4 run (plan §7): one gated run of `evaluate` on the frozen inputs, post-run verification, and hand-off of the verified outputs.

- **Depends on:** `05-train-freeze-model`, `02-capture-and-label-final-recordings`, `07-evaluate-metrics-and-publish`.
- **Blocks:** `09-report-and-submission` (numbers).
- **Owner:** pipeline lead runs; a second team member verifies hashes.
- **Status:** not started. Run once, on the frozen inputs only.
