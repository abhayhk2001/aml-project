# 05-train-freeze-model

Phase 3 part 3 (plan §6.2 steps 5–6, §2 `train`): the public-only refit, the frozen `bundle.pkl` and `freeze.json`, and atomic publication to `results/public/model/`.

- **Depends on:** `04-train-lopo-selection` only. Since 2026-12-10 the freeze is public-only and runs before final capture closes; the capture lock is checked at evaluation time (`06`, `08`).
- **Blocks:** `06-evaluate-verify-and-score` (real freeze), `08-run-frozen-evaluation`.
- **Owner:** pipeline lead.
- **Status:** complete. Frozen 2026-12-11T16:07:00Z (UTC); see `tasks.md` 3.2.
