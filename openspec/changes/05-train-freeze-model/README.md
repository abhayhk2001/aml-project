# 05-train-freeze-model

Phase 3 part 3 (plan §6.2 steps 5–6, §2 `train`): the public-only refit, the frozen `bundle.pkl` and `freeze.json`, and atomic publication to `results/public/model/`.

- **Depends on:** `04-train-lopo-selection`, `02-capture-and-label-final-recordings` (capture lock exists), `06-evaluate-verify-and-score` code (`src/evaluate.py` is hashed into the freeze).
- **Blocks:** `06-evaluate-verify-and-score` (real freeze), `08-run-frozen-evaluation`.
- **Owner:** pipeline lead.
- **Status:** not started. Phase 3 was due Dec 8.
