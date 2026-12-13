# KineSquat roadmap

Shared order of work for the remaining phases of `../planning/kinesquat_implementation_plan.md`. Each row is one OpenSpec change. Update status in the change's own `README.md`, not in chat.

| # | Change | Phase | Depends on | Blocks | Suggested owner |
|---|---|---|---|---|---|
| 1 | `build-data-pose-features` (active) | 1 | none | all below | pipeline lead; tasks 5.3 and 7.2 are team steps |
| 2 | `02-capture-and-label-final-recordings` | 2 | #1 tasks 5.3, 7.2 (done) | #8 | capture lead |
| 3 | `03-train-cohort-and-models` | 3 | #1 tasks 1–4 | #4, #5 | pipeline lead |
| 4 | `04-train-lopo-selection` | 3 | #3 | #5 | pipeline lead |
| 5 | `05-train-freeze-model` | 3 | #4 (public-only freeze; capture lock checked at #6/#8) | #6, #7 | pipeline lead |
| 6 | `06-evaluate-verify-and-score` | 4 | #3 code, #5 format spec | #7 | pipeline lead |
| 7 | `07-evaluate-metrics-and-publish` | 4 | #6 | #8 | pipeline lead |
| 8 | `08-run-frozen-evaluation` | 4 | #5, #6, #7, #2 | #9 | pipeline lead runs, another member verifies |
| 9 | `09-report-and-submission` | 5 | #8 for results; method sections earlier | none | report lead, another member checks links |

## Dependency graph

```
#1 ──► #2 (capture) ──────────────┐
  │                               ▼
  └► #3 ──► #4 ──► #5 (freeze) ──► #8 (run) ──► #9 (report)
             │        ▲              ▲
             └► #6 ───┼──► #7 ──────┘
   (#6 uses #3 code and the #5 spec, not #5 code)
```

## Suggested split

- **Collaborator A (modelling):** #3 → #4 → #5.
- **Collaborator B (capture and scoring):** #2 in parallel with A, then #6 → #7 once #3 is done.
- **Both:** #8 (one person runs, the other verifies), then #9.

## Deviation from the implementation plan

The plan lists change #6 as needing the freeze format "from #4". This change set treats it as needing the **#5 spec** (`openspec/changes/05-train-freeze-model/specs/model-freeze/spec.md`) and the **#3 code**. The formats are fixed in the spec, so the scorer can be built and tested on synthetic data while the real freeze is still pending. The real freeze is still required before #8. This keeps the two collaborators parallel.

## Decisions of 2026-12-10

- Angle locked at 35° without a passing pilot gate; the first final session is the pose check (`02` task 2.0). Public route rebuilt at 35°.
- The pilot volunteer is a final participant; disclosed in the report.
- The freeze (#5) is public-only and no longer waits for the capture lock or `src/evaluate.py`. The lock is verified by #6 and #8, and `evaluate.py` by the #7 input inventory. #2 now blocks only #8.

## Schedule note

The plan dates were Dec 4 (Phase 1), Dec 7 (Phase 2), Dec 8 (Phase 3), Dec 9 (Phase 4) and Dec 13 (submission). As of Dec 9, Phase 1's team steps (#1 tasks 5.3, 7.2) are open. Phase 2 and Phase 3 are not started, so the scope decision in plan §1 applies if the capture lock is not ready in time.
