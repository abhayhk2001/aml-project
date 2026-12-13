# Proposal

## Why

The self-recorded final set is the only data the frozen model is scored on. Phase 2 of `planning/kinesquat_implementation_plan.md` (§5) produces it, and Phase 3 binds it through `data/local/final/capture_lock.json`. Recording and labeling must follow the pilot-approved protocol exactly, or the single final evaluation cannot be interpreted. Phase 2 was scheduled for Dec 7 and is now past due, so the work is on the critical path.

## What Changes

- Consent and record four participants, with no reserves. The final evaluation is descriptive: the decision rule needs six paired people, so its outcome is inconclusive.
- Assign each recording an arm (A or B) and a fault order from a private per-participant script, in blocks of four.
- Segment each 19-rep take, then label clips blind (seeded shuffle, opaque filenames, no audio, no instruction or session position) with the locked rubric wording.
- Have a second labeler independently score four bounded reps per participant (seed 441) and resolve disagreements blind.
- Write `data/local/final/sessions.csv` and `reps.csv`, run `features --split final` as a model-free coverage preflight, then run `features --split final --lock-capture`.
- Record the locked rubric wording, any pilot-approved clarity edit and the reviewer limitation in `docs/capture_protocol.md`.

No source code changes. Observed labels, videos and derived final files stay on team-controlled storage.

## Capabilities

### New Capabilities
- `final-capture-protocol`: consent, scheduling, scripted sessions, blinded labeling, second-labeler review and the coverage and lock gate for the self-recorded test set.

### Modified Capabilities
None. Manifest validation and the lock command are specified by `build-data-pose-features` (`capture-manifests`, `capture-lock`) and are used unchanged.

## Impact

- Local, not committed: `data/local/admin/`, `data/local/final/`, `data/derived/final/`.
- Committed: `docs/capture_protocol.md`.
- Depends on: the locked angle from `build-data-pose-features` task 5.3 and the `features --split final [--lock-capture]` commands from its task 6.
