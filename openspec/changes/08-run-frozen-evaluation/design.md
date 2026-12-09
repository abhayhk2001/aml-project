# Design

## Context

Phase 4 is a one-shot step. The code it depends on is already tested by earlier changes; this change governs the moment of running it. The main risk is running twice, or running on partial inputs, and then reporting whichever result looked better.

## Decisions

- **One run, no tuning.** The command has no options that change analysis. If it fails validation, the failure is fixed in code under its own change and then re-run against the same frozen analysis, per plan §7.1.
- **Gate before run.** Each gate is a command with a recorded result, not a judgement.
- **Post-run verification is independent.** The verifier recomputes the output hashes and the input inventory from disk, not from `summary.json` alone.
- **Exploratory analysis is labeled.** Anything after the primary result goes under a separate exploratory label and is never presented as the primary outcome.

## Risks

- Pressure to rerun after an unexpected result. The rerun rule exists to block this; any change is a new labeled analysis.
