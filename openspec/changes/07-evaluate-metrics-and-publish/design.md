# Design

## Context

`06-evaluate-verify-and-score` produces one row per scheduled rep. This change turns those rows into the reported statistics and the publication. Everything here is pure computation over the prediction table, so it can be tested exhaustively on synthetic data.

## Decisions

- **Exact arithmetic for the decision.** Balanced accuracies are compared from confusion counts as fractions, so ties and near-ties are not decided by float noise.
- **Sign-flip enumeration.** All `2^n` assignments are enumerated; `n` is the nonzero paired count, which is small (about 5 to 8 people). Zero differences are removed, which leaves the p-value unchanged. For six same-direction differences the minimum p is 0.03125, and for eight it is 0.0078125. A test asserts both.
- **Fixed decision rule.** "Supported" requires all of: at least six nonzero paired differences, positive mean gain with p < .05, history beats both controls on common person-mean balanced accuracy, both transition directions have nonzero denominators on the common metric set, and history has at least as many hits as current in each direction. "No observed gain" requires at least six paired people and a mean gain of zero or less. Everything else is "inconclusive".
- **All-or-nothing publication.** The six files are written to a sibling temporary directory, their hashes are recorded in `summary.json`, and the directory is renamed into place only after validation. `results/final/` must not already exist.
- **Idempotent rerun.** A rerun reuses results only if the inventory is identical. Otherwise it exits without changing `results/final/`. Later corrected analysis goes in a separately labeled exploratory location.
- **Interpretation is fixed text.** The summary always carries the sentence that the experiment measures chronological context on a controlled task and cannot isolate personalization.

## Risks

- Five public people and a small held-out sample make the p-value coarse. The minimum achievable p with six nonzero differences is 0.03125, which is reported, not hidden.
- Plots must label the no-comparable-participants case instead of rendering an empty panel.
