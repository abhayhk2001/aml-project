# Design

## Context

`03-train-cohort-and-models` supplies the cohort, the draw, the four input builders and the fixed pipeline. This change runs the search over those pieces. It is the only place where the public model choices are made.

## Decisions

- **Score = person-mean balanced accuracy.** Each held-out person's balanced accuracy is computed on that person's targets and then averaged over the five people. Balanced accuracy is `(recall_correct + recall_incorrect) / 2`.
- **Same retained rows for every candidate.** All candidates are evaluated on identical rows in deterministic target and column order, so comparisons are fair.
- **Ordered stages.** (1) Choose the common feature configuration from `current`. (2) Choose the proposed model from the eight history combinations, using that configuration. (3) Choose the history-only comparator. (4) Tune `smoothed` with the current fit for each fold. Each stage depends only on earlier stages.
- **Threshold distance in integer hundredths.** Distance from 0.50 is computed as `abs(round(100*t) - 50)` so equally spaced thresholds tie exactly.
- **Tie rules are written, not implicit.** Ties within `1e-12` go to the rule listed in the spec. The final proposed-model tie rule also uses greater public transition hits on actual adjacent public labels, where the previous label is raw even if that rep was ineligible as a target.
- **Diagnostics are not selection criteria.** The phase ablation and transition hit counts are reported but do not change the choice.

## Risks

- Five people is a small base for choosing among 8 combinations times a grid. The selection is a development estimate; the report must say so.
- The smoothing tuning includes `w=1`, which is the current-only rule, so the control keeps its own endpoint.
