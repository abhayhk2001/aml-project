# Tasks

## 0. Preflight (stop if any check fails)

- [ ] 0.1 Scoring path present. Verify: `python -c "from src.evaluate import verify_provenance"` exits 0 (or the module exists and `python -m unittest tests.test_evaluate` runs the scoring tests).
- [ ] 0.2 `06-evaluate-verify-and-score` complete. Verify: `! grep -q '\[ \]' openspec/changes/06-evaluate-verify-and-score/tasks.md`.
- [ ] 0.3 Test suite green. Verify: `python -m unittest discover -s tests` exits 0.
- [ ] 0.4 No results published yet. Verify: `test ! -d results/final`.

## 1. Statistics

- [ ] 1.1 Implement balanced accuracy per person with exact fractions and the NA rules. Verify: a hand-computed fixture gives exact fractions; a one-class person is NA and kept in pooled counts.
- [ ] 1.2 Implement the exact two-sided sign-flip test over `2^n` assignments with zero removal. Verify: six same-direction differences give 0.03125, eight give 0.0078125, an empty set gives NA, and a tie case counts equal permutations.
- [ ] 1.3 Implement transition counts and hits in both directions, and the composition buckets with unknown predecessors. Verify: a fixture with an ineligible previous rep counts it as the raw previous label, and an unscored transition is counted separately.
- [ ] 1.4 Implement fault and prior-incorrect strata with NA on zero denominators. Verify: a zero denominator yields NA, and `both` and `undetermined` are reported separately.

## 2. Decision and summary

- [ ] 2.1 Implement the three-way decision rule and the unmet-criteria list. Verify: fixtures cover supported, no observed gain (six paired people, zero mean), inconclusive, and the pooled-hides-loss case.
- [ ] 2.2 Write `summary.json` with the decision, criteria, input and output hashes, and the fixed interpretation sentence. Verify: the summary includes the sentence in every outcome fixture.

## 3. Outputs and publication

- [ ] 3.1 Write `metrics.csv` with the specified columns and blanks. Verify: the header matches exactly and a person-level row has `person_id` set.
- [ ] 3.2 Render `person_deltas.png` and `transitions.png` with denominator labels and a no-comparable-participants label, using the Agg backend. Verify: both files are written for synthetic data and the empty case renders the label.
- [ ] 3.3 Implement `run(args)` with all-or-nothing staging, the rerun rule and exit codes. Verify: tests cover an interrupted publish (no directory), a byte-identical rerun (exit 0, no change), and a changed input (exit nonzero, directory unchanged).
- [ ] 3.4 Run the full synthetic evaluator suite, including the cases listed in plan §7.2 (unlabeled target, fallback, unknown previous labels, one-class and zero-row participants, mixed signs, empty strata, the pooled-hides-loss case, replaced public audit, changed capture files with new QC, input tampering). Verify: `python -m unittest tests.test_evaluate` passes with each case present.
