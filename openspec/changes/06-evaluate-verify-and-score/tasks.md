# Tasks

## 0. Preflight (stop if any check fails)

- [ ] 0.1 Vector builders present. Verify: `python -c "from src.train import build_inputs, history_vector, predict_incorrect"` exits 0.
- [ ] 0.2 Freeze format defined (spec exists, active or archived). Verify: `test -f openspec/changes/05-train-freeze-model/specs/model-freeze/spec.md -o -f openspec/specs/model-freeze/spec.md` (use `test -f A || test -f B`). This change does NOT need the real freeze to exist; it needs the format.
- [ ] 0.3 Feature lookup present. Verify: `python -c "from src.features import history_window, read_verified_features"` exits 0.
- [ ] 0.4 Test suite green. Verify: `python -m unittest discover -s tests` exits 0.

## 1. Provenance

- [ ] 1.1 Implement `verify_provenance(freeze_dir, final_dir)` covering the freeze hash map, environment, capture-lock rehash and QC match. Verify: tests show a tampered bundle, a stale QC and a changed video each exit nonzero naming the path, and `bundle.pkl` is never opened on failure (path-tracking wrapper).
- [x] 1.2 ~~Pilot disjointness check~~ dropped (2026-12-10): the pilot volunteer is allowed in the final set and disclosed in the report; no pilot manifest exists.

## 2. Scoring rules

- [ ] 2.1 Implement the score set, comparison set and fallback classification without reading observed labels for the score set. Verify: a synthetic rep with label removed keeps the same score-set membership, and a labeled out-of-window rep gets `fallback=1`.
- [ ] 2.2 Score all four models per score-set rep, with blank and `unscorable` for unavailable current vectors. Verify: unlabeled target with complete window gets four scores; a missing current vector gets blank scores and `unscorable`.
- [ ] 2.3 Use `history_window` for histories and record ordered history IDs. Verify: a gap in indices yields no history and the reason is recorded.

## 3. Output

- [ ] 3.1 Write `predictions.csv` with the specified columns and 0/1 flags. Verify: a synthetic fixture matches the expected header and blank cells.
- [ ] 3.2 Write `coverage.csv` with per-person and overall counts, warm-up separated, and the exclusive attrition order. Verify: a fixture with overlapping failures reports both overlapping and exclusive counts correctly, and a zero-row person is listed.
- [ ] 3.3 Write both files to a local staging path only. Verify: `test ! -d results/final` after the test run.
