"""Tests for src/train.py on synthetic rows. No videos or derived artifacts are needed."""

import unittest
import warnings
from unittest import mock

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from src import ValidationError
from src import features as f
from src import train as t

COLS = f.FEATURE_COLUMNS


def make_row(person="p1", rep=0, label=1, status="ok", eligible=1, rec="r1", value=None, camera="c1"):
    row = {c: None for c in f.COLUMNS}
    row.update(source="rehab26", person_id=person, recording_id=rec, orientation_deg=45, camera_id=camera,
               rep_index=rep, raw_label=label, target_eligible=eligible, feature_status=status)
    base = float(rep) if value is None else value
    for i, c in enumerate(COLS):
        row[c] = base + i
    return row


def person_rows(person, n=12, labels=None, **kw):
    labels = labels or [i % 2 for i in range(n)]
    return [make_row(person, rep=i, label=labels[i], **kw) for i in range(n)]


class CohortTests(unittest.TestCase):
    def test_first_three_reps_have_no_history(self):
        cohort = t.build_cohort(person_rows("p1"))
        self.assertEqual([r["rep_index"] for r in cohort["targets"]], list(range(3, 12)))

    def test_gap_breaks_window(self):
        rows = [r for r in person_rows("p1") if r["rep_index"] != 5]
        reps = [r["rep_index"] for r in t.build_cohort(rows)["targets"]]
        self.assertEqual(reps, [3, 4, 9, 10, 11])  # reps 5..8 each need rep 5 as a predecessor

    def test_ineligible_pose_valid_predecessor_is_history(self):
        rows = person_rows("p1")
        rows[1]["target_eligible"] = 0
        reps = [r["rep_index"] for r in t.build_cohort(rows)["targets"]]
        self.assertIn(4, reps)  # rep 4 uses reps 1,2,3
        self.assertNotIn(1, reps)

    def test_bad_pose_predecessor_breaks_window(self):
        rows = person_rows("p1")
        rows[2]["feature_status"] = "too_few_valid_frames"
        reps = [r["rep_index"] for r in t.build_cohort(rows)["targets"]]
        self.assertEqual(reps, [6, 7, 8, 9, 10, 11])

    def test_class_below_floor_reported_by_name(self):
        rows = person_rows("big", n=20) + person_rows("tiny", n=8, labels=[1] * 8)
        cohort = t.build_cohort(rows)
        self.assertEqual(cohort["failing_people"], ["tiny"])
        self.assertEqual(cohort["per_person"]["tiny"], {"correct": 5, "incorrect": 0, "pass": False})
        self.assertTrue(cohort["per_person"]["big"]["pass"])


class HistoryVectorTests(unittest.TestCase):
    WINDOW = [[1.0, 10.0, 4.0], [3.0, 20.0, 4.0], [8.0, 60.0, 7.0]]

    def test_median(self):
        np.testing.assert_allclose(t.history_vector(self.WINDOW, "median"), [3.0, 20.0, 4.0], atol=1e-9)

    def test_mean(self):
        np.testing.assert_allclose(t.history_vector(self.WINDOW, "mean"), [4.0, 30.0, 5.0], atol=1e-9)

    def test_missing_ignored_and_all_missing_is_nan(self):
        out = t.history_vector([[1.0, np.nan], [3.0, np.nan], [5.0, np.nan]], "median")
        self.assertEqual(out[0], 3.0)
        self.assertTrue(np.isnan(out[1]))

    def test_bad_summary(self):
        with self.assertRaises(ValueError):
            t.history_vector(self.WINDOW, "max")


class DrawTests(unittest.TestCase):
    def test_reproducible_sorted_excludes_target(self):
        rows = person_rows("p1", n=10)
        target = rows[6]
        a = t.order_blind_draw(target, rows)
        b = t.order_blind_draw(target, rows)
        self.assertEqual(a, b)
        self.assertEqual(list(a), sorted(a))
        self.assertEqual(len(set(a)), 3)
        self.assertNotIn(6, a)

    def test_seed_is_sha256_rule(self):
        import hashlib
        row = make_row(rep=7)
        text = "441|rehab26|p1|r1|45|c1|7"
        expected = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
        self.assertEqual(t._seed(row), expected)

    def test_ignores_other_groups_and_bad_pose(self):
        rows = person_rows("p1", n=6) + person_rows("p2", n=6)
        rows[0]["feature_status"] = "too_few_valid_frames"
        for _ in range(5):
            drawn = t.order_blind_draw(rows[3], rows)
            self.assertNotIn(0, drawn)
            self.assertNotIn(3, drawn)

    def test_too_few_candidates(self):
        rows = person_rows("p1", n=3)
        with self.assertRaises(ValidationError):
            t.order_blind_draw(rows[0], rows)


class InputTests(unittest.TestCase):
    def setUp(self):
        self.rows = person_rows("p1", n=12)
        self.targets = t.build_cohort(self.rows)["targets"]

    def test_current(self):
        X = t.build_inputs("current", self.rows, targets=self.targets).X
        self.assertEqual(X.shape, (len(self.targets), len(COLS)))
        np.testing.assert_allclose(X[0], t.row_vector(self.targets[0]))

    def test_targets_default_to_cohort(self):
        default = t.build_inputs("current", self.rows).X
        explicit = t.build_inputs("current", self.rows, targets=self.targets).X
        np.testing.assert_array_equal(default, explicit)
        self.assertEqual(default.shape[0], len(self.targets))

    def test_history_column_order_inference(self):
        d = len(COLS)
        X = t.build_inputs("history", self.rows, targets=self.targets, purpose="inference").X
        self.assertEqual(X.shape[1], 4 * d)
        x = t.row_vector(self.targets[0])
        h = t.history_vector([t.row_vector(self.rows[i]) for i in (0, 1, 2)], "median")
        np.testing.assert_allclose(X[0], np.concatenate([x, h, x - h, np.abs(x - h)]))

    def test_history_only_inference(self):
        X = t.build_inputs("history_only", self.rows, targets=self.targets, purpose="inference", summary="mean").X
        h = t.history_vector([t.row_vector(self.rows[i]) for i in (0, 1, 2)], "mean")
        np.testing.assert_allclose(X[0], h)

    def test_train_uses_draw_and_inference_does_not(self):
        with mock.patch.object(t, "order_blind_draw", wraps=t.order_blind_draw) as spy:
            t.build_inputs("history", self.rows, targets=self.targets, purpose="inference")
            spy.assert_not_called()
            t.build_inputs("history", self.rows, targets=self.targets, purpose="train")
            self.assertEqual(spy.call_count, len(self.targets))

    def test_smoothed_carries_chronological_prior(self):
        inputs = t.build_inputs("smoothed", self.rows, targets=self.targets, purpose="train")
        self.assertEqual(inputs.prior.shape, (len(self.targets), 3, len(COLS)))
        np.testing.assert_allclose(inputs.prior[0, 0], t.row_vector(self.rows[0]))

    def test_unknown_model_and_purpose(self):
        with self.assertRaises(ValueError):
            t.build_inputs("bogus", self.rows, targets=self.targets)
        with self.assertRaises(ValueError):
            t.build_inputs("current", self.rows, targets=self.targets, purpose="test")


def separable(n=40, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    X = rng.normal(size=(n, 4)) + y[:, None] * 2.0
    return X, y


class PipelineTests(unittest.TestCase):
    def test_fixed_settings(self):
        pipe = t.make_pipeline()
        self.assertEqual([n for n, _ in pipe.steps], ["impute", "scale", "logreg"])
        lr = pipe.named_steps["logreg"]
        self.assertEqual((lr.penalty, lr.solver, lr.max_iter, lr.random_state), ("l2", "lbfgs", 2000, 441))
        self.assertEqual(pipe.named_steps["impute"].strategy, "median")
        self.assertTrue(pipe.named_steps["impute"].keep_empty_features)

    def test_fit_and_predict(self):
        X, y = separable()
        pipe = t.fit_pipeline(X, y)
        p = t.incorrect_probability(pipe, X)
        self.assertGreater(p[y == 0].mean(), p[y == 1].mean())
        self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_preprocessing_is_training_fold_only(self):
        X, y = separable()
        pipe = t.fit_pipeline(X, y)
        mean_before = pipe.named_steps["scale"].mean_.copy()
        outlier = np.full((1, 4), 1e6)
        t.incorrect_probability(pipe, outlier)
        np.testing.assert_array_equal(pipe.named_steps["scale"].mean_, mean_before)

    def test_forced_convergence_warning_fails_fit(self):
        X, y = separable()

        def warn_fit(self_, *a, **k):
            warnings.warn("did not converge", ConvergenceWarning)
            return self_

        with mock.patch("sklearn.linear_model.LogisticRegression.fit", warn_fit):
            with self.assertRaises(t.FitError):
                t.fit_pipeline(X, y)

    def test_single_class_fails(self):
        X, _ = separable()
        with self.assertRaises(t.FitError):
            t.fit_pipeline(X, np.ones(len(X), dtype=int))

    def test_class_order_does_not_change_output(self):
        X, y = separable()
        pipe = t.fit_pipeline(X, y)
        expected = t.incorrect_probability(pipe, X)
        flipped = mock.Mock()
        flipped.classes_ = np.array([1, 0])
        flipped.predict_proba.return_value = pipe.predict_proba(X)[:, ::-1]
        np.testing.assert_allclose(t.incorrect_probability(flipped, X), expected, atol=1e-12)

    def test_threshold(self):
        X, y = separable()
        pipe = t.fit_pipeline(X, y)
        p = t.incorrect_probability(pipe, X)
        np.testing.assert_array_equal(t.predict_incorrect(pipe, X, 0.5), p >= 0.5)
        self.assertTrue(t.predict_incorrect(pipe, X, 0.0).all())

    def test_smoothing_endpoints(self):
        rows = person_rows("p1", n=40)
        targets = t.build_cohort(rows)["targets"]
        inputs = t.build_inputs("smoothed", rows, targets=targets)
        y = np.array([r["raw_label"] for r in targets])
        pipe = t.fit_pipeline(inputs.X, y)
        own = t.incorrect_probability(pipe, inputs.X)
        np.testing.assert_allclose(t.smoothed_score(pipe, inputs, 1.0), own, atol=1e-12)
        mixed = t.smoothed_score(pipe, inputs, 0.0)
        self.assertEqual(mixed.shape, own.shape)

    def test_smoothed_score_needs_prior(self):
        rows = person_rows("p1", n=12)
        targets = t.build_cohort(rows)["targets"]
        inputs = t.build_inputs("current", rows, targets=targets)
        pipe = t.fit_pipeline(inputs.X, [r["raw_label"] for r in targets])
        with self.assertRaises(ValueError):
            t.smoothed_score(pipe, inputs, 0.5)


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------- LOPO selection

def synth_rows(n=14, people=("a", "b", "c", "d", "e"), seed=0):
    """Five people; the features carry the label so fits converge and scores are not all tied."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in people:
        labels = [int(i % 3 != 0) for i in range(n)]
        for i, lab in enumerate(labels):
            r = make_row(p, rep=i, label=lab)
            for j, c in enumerate(COLS):
                r[c] = (2.0 * lab if j % 2 == 0 else 0.0) + rng.normal(scale=0.5)
            rows.append(r)
    return rows


def cand(score, thr=0.5, phase=0, C=1, hits=0, summary="median", sampler="ordered", w=None):
    return {"score": score, "threshold": thr, "phase": phase, "C": C, "transition_hits": hits,
            "summary": summary, "sampler": sampler, "w": w}


class FoldAndScoreTests(unittest.TestCase):
    def test_five_folds_exclude_held_out_and_ignore_order(self):
        rows = synth_rows()
        folds = t.lopo_folds(t.build_cohort(rows))
        self.assertEqual([p for p, _, _ in folds], ["a", "b", "c", "d", "e"])
        for p, train, test in folds:
            self.assertTrue(all(r["person_id"] != p for r in train))
            self.assertTrue(test and all(r["person_id"] == p for r in test))
        shuffled = list(reversed(rows))
        again = t.lopo_folds(t.build_cohort(shuffled))
        key = lambda fs: [(p, [f.row_key(r) for r in tr], [f.row_key(r) for r in te]) for p, tr, te in fs]
        self.assertEqual(key(folds), key(again))

    def test_wrong_number_of_people(self):
        with self.assertRaises(ValidationError):
            t.lopo_folds(t.build_cohort(synth_rows(people=("a", "b", "c"))))

    def test_person_mean_balanced_accuracy(self):
        # p1: recall_incorrect 1/2, recall_correct 2/2 -> 0.75. p2: 1/1 and 1/2 -> 0.75... use distinct values.
        s = {"p1": ([True, True, False, False], [True, False, False, False]),   # (0.5 + 1.0)/2 = 0.75
             "p2": ([True, False, False, False], [True, True, False, False])}   # (1.0 + 2/3)/2
        self.assertAlmostEqual(t.person_mean_balanced_accuracy(s), (0.75 + (1 + 2 / 3) / 2) / 2, places=12)

    def test_one_class_person_raises(self):
        with self.assertRaises(ValidationError):
            t.person_mean_balanced_accuracy({"p": ([False, False], [False, True])})


class TransitionTests(unittest.TestCase):
    def test_ineligible_previous_rep_counts(self):
        rows = person_rows("p", n=6, labels=[1, 1, 1, 1, 0, 1])
        rows[3]["target_eligible"] = 0  # rep 3 is not a target but is the raw previous label of rep 4
        index = {f.row_key(r): r for r in rows}
        target = rows[4]
        pred = np.array([True])  # rep 4 is incorrect and predicted incorrect
        s = t._person_stats([target], pred, index)
        self.assertEqual((s["correct_to_incorrect_total"], s["correct_to_incorrect_hits"]), (1, 1))
        self.assertEqual(s["incorrect_to_correct_total"], 0)
        s = t._person_stats([rows[5]], np.array([False]), index)
        self.assertEqual((s["incorrect_to_correct_total"], s["incorrect_to_correct_hits"]), (1, 1))


class SelectionPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohort = t.build_cohort(synth_rows())
        cls.result = t.run_selection(cls.cohort)

    def test_stage_dependencies_and_sizes(self):
        r = self.result
        self.assertEqual(len(r["current"]["candidates"]), 2 * 5 * 9)
        self.assertEqual(len(r["proposed"]["candidates"]), 8 * 5 * 9)
        self.assertEqual(len(r["history_only"]["candidates"]), 5 * 9)
        self.assertEqual(len(r["smoothed"]["candidates"]), 5 * 9)
        self.assertEqual({c["phase"] for c in r["history_only"]["candidates"]}, {r["current"]["best"]["phase"]})
        self.assertEqual({c["summary"] for c in r["history_only"]["candidates"]}, {r["proposed"]["best"]["summary"]})
        self.assertEqual({c["C"] for c in r["smoothed"]["candidates"]}, {r["current"]["best"]["C"]})

    def test_best_is_within_tolerance_of_max(self):
        for stage in ("current", "proposed", "history_only", "smoothed"):
            top = max(c["score"] for c in self.result[stage]["candidates"])
            self.assertLessEqual(top - self.result[stage]["best"]["score"], t.EPS)

    def test_diagnostics_do_not_change_selection(self):
        d = self.result["diagnostics"]
        self.assertEqual(set(d["phase_ablation_current"]), {"0", "1"})
        again = t.select_current(self.cohort)["best"]
        self.assertEqual(again["phase"], self.result["current"]["best"]["phase"])

    def test_floor_failure_blocks_selection(self):
        rows = synth_rows(people=("a", "b", "c", "d")) + person_rows("tiny", n=8, labels=[1] * 8)
        with self.assertRaises(ValidationError):
            t.run_selection(t.build_cohort(rows))

    def test_cv_csv_schema_and_blanks(self):
        import csv as csvmod
        import io
        data = t.cv_csv_bytes(self.result).decode()
        reader = csvmod.DictReader(io.StringIO(data))
        self.assertEqual(tuple(reader.fieldnames), t.CV_COLUMNS)
        rows = list(reader)
        n_cands = 90 + 360 + 45 + 45
        self.assertEqual(len(rows), n_cands * 5)
        cur = next(r for r in rows if r["model"] == "current")
        self.assertEqual((cur["sampler"], cur["summary"], cur["current_weight"]), ("", "", ""))
        sm = next(r for r in rows if r["model"] == "smoothed")
        self.assertNotEqual(sm["current_weight"], "")
        self.assertEqual(sm["sampler"], "")

    def test_staging_only(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            paths = t.write_staging(self.result, Path(d) / "model_staging")
            self.assertTrue(all(p.exists() for p in paths))
        self.assertEqual(t.STAGING_DIR.name, "model_staging")
        self.assertNotEqual(t.STAGING_DIR.name, "model")


class StageVerifyTests(unittest.TestCase):
    """tasks.md 2.2 and 2.3, run through the real select_* functions."""

    @classmethod
    def setUpClass(cls):
        cls.cohort = t.build_cohort(synth_rows())
        cls.ev = t._Evaluator(cls.cohort)
        cls.current = t.select_current(cls.ev)["best"]

    def test_proposed_tie_picks_more_transition_hits(self):
        real = t._Evaluator.candidate

        def tied(self, model_id, phase, summary, sampler, C, threshold, w=None):
            c = real(self, model_id, phase, summary, sampler, C, threshold, w)
            c["score"] = 0.9  # every combination ties on accuracy
            c["transition_hits"] = 100 if (summary, sampler, phase, C, threshold) == ("mean", "order_blind", 1, 10, 0.65) else 1
            return c

        with mock.patch.object(t._Evaluator, "candidate", tied):
            best = t.select_proposed(self.ev, self.current)["best"]
        self.assertEqual((best["summary"], best["sampler"], best["phase"], best["C"], best["threshold"]),
                         ("mean", "order_blind", 1, 10, 0.65))

    def test_history_only_uses_proposed_summary(self):
        for summary in t.SUMMARIES:
            out = t.select_history_only(self.ev, summary, self.current)
            self.assertEqual({c["summary"] for c in out["candidates"]}, {summary})
            self.assertEqual(out["best"]["summary"], summary)
        proposed = t.select_proposed(self.ev, self.current)["best"]
        out = t.select_history_only(self.ev, proposed["summary"], self.current)
        self.assertEqual(out["best"]["summary"], proposed["summary"])


def forced(score_fn):
    """Patch candidate evaluation with a synthetic (score, transition_hits) so tie rules can be tested exactly."""
    real = t._Evaluator.candidate

    def fake(self, model_id, phase, summary, sampler, C, threshold, w=None):
        c = real(self, model_id, phase, summary, sampler, C, threshold, w)
        c["score"], c["transition_hits"] = score_fn(model_id, phase, summary, sampler, C, threshold, w)
        return c
    return mock.patch.object(t._Evaluator, "candidate", fake)


class RealSelectTieTests(unittest.TestCase):
    """tasks.md 2.1, 2.2, 2.4 through the real select_* functions."""

    @classmethod
    def setUpClass(cls):
        cls.cohort = t.build_cohort(synth_rows())
        cls.ev = t._Evaluator(cls.cohort)

    def pick_current(self, tied):
        fn = lambda m, ph, su, sa, C, thr, w: (0.8 if (ph, C, thr) in tied else 0.5, 0)
        with forced(fn):
            b = t.select_current(self.ev)["best"]
        return b["phase"], b["C"], b["threshold"]

    def test_2_1_threshold_nearest_half_first(self):
        # a 1e-13 higher score at 0.30 still ties, so 0.50 wins
        fn = lambda m, ph, su, sa, C, thr, w: (0.8 + (1e-13 if thr == 0.30 else 0), 0) if (C == 1 and ph == 1) and thr in (0.30, 0.50, 0.70) else (0.1, 0)
        with forced(fn):
            b = t.select_current(self.ev)["best"]
        self.assertEqual(b["threshold"], 0.50)

    def test_2_1_then_no_phase(self):
        self.assertEqual(self.pick_current({(1, 1, 0.5), (0, 1, 0.5)}), (0, 1, 0.5))

    def test_2_1_then_smaller_c(self):
        self.assertEqual(self.pick_current({(0, 10, 0.5), (0, 0.1, 0.5), (0, 1, 0.5)}), (0, 0.1, 0.5))

    def test_2_1_then_lower_threshold(self):
        self.assertEqual(self.pick_current({(0, 1, 0.55), (0, 1, 0.45)}), (0, 1, 0.45))

    def test_2_1_real_winner_not_overridden_by_tie_rules(self):
        self.assertEqual(self.pick_current({(1, 100, 0.7)}), (1, 100, 0.7))

    def test_2_2_more_transition_hits_wins_tie(self):
        target = ("mean", "order_blind", 1, 10, 0.65)
        fn = lambda m, ph, su, sa, C, thr, w: (0.9, 100 if (su, sa, ph, C, thr) == target else 1)
        with forced(fn):
            b = t.select_proposed(self.ev, {})["best"]
        self.assertEqual((b["summary"], b["sampler"], b["phase"], b["C"], b["threshold"]), target)

    def test_2_2_remaining_tie_order(self):
        # With scores and transition hits tied, prefer 0.50, then median, then ordered,
        # then the smallest C. The proposed model's tie-break ignores phase features.
        fn = lambda m, ph, su, sa, C, thr, w: (0.9, 5)
        with forced(fn):
            b = t.select_proposed(self.ev, {})["best"]
        self.assertEqual((b["threshold"], b["summary"], b["sampler"], b["C"]), (0.5, "median", "ordered", 0.01))

    def test_2_3_history_only_uses_proposed_summary_and_common_phase(self):
        current = {"phase": 1, "C": 1, "threshold": 0.5}
        for summary in t.SUMMARIES:
            out = t.select_history_only(self.ev, summary, current)
            self.assertEqual({(c["summary"], c["phase"], c["sampler"]) for c in out["candidates"]},
                             {(summary, 1, "ordered")})

    def test_2_3_history_only_tie_order(self):
        fn = lambda m, ph, su, sa, C, thr, w: (0.7, 0)
        with forced(fn):
            b = t.select_history_only(self.ev, "median", {"phase": 0})["best"]
        self.assertEqual((b["threshold"], b["C"]), (0.5, 0.01))

    def test_2_4_w1_wins_tie(self):
        fn = lambda m, ph, su, sa, C, thr, w: (0.7, 0)
        with forced(fn):
            b = t.tune_smoothed(self.ev, {"phase": 0, "C": 1, "threshold": 0.5})["best"]
        self.assertEqual((b["w"], b["threshold"]), (1, 0.5))

    def test_2_4_w1_not_forced_when_another_is_better(self):
        fn = lambda m, ph, su, sa, C, thr, w: (0.9 if (w, thr) == (0.25, 0.4) else 0.7, 0)
        with forced(fn):
            b = t.tune_smoothed(self.ev, {"phase": 0, "C": 1, "threshold": 0.5})["best"]
        self.assertEqual((b["w"], b["threshold"]), (0.25, 0.4))


class AblationDisagreementTests(unittest.TestCase):
    """tasks.md 3.1: the selection is unchanged when the ablation disagrees."""

    def test_selection_unchanged_and_disagreement_recorded(self):
        cohort = t.build_cohort(synth_rows())
        # phase=1 is higher by 1e-13: inside the tie tolerance, so the tie rule keeps no-phase
        fn = lambda m, ph, su, sa, C, thr, w: (0.8 + (1e-13 if ph == 1 else 0), 1)
        with forced(fn):
            result = t.run_selection(cohort)
        self.assertEqual(result["current"]["best"]["phase"], 0)
        d = result["diagnostics"]
        self.assertGreater(d["phase_ablation_current"]["1"], d["phase_ablation_current"]["0"])
        self.assertTrue(d["phase_ablation_disagrees_current"])


# ---------------------------------------------------------------- freeze (05-train-freeze-model)

import builtins
import json
import pickle
import tempfile
from pathlib import Path

from src.data import sha256_bytes, sha256_file


def make_project(root: Path, rows=None, **qc_over) -> None:
    """A throwaway project root holding public artifacts that agree with the live code and packages."""
    rows = rows or synth_rows()
    (root / "src").mkdir(parents=True)
    for name in t.FROZEN_SRC:
        (root / "src" / name).write_text(f"# {name}\n", encoding="utf-8")
    (root / "requirements.txt").write_text("numpy==1.26.4\n", encoding="utf-8")
    audit = root / "results" / "public" / "file_audit.json"
    audit.parent.mkdir(parents=True)
    audit.write_text('{"audit": 1}\n', encoding="utf-8")
    derived = root / "data" / "derived" / "public"
    derived.mkdir(parents=True)
    data = f.rows_to_csv(rows)
    (derived / "features.csv").write_bytes(data)
    qc = {"split": "public", "view_deg": 35, "pose_source": "released",
          "features_csv": {"sha256": sha256_bytes(data)},
          "inputs": {"results/public/file_audit.json": sha256_file(audit)},
          "code_sha256": f.code_hashes(), "packages": f.package_versions(),
          "cohort_floor": {"passed": True, "failing_people": []}}
    qc.update(qc_over)
    (derived / "qc.json").write_text(json.dumps(qc), encoding="utf-8")
    # traps: a freeze must never open these
    for trap in (root / "data" / "derived" / "final" / "features.csv", root / "data" / "local" / "final" / "reps.csv",
                 root / "results" / "final" / "metrics.json"):
        trap.parent.mkdir(parents=True, exist_ok=True)
        trap.write_text("TRAP\n", encoding="utf-8")


def tree_bytes(directory: Path) -> dict:
    return {p.relative_to(directory).as_posix(): p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        make_project(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def test_clean_project_passes(self):
        qc, rows = t.check_public_provenance(root=self.root)
        self.assertEqual(qc["split"], "public")
        self.assertEqual(len(rows), 5 * 14)

    def test_tampered_csv_names_the_path(self):
        csv_path = self.root / "data" / "derived" / "public" / "features.csv"
        csv_path.write_bytes(csv_path.read_bytes() + b"\n")
        with self.assertRaises(ValidationError) as cm:
            t.check_public_provenance(root=self.root)
        self.assertIn(str(csv_path), str(cm.exception))

    def test_stale_audit_names_the_path(self):
        audit = self.root / "results" / "public" / "file_audit.json"
        audit.write_text('{"audit": 2}\n', encoding="utf-8")
        with self.assertRaises(ValidationError) as cm:
            t.check_public_provenance(root=self.root)
        self.assertIn(str(audit), str(cm.exception))

    def test_changed_code_hash_is_rejected(self):
        qc_file = self.root / "data" / "derived" / "public" / "qc.json"
        qc = json.loads(qc_file.read_text())
        qc["code_sha256"]["pose.py"] = "0" * 64
        qc_file.write_text(json.dumps(qc))
        with self.assertRaises(ValidationError) as cm:
            t.check_public_provenance(root=self.root)
        self.assertIn("pose.py", str(cm.exception))

    def test_package_version_mismatch_is_rejected(self):
        qc_file = self.root / "data" / "derived" / "public" / "qc.json"
        qc = json.loads(qc_file.read_text())
        qc["packages"]["numpy"] = "0.0.1"
        qc_file.write_text(json.dumps(qc))
        with self.assertRaises(ValidationError) as cm:
            t.check_public_provenance(root=self.root)
        self.assertIn("numpy", str(cm.exception))

    def test_failed_class_floor_is_rejected(self):
        qc_file = self.root / "data" / "derived" / "public" / "qc.json"
        qc = json.loads(qc_file.read_text())
        qc["cohort_floor"] = {"passed": False, "failing_people": ["a"]}
        qc_file.write_text(json.dumps(qc))
        with self.assertRaises(ValidationError):
            t.check_public_provenance(root=self.root)

    def test_freeze_writes_nothing_when_provenance_fails(self):
        (self.root / "results" / "public" / "file_audit.json").write_text("changed\n", encoding="utf-8")
        with self.assertRaises(ValidationError):
            t.freeze(root=self.root)
        self.assertFalse((self.root / "results" / "public" / "model").exists())
        self.assertEqual([p.name for p in (self.root / "results" / "public").iterdir()], ["file_audit.json"])


class FreezeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        make_project(cls.root)
        cls.cohort = t.build_cohort(synth_rows())
        cls.result = t.run_selection(cls.cohort)
        cls.opened = []
        real_open, real_read_bytes, real_read_text = builtins.open, Path.read_bytes, Path.read_text

        def track(path):
            cls.opened.append(str(path))

        def open_(file, *a, **k):
            track(file)
            return real_open(file, *a, **k)

        def read_bytes(self, *a, **k):
            track(self)
            return real_read_bytes(self, *a, **k)

        def read_text(self, *a, **k):
            track(self)
            return real_read_text(self, *a, **k)

        with mock.patch.object(builtins, "open", open_), mock.patch.object(Path, "read_bytes", read_bytes), \
                mock.patch.object(Path, "read_text", read_text):
            cls.dir = t.freeze(root=cls.root)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_no_final_file_is_opened(self):
        self.assertTrue(self.opened)
        for path in self.opened:
            relative = path[len(str(self.root)):] if path.startswith(str(self.root)) else path
            self.assertNotIn("final", relative)
            self.assertNotIn("capture_lock", relative)
            self.assertNotIn("evaluate.py", relative)

    def test_three_artifacts_and_no_leftover_staging(self):
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["bundle.pkl", "cv.csv", "freeze.json"])
        self.assertEqual([p.name for p in self.dir.parent.iterdir() if p.name.startswith(".model-")], [])

    def test_bundle_has_exactly_the_three_keys_and_the_selected_settings(self):
        bundle = pickle.loads((self.dir / "bundle.pkl").read_bytes())
        self.assertEqual(sorted(bundle), sorted(t.BUNDLE_KEYS))
        chosen = {"current": self.result["current"]["best"], "history": self.result["proposed"]["best"],
                  "history_only": self.result["history_only"]["best"]}
        for key, cfg in chosen.items():
            for field in ("threshold", "C", "sampler", "summary", "phase"):
                self.assertEqual(bundle[key][field], cfg[field], (key, field))
            self.assertEqual(bundle[key]["features"], list(t._columns(cfg["phase"])))
            self.assertEqual(bundle[key]["seed"], t.SEED)
            self.assertEqual(bundle[key]["view_deg"], 35)
        sm = self.result["smoothed"]["best"]
        self.assertEqual(bundle["current"]["smoothing"], {"w": sm["w"], "threshold": sm["threshold"]})

    def test_freeze_json_settings_equal_selection(self):
        record = json.loads((self.dir / "freeze.json").read_text())
        expected = {"current": self.result["current"]["best"], "history": self.result["proposed"]["best"],
                    "history_only": self.result["history_only"]["best"], "smoothed": self.result["smoothed"]["best"]}
        for key, cfg in expected.items():
            self.assertEqual(record["settings"][key], t._summary(cfg))
        self.assertRegex(record["frozen_utc"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertEqual(record["packages"], sorted(record["packages"]))

    def test_hash_map_lists_exactly_the_frozen_inputs_and_each_matches_disk(self):
        record = json.loads((self.dir / "freeze.json").read_text())
        expected = {"requirements.txt", "results/public/file_audit.json", "data/derived/public/features.csv",
                    "data/derived/public/qc.json", "results/public/model/cv.csv", "results/public/model/bundle.pkl",
                    *(f"src/{n}" for n in t.FROZEN_SRC)}
        self.assertEqual(set(record["sha256"]), expected)
        for key, digest in record["sha256"].items():
            self.assertEqual(sha256_file(self.root / key), digest, key)

    def test_bundle_predicts_with_the_frozen_pipelines(self):
        bundle = pickle.loads((self.dir / "bundle.pkl").read_bytes())
        cohort = t.build_cohort(synth_rows())
        for key, model_id in (("current", "current"), ("history", "history"), ("history_only", "history_only")):
            cols = tuple(bundle[key]["features"])
            X = t.build_inputs(model_id, cohort["rows"], targets=cohort["targets"], columns=cols,
                               summary=bundle[key]["summary"] or "median", purpose="inference").X
            pred = t.predict_incorrect(bundle[key]["pipeline"], X, bundle[key]["threshold"])
            self.assertEqual(pred.shape, (len(cohort["targets"]),))

    def test_rerun_exits_nonzero_and_leaves_the_directory_byte_identical(self):
        before = tree_bytes(self.dir)
        with self.assertRaises(ValidationError) as cm:
            t.freeze(root=self.root)
        self.assertIn(str(self.dir), str(cm.exception))
        self.assertEqual(tree_bytes(self.dir), before)


class AtomicFreezeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        make_project(self.root)
        self.model = self.root / "results" / "public" / "model"

    def tearDown(self):
        self._tmp.cleanup()

    def test_failure_before_rename_leaves_no_model_directory(self):
        with mock.patch.object(t, "_rename", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                t.freeze(root=self.root)
        self.assertFalse(self.model.exists())
        self.assertEqual([p.name for p in self.model.parent.iterdir()], ["file_audit.json"])

    def test_failed_verification_leaves_no_model_directory(self):
        with mock.patch.object(t, "_verify_staging", side_effect=ValidationError("bad shape")):
            with self.assertRaises(ValidationError):
                t.freeze(root=self.root)
        self.assertFalse(self.model.exists())
        self.assertEqual([p.name for p in self.model.parent.iterdir()], ["file_audit.json"])

    def test_existing_directory_is_left_byte_identical(self):
        self.model.mkdir()
        (self.model / "freeze.json").write_text("{}\n", encoding="utf-8")
        before = tree_bytes(self.model)
        with self.assertRaises(ValidationError):
            t.freeze(root=self.root)
        self.assertEqual(tree_bytes(self.model), before)

    def test_directory_appearing_before_rename_is_not_replaced(self):
        def sneak(*a, **k):
            self.model.mkdir()
            (self.model / "keep.txt").write_text("keep\n", encoding="utf-8")
            return mock.DEFAULT
        real = t._verify_staging
        with mock.patch.object(t, "_verify_staging", side_effect=lambda *a, **k: (real(*a, **k), sneak())[0]):
            with self.assertRaises(ValidationError):
                t.freeze(root=self.root)
        self.assertEqual(tree_bytes(self.model), {"keep.txt": b"keep\n"})


class TrainCommandTests(unittest.TestCase):
    def test_run_freezes_and_a_second_run_fails_unchanged(self):
        from src import __main__ as cli
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            make_project(root)
            model = root / "results" / "public" / "model"
            with mock.patch.object(t, "freeze", side_effect=lambda **k: real_freeze(root=root, **k)) as patched:
                self.assertEqual(cli.main(["train"]), 0)
                after_first = tree_bytes(model)
                self.assertEqual(cli.main(["train"]), 1)
            self.assertEqual(patched.call_count, 2)
            self.assertEqual(tree_bytes(model), after_first)


real_freeze = t.freeze
