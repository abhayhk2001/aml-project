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
        X = t.build_inputs("current", self.targets, self.rows).X
        self.assertEqual(X.shape, (len(self.targets), len(COLS)))
        np.testing.assert_allclose(X[0], t.row_vector(self.targets[0]))

    def test_history_column_order_inference(self):
        d = len(COLS)
        X = t.build_inputs("history", self.targets, self.rows, purpose="inference").X
        self.assertEqual(X.shape[1], 4 * d)
        x = t.row_vector(self.targets[0])
        h = t.history_vector([t.row_vector(self.rows[i]) for i in (0, 1, 2)], "median")
        np.testing.assert_allclose(X[0], np.concatenate([x, h, x - h, np.abs(x - h)]))

    def test_history_only_inference(self):
        X = t.build_inputs("history_only", self.targets, self.rows, purpose="inference", summary="mean").X
        h = t.history_vector([t.row_vector(self.rows[i]) for i in (0, 1, 2)], "mean")
        np.testing.assert_allclose(X[0], h)

    def test_train_uses_draw_and_inference_does_not(self):
        with mock.patch.object(t, "order_blind_draw", wraps=t.order_blind_draw) as spy:
            t.build_inputs("history", self.targets, self.rows, purpose="inference")
            spy.assert_not_called()
            t.build_inputs("history", self.targets, self.rows, purpose="train")
            self.assertEqual(spy.call_count, len(self.targets))

    def test_smoothed_carries_chronological_prior(self):
        inputs = t.build_inputs("smoothed", self.targets, self.rows, purpose="train")
        self.assertEqual(inputs.prior.shape, (len(self.targets), 3, len(COLS)))
        np.testing.assert_allclose(inputs.prior[0, 0], t.row_vector(self.rows[0]))

    def test_unknown_model_and_purpose(self):
        with self.assertRaises(ValueError):
            t.build_inputs("bogus", self.targets, self.rows)
        with self.assertRaises(ValueError):
            t.build_inputs("current", self.targets, self.rows, purpose="test")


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
        inputs = t.build_inputs("smoothed", targets, rows)
        y = np.array([r["raw_label"] for r in targets])
        pipe = t.fit_pipeline(inputs.X, y)
        own = t.incorrect_probability(pipe, inputs.X)
        np.testing.assert_allclose(t.smoothed_score(pipe, inputs, 1.0), own, atol=1e-12)
        mixed = t.smoothed_score(pipe, inputs, 0.0)
        self.assertEqual(mixed.shape, own.shape)

    def test_smoothed_score_needs_prior(self):
        rows = person_rows("p1", n=12)
        targets = t.build_cohort(rows)["targets"]
        inputs = t.build_inputs("current", targets, rows)
        pipe = t.fit_pipeline(inputs.X, [r["raw_label"] for r in targets])
        with self.assertRaises(ValueError):
            t.smoothed_score(pipe, inputs, 0.5)


if __name__ == "__main__":
    unittest.main()
