"""Offline tests for the experimental probes. No checkpoint or PyTorch needed."""

import unittest

import numpy as np

from src import ValidationError, probe
from src.features import attach_history, row_key
from src.probe.motion import h36m
from src.train import order_blind_draw
from tests.test_train import make_row


class MotionTests(unittest.TestCase):
    def test_joint_layout_crop_and_confidence(self):
        span = np.zeros((2, 33, 4))
        span[:, :, 3] = 0.75
        span[:, 28, 0] = 20
        span[:, 27, 0] = -20
        span[:, 24, 1] = 5
        span[:, 23, 1] = -5
        span[0, 15] = np.nan
        y = h36m(span)
        self.assertEqual(y.shape, (2, 17, 3))
        np.testing.assert_allclose(y[0, [3, 6], 0], [1, -1])
        np.testing.assert_allclose(y[0, 0], [0, 0, 0.75])
        np.testing.assert_allclose(y[0, 13], 0)
        np.testing.assert_allclose(y, h36m(span + [100, 20, 0, 0]))

    def test_invalid_crop_and_length(self):
        for n in (0, 5, 244):
            with self.assertRaises(ValidationError):
                h36m(np.zeros((n, 33, 4)))


class ProbeTests(unittest.TestCase):
    def test_fault_scores_can_disagree_and_coexist(self):
        labels = ["none", "shallow", "inward", "both"] * 10
        X = np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (10, 1))
        heads = probe.fit_heads(X, [{"fault": f} for f in labels])
        for i, fault in enumerate(probe.FAULTS):
            np.testing.assert_array_equal(heads[fault].predict(X), X[:, i])

    def test_reference_uses_only_correct_examples(self):
        rows = [make_row(person=p, rep=i) for p in ("a", "b") for i in (0, 1)]
        for r in rows:
            r["fault"] = "shallow" if r["rep_index"] else "none"
        vectors = {row_key(r): np.eye(2)[r["rep_index"]] for r in rows}
        refs = probe.references(rows, vectors)
        np.testing.assert_allclose(list(refs.values()), [[1, 0], [1, 0]])

    def test_prediction_uses_only_current_and_previous_three_unlabeled_reps(self):
        rows = [make_row(person=p, rep=i) for p in ("a", "b", "c", "test") for i in range(12)]
        attach_history(rows)
        rng = np.random.default_rng(42)
        vectors = {row_key(r): probe.unit_mean([rng.normal(size=24)]) for r in rows}
        for r in rows:
            r["fault"] = ("none", "shallow", "inward")[r["rep_index"] % 3]
            r["drawn"] = [row_key(r)[:-1] + (i,) for i in order_blind_draw(r, rows)]
        train = [r for r in rows if r["person_id"] != "test" and r["history"]]
        model = probe.fit(train, vectors, history=True)
        target = rows[-5].copy()
        for key in ("fault", "raw_label", "drawn"):
            del target[key]
        subset = {k: vectors[k] for k in (*target["history"], row_key(target))}
        scores = probe.predict(model, [target], subset)
        self.assertEqual(scores.shape, (1, 2))
        np.testing.assert_allclose(scores, probe.predict(model, [target], vectors))
        with self.assertRaises(ValidationError):
            probe.predict(model, [dict(target, history=None)], vectors)

        bundle = {"history": model, "single": probe.fit(train, vectors)}
        self.assertEqual(probe.score(bundle, target, subset)["model"], "history")
        warmup = dict(target, history=None)
        result = probe.score(bundle, warmup, {row_key(target): subset[row_key(target)]})
        self.assertEqual(result["model"], "single")
        self.assertEqual(result["flagged"], max(result["shallow"], result["inward"]) >= 0.5)
