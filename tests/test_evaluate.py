"""Tests for src/evaluate.py on synthetic data. No videos, derived artifacts or real freeze are needed."""

import csv
import io
import json
import shutil
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np

from src import ValidationError
from src import evaluate as ev
from src import features as f
from src import train as t
from src.data import sha256_bytes, sha256_file
from tests.test_train import COLS, make_project, synth_rows, tree_bytes


def final_row(person, rep, label=1, status="ok", rec="s1", value=None, eligible=None):
    row = {c: None for c in f.COLUMNS}
    base = float(rep) if value is None else value
    row.update(source="final", person_id=person, recording_id=rec, orientation_deg=0, camera_id="phone",
               view_deg=35, rep_index=rep, raw_label=label, fault="" if label else "shallow",
               target_eligible=int(label is not None) if eligible is None else eligible,
               annotation_status="ok", feature_status=status)
    if status == "ok":
        for i, c in enumerate(COLS):
            row[c] = (2.0 * (label or 0) if i % 2 == 0 else 0.0) + 0.1 * ((rep * 7 + i) % 5) + 0.01 * base
    return row


def person_final(person, reps=range(1, 20), **kw):
    return [final_row(person, i, label=(i % 3 != 0) * 1, **kw) for i in reps]


def _bundle():
    """A real bundle fitted on synthetic public rows."""
    cohort = t.build_cohort(synth_rows())
    return t.refit(cohort, t.run_selection(cohort), view_deg=35, pose_source="released")


class ClassifyTests(unittest.TestCase):
    def test_score_set_is_reps_4_to_19_with_history(self):
        roles = ev.classify(person_final("a"))
        by_rep = {k[-1]: v for k, v in roles.items()}
        self.assertTrue(all(by_rep[i] == "fallback" for i in (1, 2, 3)))
        self.assertTrue(all(by_rep[i] == "score" for i in range(4, 20)))

    def test_label_removed_keeps_membership(self):
        rows = person_final("a")
        before = ev.classify(rows)
        for r in rows:
            r["raw_label"], r["target_eligible"], r["fault"] = None, 0, None
        self.assertEqual(ev.classify(rows), before)

    def test_labeled_out_of_window_rep_is_fallback(self):
        results = ev.score_reps(person_final("a"), _BUNDLE)
        rep2 = next(x for x in results if x["row"]["rep_index"] == 2)
        self.assertEqual((rep2["fallback"], rep2["score_set"], rep2["comparison_set"]), (1, 0, 0))
        self.assertEqual(set(rep2["scores"]), {"current"})

    def test_pose_failure_is_unscorable_and_breaks_following_windows(self):
        rows = person_final("a")
        rows[9]["feature_status"] = "too_few_valid_frames"  # rep 10
        by_rep = {k[-1]: v for k, v in ev.classify(rows).items()}
        self.assertEqual(by_rep[10], "unscorable")
        self.assertEqual([by_rep[i] for i in (11, 12, 13)], ["fallback"] * 3)
        self.assertEqual(by_rep[14], "score")


_BUNDLE = _bundle()


class ScoreTests(unittest.TestCase):
    def test_unlabeled_complete_window_gets_four_scores(self):
        rows = person_final("a")
        rows[7].update(raw_label=None, target_eligible=0, fault=None)  # rep 8
        res = {x["row"]["rep_index"]: x for x in ev.score_reps(rows, _BUNDLE)}[8]
        self.assertEqual(set(res["scores"]), set(t.MODEL_IDS))
        self.assertEqual((res["score_set"], res["comparison_set"]), (1, 0))
        self.assertEqual(res["exclusion_reason"], "target_label_unavailable")

    def test_missing_current_vector_is_blank_and_unscorable(self):
        rows = person_final("a")
        rows[9].update(feature_status="missing_bounds", start_frame=None)
        res = {x["row"]["rep_index"]: x for x in ev.score_reps(rows, _BUNDLE)}[10]
        self.assertEqual(res["scores"], {})
        self.assertEqual((res["unscorable"], res["score_set"], res["fallback"]), (1, 0, 0))
        self.assertEqual(res["exclusion_reason"], "missing_target_bounds")

    def test_scores_match_frozen_pipelines_directly(self):
        rows = person_final("a")
        res = {x["row"]["rep_index"]: x for x in ev.score_reps(rows, _BUNDLE)}[9]
        index = {f.row_key(r): r for r in rows}
        target = index[("final", "a", "s1", 0, "phone", 9)]
        entry = _BUNDLE["current"]
        x = t.build_inputs("current", rows, targets=[target], columns=tuple(entry["features"])).X
        self.assertAlmostEqual(res["scores"]["current"][0], float(t.incorrect_probability(entry["pipeline"], x)[0]))
        h = _BUNDLE["history"]
        xh = t.build_inputs("history", rows, targets=[target], columns=tuple(h["features"]),
                            summary=h["summary"] or "median", purpose="inference").X
        self.assertAlmostEqual(res["scores"]["history"][0], float(t.incorrect_probability(h["pipeline"], xh)[0]))
        self.assertEqual(res["scores"]["history"][1], bool(res["scores"]["history"][0] >= h["threshold"]))

    def test_gap_in_indices_gives_no_history_and_reason(self):
        rows = [r for r in person_final("a") if r["rep_index"] != 6]
        results = {x["row"]["rep_index"]: x for x in ev.score_reps(rows, _BUNDLE)}
        for rep in (7, 8, 9):
            self.assertEqual(results[rep]["score_set"], 0)
            self.assertEqual(results[rep]["history_ids"], None)
            self.assertEqual(results[rep]["exclusion_reason"], "history_unavailable")
        self.assertEqual(results[10]["history_ids"], (("final", "a", "s1", 0, "phone", 7),
                                                       ("final", "a", "s1", 0, "phone", 8),
                                                       ("final", "a", "s1", 0, "phone", 9)))


def parse(data: bytes):
    return list(csv.reader(io.StringIO(data.decode())))


class OutputTests(unittest.TestCase):
    def setUp(self):
        rows = person_final("a")
        rows[7].update(raw_label=None, target_eligible=0, fault=None)  # rep 8 unlabeled
        rows[9].update(feature_status="missing_bounds")  # rep 10
        self.rows = rows
        self.results = ev.score_reps(rows, _BUNDLE)

    def test_predictions_header_and_blank_cells(self):
        table = parse(ev.predictions_csv(self.results))
        header = table[0]
        self.assertEqual(tuple(header), ev.PREDICTION_COLUMNS)
        self.assertEqual(header[:3], ["person_id", "recording_id", "rep_index"])
        self.assertIn("smoothed_p_incorrect", header)
        self.assertEqual(len(table) - 1, 19)
        rec = {int(r[2]): dict(zip(header, r)) for r in table[1:]}
        self.assertEqual(rec[10]["current_p_incorrect"], "")
        self.assertEqual(rec[10]["history_pred"], "")
        self.assertEqual(rec[10]["unscorable"], "1")
        self.assertEqual(rec[2]["fallback"], "1")
        self.assertNotEqual(rec[2]["current_p_incorrect"], "")
        self.assertEqual(rec[2]["history_p_incorrect"], "")
        self.assertEqual(rec[8]["observed_label"], "")
        self.assertEqual(rec[8]["score_set"], "1")
        self.assertEqual(rec[8]["comparison_set"], "0")
        self.assertEqual(rec[9]["observed_prior_label"], "")  # rep 8 is unlabeled
        self.assertEqual(rec[5]["history_ids"], "2;3;4")
        self.assertEqual(rec[5]["observed_prior_label"], str(self.rows[3]["raw_label"]))
        flags = {rec[k][c] for k in rec for c in ("score_set", "comparison_set", "fallback", "unscorable")}
        self.assertLessEqual(flags, {"0", "1"})

    def test_coverage_overlap_and_exclusive_counts(self):
        rows = person_final("a")
        rows[9].update(feature_status="missing_bounds", raw_label=None, target_eligible=0)  # rep 10: bounds+label
        rows[11].update(feature_status="long_invalid_run")  # rep 12: pose
        results = ev.score_reps(rows, _BUNDLE)
        cov = {r["person_id"]: r for r in ev.coverage_rows(results)}["a"]
        self.assertEqual(cov["overlap_missing_bounds"], 1)
        self.assertEqual(cov["overlap_pose_unavailable"], 2)
        self.assertEqual(cov["overlap_label_unavailable"], 1)
        self.assertEqual(cov["exclusive_missing_bounds"], 1)
        self.assertEqual(cov["exclusive_pose_unavailable"], 1)
        self.assertEqual(cov["exclusive_label_unavailable"], 0)
        # reps 11, 13, 14, 15 fall to history_unavailable (windows containing rep 10 or 12); 12 overlaps
        self.assertEqual(cov["exclusive_history_unavailable"], 4)
        self.assertEqual(cov["overlap_history_unavailable"], 5)
        self.assertEqual(cov["comparison_rows"], 16 - 2 - 4)
        self.assertEqual(cov["scheduled"], 16)
        self.assertEqual(cov["warmup_scheduled"], 3)
        self.assertEqual(cov["warmup_fallback"], 3)

    def test_zero_row_and_one_class_people_are_listed(self):
        rows = person_final("a") + person_final("b")
        for r in rows:
            if r["person_id"] == "b":
                r.update(raw_label=None, target_eligible=0, fault=None)
        rows += [final_row("c", i, label=1) for i in range(1, 20)]
        cov = {r["person_id"]: r for r in ev.coverage_rows(ev.score_reps(rows, _BUNDLE), people=("d",))}
        self.assertEqual(cov["b"]["comparison_rows"], 0)
        self.assertEqual(cov["b"]["zero_comparison"], 1)
        self.assertEqual(cov["b"]["unlabeled_scores"], 16)
        self.assertEqual(cov["c"]["one_class_only"], 1)
        self.assertEqual(cov["d"]["zero_comparison"], 1)
        self.assertEqual(cov["d"]["scheduled"], 0)
        self.assertEqual(cov["ALL"]["zero_comparison"], 2)
        self.assertEqual(cov["ALL"]["one_class_only"], 1)


# ---------------------------------------------------------------- provenance

def add_final(root: Path, rows, sessions=("p1",)) -> None:
    """Final data, a capture lock and a QC that agree with the project and its freeze."""
    local = root / "data" / "local" / "final"
    (local / "videos").mkdir(parents=True)
    files = {}
    for name, body in (("sessions.csv", b"sessions\n"), ("reps.csv", b"reps\n"), ("videos/p1.mp4", b"video-bytes")):
        (local / name).write_bytes(body)
        files[f"data/local/final/{name}"] = sha256_bytes(body)
    (local / "capture_lock.json").write_text(json.dumps({"schema": 1, "files": files}), encoding="utf-8")
    derived = root / "data" / "derived" / "final"
    derived.mkdir(parents=True, exist_ok=True)
    data = f.rows_to_csv(rows)
    (derived / "features.csv").write_bytes(data)
    audit = root / "results" / "public" / "file_audit.json"
    qc = {"split": "final", "view_deg": 35, "pose_source": "video",
          "features_csv": {"sha256": sha256_bytes(data)},
          "inputs": {**files, "results/public/file_audit.json": sha256_file(audit)},
          "code_sha256": {n: sha256_file(root / "src" / n) for n in ev.FROZEN_SRC_CODE},
          "packages": f.package_versions(), "conventions": json.loads(json.dumps(f.CONVENTIONS))}
    (derived / "qc.json").write_text(json.dumps(qc), encoding="utf-8")


class ProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls._tmp.name) / "base"
        make_project(cls.base)
        t.freeze(root=cls.base)
        add_final_base = person_final("a") + person_final("b")
        cls.final_rows = add_final_base
        # make_project plants traps in final paths; replace them with real fixtures
        shutil.rmtree(cls.base / "data" / "local")
        shutil.rmtree(cls.base / "data" / "derived" / "final")
        shutil.rmtree(cls.base / "results" / "final")
        add_final(cls.base, add_final_base)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        self._copy = tempfile.TemporaryDirectory()
        self.root = Path(self._copy.name) / "proj"
        shutil.copytree(self.base, self.root)
        self.freeze_dir = self.root / "results" / "public" / "model"
        self.final_dir = self.root / "data" / "local" / "final"
        self.loads = []
        real = ev._load_pickle
        patcher = mock.patch.object(ev, "_load_pickle", lambda b: (self.loads.append(1), real(b))[1])
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._copy.cleanup)

    def verify(self):
        return ev.verify_provenance(self.freeze_dir, self.final_dir, root=self.root)

    def fails_naming(self, path):
        with self.assertRaises(ValidationError) as cm:
            self.verify()
        self.assertIn(str(path), str(cm.exception))
        self.assertEqual(self.loads, [])  # the bundle was never deserialized

    def test_clean_project_passes_and_never_loads_the_bundle(self):
        freeze, rows = self.verify()
        self.assertEqual(freeze["view_deg"], 35)
        self.assertEqual(len(rows), 38)
        self.assertEqual(self.loads, [])
        self.assertEqual(set(ev.load_bundle(self.freeze_dir)), set(t.BUNDLE_KEYS))
        self.assertEqual(self.loads, [1])

    def test_tampered_bundle(self):
        bundle = self.freeze_dir / "bundle.pkl"
        bundle.write_bytes(bundle.read_bytes() + b"x")
        self.fails_naming(bundle)

    def test_tampered_frozen_source(self):
        src = self.root / "src" / "train.py"
        src.write_text("# changed\n", encoding="utf-8")
        self.fails_naming(src)

    def test_changed_final_video_after_lock(self):
        video = self.final_dir / "videos" / "p1.mp4"
        video.write_bytes(b"other")
        self.fails_naming(video)

    def test_missing_capture_lock(self):
        lock = self.final_dir / "capture_lock.json"
        lock.unlink()
        self.fails_naming(lock)

    def test_stale_qc_after_manifest_change(self):
        """The lock is rewritten to match a changed manifest, but the QC still records the old hash."""
        reps = self.final_dir / "reps.csv"
        reps.write_bytes(b"edited\n")
        lock_path = self.final_dir / "capture_lock.json"
        lock = json.loads(lock_path.read_text())
        lock["files"]["data/local/final/reps.csv"] = sha256_file(reps)
        lock_path.write_text(json.dumps(lock))
        self.fails_naming(reps)

    def test_edited_features_table(self):
        csv_path = self.root / "data" / "derived" / "final" / "features.csv"
        csv_path.write_bytes(csv_path.read_bytes() + b"\n")
        self.fails_naming(csv_path)

    def test_view_mismatch(self):
        qc_path = self.root / "data" / "derived" / "final" / "qc.json"
        qc = json.loads(qc_path.read_text())
        qc["view_deg"] = 45
        qc_path.write_text(json.dumps(qc))
        self.fails_naming(qc_path)

    def test_package_version_mismatch(self):
        qc_path = self.root / "data" / "derived" / "final" / "qc.json"
        qc = json.loads(qc_path.read_text())
        qc["packages"]["numpy"] = "0.0.1"
        qc_path.write_text(json.dumps(qc))
        with self.assertRaises(ValidationError) as cm:
            self.verify()
        self.assertIn("numpy", str(cm.exception))

    def test_convention_mismatch(self):
        qc_path = self.root / "data" / "derived" / "final" / "qc.json"
        qc = json.loads(qc_path.read_text())
        qc["conventions"]["visibility_min"] = 0.1
        qc_path.write_text(json.dumps(qc))
        self.fails_naming(qc_path)

    def test_environment_mismatch(self):
        with mock.patch.object(ev, "_installed_packages", return_value=["numpy==0.0.1"]):
            with self.assertRaises(ValidationError) as cm:
                self.verify()
        self.assertIn("freeze.json", str(cm.exception))
        self.assertEqual(self.loads, [])

    def test_no_extractor_equality_across_sources(self):
        """Released public poses vs video-extracted final poses: no ffmpeg or extractor setting is compared."""
        qc_path = self.root / "data" / "derived" / "final" / "qc.json"
        qc = json.loads(qc_path.read_text())
        qc["ffmpeg_versions"] = ["some other build"]
        qc_path.write_text(json.dumps(qc))
        self.verify()

    def test_run_publishes_six_files_then_reuses_them(self):
        (self.root / "src" / "evaluate.py").write_text("# scorer\n", encoding="utf-8")
        final = self.root / "results" / "final"
        self.assertEqual(ev.run(root=self.root), 0)
        self.assertEqual(sorted(p.name for p in final.iterdir()), sorted(ev.FINAL_FILES))
        self.assertEqual([p.name for p in final.parent.iterdir() if p.name.startswith(".final")], [])
        before = tree_bytes(final)
        self.assertEqual(ev.run(root=self.root), 0)  # byte-identical rerun: exit 0, no change
        self.assertEqual(tree_bytes(final), before)
        summary = json.loads((final / "summary.json").read_text())
        self.assertEqual(summary["interpretation"], ev.INTERPRETATION)
        self.assertIn("src/evaluate.py", summary["input_sha256"])
        self.assertIn("data/local/final/capture_lock.json", summary["input_sha256"])

    def test_changed_input_on_rerun_exits_nonzero_and_leaves_directory(self):
        final = self.root / "results" / "final"
        ev.run(root=self.root)
        before = tree_bytes(final)
        with mock.patch.object(ev, "_installed_packages", ev._installed_packages):
            (self.root / "src" / "evaluate.py").write_text("# edited\n", encoding="utf-8")
        with self.assertRaises(ValidationError) as cm:
            ev.run(root=self.root)
        self.assertIn("src/evaluate.py", str(cm.exception))
        self.assertEqual(tree_bytes(final), before)

    def test_edited_published_file_fails_rerun(self):
        final = self.root / "results" / "final"
        ev.run(root=self.root)
        (final / "metrics.csv").write_bytes(b"edited\n")
        before = tree_bytes(final)
        with self.assertRaises(ValidationError) as cm:
            ev.run(root=self.root)
        self.assertIn("metrics.csv", str(cm.exception))
        self.assertEqual(tree_bytes(final), before)

    def test_missing_published_file_fails_rerun(self):
        final = self.root / "results" / "final"
        ev.run(root=self.root)
        (final / "transitions.png").unlink()
        with self.assertRaises(ValidationError):
            ev.run(root=self.root)
        self.assertFalse((final / "transitions.png").exists())

    def test_interrupted_publication_leaves_no_directory(self):
        with mock.patch.object(ev.os, "rename", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                ev.run(root=self.root)
        self.assertFalse((self.root / "results" / "final").exists())
        self.assertEqual([p.name for p in (self.root / "results").iterdir() if p.name.startswith(".final")], [])

    def test_failed_validation_leaves_no_directory(self):
        with mock.patch.object(ev, "_png", return_value=b"x"), \
                mock.patch.object(ev, "_validate_files", side_effect=ValidationError("bad")):
            with self.assertRaises(ValidationError):
                ev.run(root=self.root)
        self.assertFalse((self.root / "results" / "final").exists())

    def test_publish_refuses_existing_directory(self):
        (self.root / "results" / "final").mkdir()
        with self.assertRaises(ValidationError):
            ev.publish_final({}, self.root / "results" / "final")

    def test_run_fails_before_loading_when_tampered(self):
        bundle = self.freeze_dir / "bundle.pkl"
        bundle.write_bytes(b"not a pickle")
        with self.assertRaises(ValidationError):
            ev.run(root=self.root)
        self.assertEqual(self.loads, [])
        self.assertFalse((self.root / "results" / "final").exists())

    def test_replaced_public_audit_fails(self):
        audit = self.root / "results" / "public" / "file_audit.json"
        audit.write_text('{"audit": 2}\n', encoding="utf-8")
        with self.assertRaises(ValidationError) as cm:
            ev.run(root=self.root)
        self.assertIn("file_audit.json", str(cm.exception))
        self.assertFalse((self.root / "results" / "final").exists())

    def test_changed_capture_with_regenerated_qc_fails(self):
        self.test_stale_qc_after_manifest_change()  # lock rewritten to match edited reps.csv
        with self.assertRaises(ValidationError):
            ev.run(root=self.root)
        self.assertFalse((self.root / "results" / "final").exists())


# ---------------------------------------------------------------- metrics

def synth_result(person, rep, label, preds, *, role="score", fault=None, rec="s1", eligible=True):
    """A scored-rep dict without a bundle. `preds` maps model -> predicted incorrect (bool)."""
    row = final_row(person, rep, label=label, rec=rec)
    row["fault"] = fault if fault is not None else ("" if label else "shallow")
    comparison = role == "score" and label is not None and eligible
    scores = {m: (0.9 if v else 0.1, v) for m, v in preds.items()} if role != "unscorable" else {}
    return {"row": row, "role": role, "score_set": int(role == "score"), "comparison_set": int(comparison),
            "fallback": int(role == "fallback"), "unscorable": int(role == "unscorable"), "scores": scores,
            "observed_prior_label": None, "history_ids": None, "exclusion_reason": ""}


def right(label, ok=True):
    """Predictions of every model that are right (or wrong) for an observed label."""
    pred = (label == 0) == ok
    return {m: pred for m in t.MODEL_IDS}


def person_results(person, labels, history_ok=True, current_ok=True, first_rep=4):
    out = []
    for i, label in enumerate(labels):
        preds = right(label)
        preds["history"] = right(label, history_ok)["history"]
        preds["current"] = right(label, current_ok)["current"]
        out.append(synth_result(person, first_rep + i, label, preds))
    return out


def gain_person(person, h_ok, c_ok):
    """Four correct, four incorrect reps; history and current each right on h_ok / c_ok of the eight."""
    labels = [1, 0, 1, 0, 1, 0, 1, 0]
    out = []
    for i, label in enumerate(labels):
        preds = right(label)
        preds["history"] = right(label, i < h_ok)["history"]
        preds["current"] = right(label, i < c_ok)["current"]
        out.append(synth_result(person, 4 + i, label, preds))
    return out


class StatisticsTests(unittest.TestCase):
    def test_balanced_accuracy_exact_fractions(self):
        # 3 correct reps (2 right), 2 incorrect reps (1 right): (2/3 + 1/2) / 2 = 7/12
        self.assertEqual(ev.balanced_accuracy(2, 3, 1, 2), Fraction(7, 12))
        self.assertIsNone(ev.balanced_accuracy(2, 3, 0, 0))
        self.assertIsNone(ev.balanced_accuracy(0, 0, 0, 0))

    def test_person_table_na_and_pooled_counts(self):
        results = (person_results("a", [1, 1, 0, 0]) + person_results("b", [1, 1, 1, 1])
                   + [synth_result("c", 4, None, right(1))])
        table = ev.person_table(results, people=("d",))
        self.assertEqual(table["a"]["ba"]["history"], Fraction(1))
        self.assertTrue(table["a"]["qualifies"])
        self.assertIsNone(table["b"]["ba"]["history"])  # one class
        self.assertEqual(table["b"]["n_correct"], 4)  # kept in the counts
        self.assertEqual((table["c"]["n_correct"], table["c"]["n_incorrect"]), (0, 0))  # unlabeled target
        self.assertEqual(table["d"]["n_correct"], 0)  # zero-row participant is listed
        stats = ev.compute_stats(results)
        self.assertEqual(stats["common"], ["a"])
        self.assertEqual(stats["strata"]["pooled"]["n_correct"], 6)  # pooled keeps one-class b

    def test_hand_computed_balanced_accuracy(self):
        labels = [1, 1, 1, 0, 0]
        preds = [(False,), (False,), (True,), (True,), (False,)]  # predicted incorrect
        results = [synth_result("a", 4 + i, lab, {m: p[0] for m in t.MODEL_IDS})
                   for i, (lab, p) in enumerate(zip(labels, preds))]
        self.assertEqual(ev.person_table(results)["a"]["ba"]["current"], Fraction(7, 12))

    def test_sign_flip_six_and_eight_same_direction(self):
        self.assertEqual(ev.sign_flip_test([Fraction(1, 10)] * 6)["p"], Fraction(1, 32))
        self.assertEqual(float(ev.sign_flip_test([Fraction(1, 10)] * 6)["p"]), 0.03125)
        self.assertEqual(float(ev.sign_flip_test([Fraction(i, 10) for i in range(1, 9)])["p"]), 0.0078125)

    def test_sign_flip_empty_zero_and_ties(self):
        self.assertIsNone(ev.sign_flip_test([])["p"])
        zeros = ev.sign_flip_test([0, 0, 0])
        self.assertEqual((zeros["n_total"], zeros["n_nonzero"], zeros["p"]), (3, 0, 1))
        mixed = ev.sign_flip_test([1, 1, -2, 0])
        self.assertEqual((mixed["n_total"], mixed["n_nonzero"], mixed["mean"]), (4, 3, Fraction(0)))
        self.assertEqual(mixed["p"], 1)  # observed mean 0: every assignment ties or exceeds it
        tie = ev.sign_flip_test([1, 2, 3])  # sum 6; |sum| >= 6 for +++ and --- only
        self.assertEqual((tie["p_numerator"], tie["p_denominator"]), (2, 8))
        tie2 = ev.sign_flip_test([1, 1, 2])  # sums: +4,+2,+2,0,0,-2,-2,-4 -> |s|>=2 is 6 of 8
        self.assertEqual(tie2["p"], Fraction(1, 4))
        self.assertEqual(ev.sign_flip_test([1, 1, 1, 3])["p_numerator"], 2)

    def test_mixed_signs_keep_exact_mean(self):
        r = ev.sign_flip_test([Fraction(1, 3), Fraction(1, 3), Fraction(-1, 6)])
        self.assertEqual(r["mean"], Fraction(1, 6))


def trans_results():
    """One person, recording s1. Observed labels (rep 4..13): 1 0 0 1 1 0 1 1 0 0, with rep 6 a fallback
    (no history, so current only), rep 9 unscorable and rep 7's predecessor ineligible."""
    labels = {3: 1, 4: 1, 5: 0, 6: 0, 7: 1, 8: 1, 9: 0, 10: 1, 11: 1, 12: 0, 13: 0}
    out = []
    for rep, label in labels.items():
        role = "fallback" if rep in (3, 6, 10) else "unscorable" if rep == 9 else "score"
        preds = right(label)
        if rep == 12:
            preds["history"] = not preds["history"]  # history misses the 1 -> 0 at rep 12
        if role == "fallback":
            preds = {"current": preds["current"]}
        out.append(synth_result("a", rep, label, preds, role=role))
    return out


class TransitionTests(unittest.TestCase):
    def test_counts_hits_and_separate_exclusions(self):
        table = ev.transition_table(trans_results())
        c2i, i2c = table["correct_to_incorrect"], table["incorrect_to_correct"]
        # 1->0 at reps 5, 9 (unscorable), 12; 0->1 at reps 7, 10 (fallback)
        self.assertEqual((c2i["observed"], c2i["comparison"], c2i["unscored"], c2i["fallback"]), (3, 2, 1, 0))
        self.assertEqual((c2i["hits"]["current"], c2i["hits"]["history"]), (2, 1))
        self.assertEqual((i2c["observed"], i2c["comparison"], i2c["fallback"], i2c["unscored"]), (2, 1, 1, 0))
        self.assertEqual(set(i2c["hits"].values()), {1})
        self.assertIsNone(c2i["scheduled"])

    def test_scheduled_instruction_transitions(self):
        arms = {("a", "s1"): "A", ("b", "s1"): "B"}
        table = ev.transition_table([], arms)
        # arm A reps 4..19: 0 0 1 0 0 1 1 0 1 0 1 1 1 1 0 0 preceded by rep 3 = 0
        self.assertEqual(table["incorrect_to_correct"]["scheduled"], 4 + 4)  # A and B each have 4 per direction
        self.assertEqual(table["correct_to_incorrect"]["scheduled"], 4 + 4)
        self.assertEqual(ev.transition_table([], {("a", "s1"): "A"})["incorrect_to_correct"]["scheduled"], 4)

    def test_ineligible_predecessor_uses_raw_label_in_composition(self):
        results = [synth_result("a", r, lab, right(lab), eligible=r != 5)
                   for r, lab in ((2, 1), (3, 0), (4, 0), (5, 0), (6, 1), (7, 1))]
        index = ev._index(results)
        by = {x["row"]["rep_index"]: x for x in results}
        self.assertEqual(ev.prior_bucket(index, by[6]), "3")  # reps 3,4,5 all incorrect; ineligible rep 5 counts raw
        self.assertEqual(ev.prior_bucket(index, by[7]), "2")  # reps 4,5,6 = 0,0,1

    def test_unknown_predecessor_bucket(self):
        results = [synth_result("a", r, lab, right(lab) if lab is not None else {})
                   for r, lab in ((1, 1), (2, 1), (3, None), (4, 0), (5, 0))]
        results[2]["row"]["raw_label"] = None
        index = ev._index(results)
        self.assertEqual(ev.prior_bucket(index, results[3]), "unknown")  # rep 1..3 includes unlabeled rep 3
        self.assertEqual(ev.prior_bucket(index, results[4]), "unknown")

    def test_empty_stratum_has_na_hit_rate(self):
        stats = ev.compute_stats(person_results("a", [1, 1, 0, 0]))
        rows = [r for r in ev.metric_rows(stats) if r["metric"] == "transition_hits" and r["model"] == "history"]
        self.assertTrue(all(r["denominator"] == 0 or r["value"] != "NA" for r in rows))
        stats = ev.compute_stats([])
        rows = [r for r in ev.metric_rows(stats) if r["metric"] == "transition_hits"]
        self.assertTrue(rows and all(r["denominator"] == 0 and r["value"] == "NA" for r in rows))


class StrataTests(unittest.TestCase):
    def test_zero_denominator_and_separate_faults(self):
        results = [synth_result("a", 4, 0, right(0), fault="both"), synth_result("a", 5, 0, right(0, False), fault="both"),
                   synth_result("a", 6, 0, right(0), fault="undetermined"), synth_result("a", 7, 1, right(1))]
        strata = ev.strata_tables(results)["fault"]
        self.assertEqual((strata["both"]["n_incorrect"], strata["both"]["incorrect_hits"]["history"]), (2, 1))
        self.assertEqual(strata["undetermined"]["n_incorrect"], 1)
        self.assertEqual(strata["shallow"]["n_incorrect"], 0)
        rows = {(r["group"], r["model"]): r for r in ev.metric_rows(ev.compute_stats(results))
                if r["metric"] == "fault_incorrect_recall"}
        self.assertEqual(rows[("shallow", "history")]["value"], "NA")
        self.assertEqual(rows[("inward", "history")]["denominator"], 0)
        self.assertEqual(rows[("both", "history")]["value"], "0.5")
        self.assertEqual(rows[("undetermined", "history")]["value"], "1.0")


# ---------------------------------------------------------------- decision

def cohort(n_people, history_better, *, controls_worse=True):
    """n_people each with eight reps; history is right on `history_better` more reps than current."""
    results = []
    for i in range(n_people):
        results += gain_person(f"p{i}", 4 + history_better, 4)
    return results


class DecisionTests(unittest.TestCase):
    def decide(self, results, arms=None):
        stats = ev.compute_stats(results, arms)
        return stats, ev.decide(stats)

    def with_controls_below(self, results):
        for x in results:
            if x["comparison_set"]:
                for m in ev.CONTROLS:
                    x["scores"][m] = (0.5, x["scores"]["current"][1])
        return results

    def test_supported(self):
        stats, d = self.decide(self.with_controls_below(cohort(6, 2)))
        self.assertEqual((d["outcome"], d["unmet"]), (ev.SUPPORTED, []))

    def test_supported_with_transitions(self):
        results = []
        for i in range(6):
            labels = [1, 0, 1, 0, 1, 0, 1, 0]  # alternating: every rep after the first is a transition
            for j, label in enumerate(labels):
                preds = right(label)
                preds["history"] = right(label)["history"]
                preds["current"] = right(label, j >= 3)["current"]  # current misses reps 4-6
                preds["history_only"] = preds["smoothed"] = right(label, j >= 4)["current"]
                results.append(synth_result(f"p{i}", 4 + j, label, preds))
        stats, d = self.decide(results)
        self.assertEqual(stats["test"]["n_nonzero"], 6)
        self.assertEqual(float(stats["test"]["p"]), 0.03125)
        self.assertEqual((d["outcome"], d["unmet"]), (ev.SUPPORTED, []))

    def test_no_observed_gain_six_paired_zero_mean(self):
        stats, d = self.decide(cohort(6, 0))
        self.assertEqual((stats["test"]["n_total"], stats["test"]["n_nonzero"]), (6, 0))
        self.assertEqual(stats["test"]["mean"], 0)
        self.assertEqual(d["outcome"], ev.NO_GAIN)

    def test_no_observed_gain_negative_mean(self):
        _, d = self.decide(cohort(6, -2))
        self.assertEqual(d["outcome"], ev.NO_GAIN)

    def test_inconclusive_with_too_few_people_and_unmet_list(self):
        _, d = self.decide(cohort(5, 2))
        self.assertEqual(d["outcome"], ev.INCONCLUSIVE)
        self.assertIn("at_least_6_nonzero_paired_differences", d["unmet"])
        self.assertTrue(d["interpretation"].startswith("This experiment measures chronological context"))

    def test_inconclusive_when_nobody_is_comparable(self):
        stats, d = self.decide([])
        self.assertEqual((d["outcome"], stats["test"]["p"]), (ev.INCONCLUSIVE, None))

    def test_pooled_gain_hides_a_directional_loss(self):
        results = []
        for i in range(6):  # alternating labels: label 0 reps are 1->0 transitions, label 1 reps are 0->1
            for j, label in enumerate([1, 0, 1, 0, 1, 0, 1, 0]):
                preds = right(label)
                if label == 0 and j in (1, 3):  # history loses 2 of 4 correct-to-incorrect hits
                    preds["history"] = right(label, False)["history"]
                if label == 1 and j in (2, 4, 6):  # current loses all three incorrect-to-correct hits
                    preds["current"] = right(label, False)["current"]
                results.append(synth_result(f"p{i}", 4 + j, label, preds))
        stats, d = self.decide(results)
        t = stats["transitions"]
        pooled = sum(e["hits"]["history"] - e["hits"]["current"] for e in t.values())
        self.assertGreater(pooled, 0)
        self.assertLess(t["correct_to_incorrect"]["hits"]["history"], t["correct_to_incorrect"]["hits"]["current"])
        self.assertNotEqual(d["outcome"], ev.SUPPORTED)
        self.assertIn("history_hits_at_least_current_correct_to_incorrect", d["unmet"])


# ---------------------------------------------------------------- outputs

class OutputFileTests(unittest.TestCase):
    def stats(self, results):
        return ev.compute_stats(results, {("p0", "s1"): "A"})

    def test_metrics_header_and_person_rows(self):
        stats = self.stats(cohort(6, 2))
        table = parse(ev.metrics_csv(stats))
        self.assertEqual(tuple(table[0]), ev.METRIC_COLUMNS)
        self.assertEqual(",".join(table[0]), "metric,model,group,person_id,numerator,denominator,value")
        rows = [dict(zip(table[0], r)) for r in table[1:]]
        person = [r for r in rows if r["metric"] == "balanced_accuracy" and r["person_id"] == "p0"]
        self.assertEqual(len(person), 4)
        self.assertTrue(all(r["group"] == "" for r in person))
        self.assertTrue(all(len(r) == 7 for r in rows))
        sched = [r for r in rows if r["metric"] == "transition_scheduled"]
        self.assertTrue(sched and all(r["numerator"] != "" for r in sched))
        self.assertEqual(next(r for r in rows if r["metric"] == "sign_flip_p_two_sided")["denominator"], "64")

    def test_blank_scheduled_without_arms(self):
        rows = ev.metric_rows(ev.compute_stats(cohort(6, 2)))
        self.assertTrue(all(r["numerator"] == "" for r in rows if r["metric"] == "transition_scheduled"))

    def test_plots_written_for_synthetic_and_empty(self):
        for results in (cohort(6, 2), []):
            stats = self.stats(results)
            for data in (ev.person_deltas_png(stats), ev.transitions_png(stats)):
                self.assertTrue(data.startswith(b"\x89PNG"))
        self.assertGreater(len(ev.person_deltas_png(self.stats(cohort(6, 2)))),
                           len(ev.person_deltas_png(self.stats([]))) // 4)

    def test_empty_case_draws_the_label_and_agg_backend(self):
        from matplotlib.figure import Figure
        seen = []
        real = Figure.add_subplot

        def spy(self, *a, **k):
            ax = real(self, *a, **k)
            seen.append(ax)
            return ax
        with mock.patch.object(Figure, "add_subplot", spy):
            ev.person_deltas_png(self.stats([]))
        texts = [t.get_text() for ax in seen for t in ax.texts]
        self.assertTrue(any("No comparable participants" in x for x in texts))
        import matplotlib
        self.assertNotIn("Qt", matplotlib.get_backend())

    def test_summary_carries_sentence_in_every_outcome(self):
        for results in (cohort(6, 0), cohort(5, 2), [], cohort(6, 2)):
            files = ev.build_outputs(results, {"x": "y"})
            summary = json.loads(files["summary.json"])
            self.assertEqual(summary["interpretation"], ev.INTERPRETATION)
            self.assertIn(summary["decision"], (ev.SUPPORTED, ev.NO_GAIN, ev.INCONCLUSIVE))
            self.assertEqual(summary["input_sha256"], {"x": "y"})
            self.assertEqual(sorted(summary["output_sha256"]),
                             sorted(n for n in ev.FINAL_FILES if n != "summary.json"))
            for name, digest in summary["output_sha256"].items():
                self.assertEqual(sha256_bytes(files[name]), digest)

    def test_publish_is_deterministic(self):
        a = ev.build_outputs(cohort(6, 2), {"x": "y"})
        b = ev.build_outputs(cohort(6, 2), {"x": "y"})
        self.assertEqual(a, b)



if __name__ == "__main__":
    unittest.main()
