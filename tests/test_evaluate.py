"""Tests for src/evaluate.py on synthetic data. No videos, derived artifacts or real freeze are needed."""

import csv
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src import ValidationError
from src import evaluate as ev
from src import features as f
from src import train as t
from src.data import sha256_bytes, sha256_file
from tests.test_train import COLS, make_project, synth_rows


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

    def test_staging_writes_only_to_the_staging_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            staging = Path(tmp) / "stage"
            ev.write_staging(self.results, staging)
            self.assertEqual(sorted(p.name for p in staging.iterdir()), ["coverage.csv", "predictions.csv"])
            self.assertFalse((Path(tmp) / "results" / "final").exists())
        self.assertFalse((Path(f.ROOT) / "results" / "final").exists())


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

    def test_run_stages_outputs_only(self):
        staging = self.root / "stage"
        self.assertEqual(ev.run(root=self.root, staging_dir=staging), 0)
        self.assertEqual(sorted(p.name for p in staging.iterdir()), ["coverage.csv", "predictions.csv"])
        self.assertFalse((self.root / "results" / "final").exists())

    def test_run_fails_before_loading_when_tampered(self):
        bundle = self.freeze_dir / "bundle.pkl"
        bundle.write_bytes(b"not a pickle")
        with self.assertRaises(ValidationError):
            ev.run(root=self.root, staging_dir=self.root / "stage")
        self.assertEqual(self.loads, [])
        self.assertFalse((self.root / "stage").exists())


if __name__ == "__main__":
    unittest.main()
