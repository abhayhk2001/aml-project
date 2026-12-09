"""Tests for src/features.py on synthetic stick figures and fixtures. No videos, zips or network are needed."""

import contextlib
import io
import json
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from src import ValidationError
from src import data as dmod
from src import features as f
from src import pose as pmod

# Pixel stick figures. Left joints have x < 500, right joints x > 500.
STAND = {11: (450, 100), 12: (550, 100), 23: (450, 300), 24: (550, 300),
         25: (450, 500), 26: (550, 500), 27: (450, 700), 28: (550, 700)}
# Bottom: hips at y=500, knees forward at y=600 (both knee angles 90, hip angles 45).
BOTTOM = {11: (450, 300), 12: (550, 300), 23: (450, 500), 24: (550, 500),
          25: (550, 600), 26: (450, 600), 27: (450, 700), 28: (550, 700)}


def frame(shape, vis=1.0, nan=False):
    out = np.zeros((33, 4))
    if nan:
        out[:] = np.nan
        return out
    for idx, (x, y) in shape.items():
        out[idx] = (x, y, 0.0, vis)
    return out


def rep_pose(n, bottoms=(5,), nan_frames=(), low_vis_frames=(), low_vis_joint=25):
    arr = np.stack([frame(BOTTOM if i in bottoms else STAND) for i in range(n)])
    for i in nan_frames:
        arr[i] = frame(STAND, nan=True)
    for i in low_vis_frames:
        arr[i, low_vis_joint, 3] = 0.4
    return arr


class GeometryTests(unittest.TestCase):
    def test_known_stick_figure_values(self):
        pose = rep_pose(11)
        score = f.score_rep(pose, 0, 10, 30)
        self.assertEqual(score["feature_status"], "ok")
        ft = score["features"]
        self.assertAlmostEqual(ft["knee_flex_max"], 90.0, places=9)
        self.assertAlmostEqual(ft["knee_flex_range"], 90.0, places=9)
        self.assertAlmostEqual(ft["hip_flex_max"], 45.0, places=9)
        self.assertAlmostEqual(ft["hip_flex_range"], 45.0, places=9)
        self.assertAlmostEqual(ft["torso_tilt_max"], 0.0, places=9)
        self.assertAlmostEqual(ft["hip_drop_range"], 1.0, places=9)        # q 2 down to 1
        self.assertAlmostEqual(ft["knee_ankle_ratio_min"], 1.0, places=9)
        self.assertAlmostEqual(ft["knee_ankle_ratio_bottom"], 1.0, places=9)
        self.assertAlmostEqual(ft["duration_seconds"], 11 / 30, places=9)
        self.assertAlmostEqual(ft["hip_above_knee_bottom"], 0.5, places=9)  # (600-500)/200
        self.assertAlmostEqual(ft["worst_inward_max"], 0.5, places=9)       # 100 px / T=200 on both sides
        self.assertAlmostEqual(ft["knee_descent_mean"], 0.0, places=9)
        self.assertAlmostEqual(ft["knee_ascent_mean"], 0.0, places=9)
        self.assertEqual(score["roles"], {"first valid": 0, "bottom": 5, "last valid": 10})
        self.assertEqual(list(ft), list(f.FEATURE_COLUMNS))

    def test_earliest_bottom_wins_ties(self):
        pose = rep_pose(12, bottoms=(5, 6))
        score = f.score_rep(pose, 0, 11, 30)
        self.assertEqual(score["roles"]["bottom"], 5)

    def test_equal_ankle_x_gives_zero_inward(self):
        pose = rep_pose(11)
        pose[:, 28, 0] = pose[:, 27, 0]  # both ankles at x=450 but still separated vertically
        pose[:, 28, 1] = 650
        span = pose[0:11]
        valid = f.valid_mask(span)
        feats, _, _ = f.compute_features(span, valid, 30, 11)
        self.assertIsNotNone(feats)
        self.assertEqual(feats["worst_inward_max"], 0.0)

    def test_phase_columns_always_present(self):
        feats, _, _ = f.compute_features(rep_pose(11), np.ones(11, bool), 30, 11)
        for name in f.PHASE_FEATURES:
            self.assertIn(name, feats)


class StatusTests(unittest.TestCase):
    def test_missing_bounds(self):
        s = f.score_rep(rep_pose(11), None, None)
        self.assertEqual((s["feature_status"], s["valid_frames"], s["total_frames"]),
                         ("missing_bounds", 0, None))

    def test_source_unusable_uses_span(self):
        s = f.score_rep(rep_pose(11), 0, 10, unusable=True)
        self.assertEqual((s["feature_status"], s["valid_frames"], s["total_frames"]),
                         ("source_unusable", 0, 11))

    def test_bounds_past_end_keep_span(self):
        s = f.score_rep(rep_pose(20), 15, 25)
        self.assertEqual((s["feature_status"], s["valid_frames"], s["total_frames"]),
                         ("frame_bounds_outside_source", 0, 11))

    def test_too_few_valid_frames(self):
        s = f.score_rep(rep_pose(11, nan_frames=(0, 1)), 0, 10)
        self.assertEqual(s["feature_status"], "too_few_valid_frames")

    def test_low_valid_fraction(self):
        pose = rep_pose(20, nan_frames=range(8, 16))   # 12 valid of 20 = 0.6
        s = f.score_rep(pose, 0, 19)
        self.assertEqual(s["feature_status"], "low_valid_fraction")

    def test_mixed_invalid_run_of_seven(self):
        pose = rep_pose(60, nan_frames=(10, 11, 12), low_vis_frames=(13, 14, 15, 16))
        s = f.score_rep(pose, 0, 59)
        self.assertEqual(s["feature_status"], "long_invalid_run")

    def test_no_two_phases(self):
        s = f.score_rep(rep_pose(11, bottoms=(1,)), 0, 10)
        self.assertEqual(s["feature_status"], "no_two_phases")


class HistoryTests(unittest.TestCase):
    def rows(self, statuses, label=1, eligible=1, annotation="ok"):
        out = {}
        for rep, status in statuses.items():
            key = ("pilot", "P", "r1", 0, "phone", rep)
            out[key] = {"feature_status": status, "raw_label": label, "target_eligible": eligible,
                        "annotation_status": annotation}
        return out

    def key(self, rep):
        return ("pilot", "P", "r1", 0, "phone", rep)

    def test_complete_window(self):
        rows = self.rows({1: "ok", 2: "ok", 3: "ok", 4: "ok"})
        self.assertEqual(f.history_window(rows, self.key(4)), (self.key(1), self.key(2), self.key(3)))

    def test_missing_pose_breaks_window(self):
        rows = self.rows({1: "ok", 2: "missing_bounds", 3: "ok", 4: "ok", 5: "ok"})
        self.assertIsNone(f.history_window(rows, self.key(4)))
        self.assertIsNone(f.history_window(rows, self.key(5)))

    def test_gap_is_never_bridged(self):
        rows = self.rows({1: "ok", 2: "ok", 4: "ok", 5: "ok"})  # rep 3 absent
        self.assertIsNone(f.history_window(rows, self.key(5)))

    def test_ambiguous_and_ineligible_predecessors_still_count(self):
        rows = self.rows({1: "ok", 2: "ok", 3: "ok", 4: "ok"}, label=None, eligible=0, annotation="ambiguous")
        self.assertIsNotNone(f.history_window(rows, self.key(4)))


class CsvTests(unittest.TestCase):
    def sample_rows(self):
        base = {c: None for c in f.COLUMNS}
        ok = dict(base, source="rehab26", person_id="Ann", recording_id="ex6_Ann", orientation_deg=20,
                  rep_index=4, camera_id="cam2", view_deg=25, start_frame=0, end_frame=10, fps=30,
                  raw_label=1, target_eligible=1, fault="none", annotation_status="ok",
                  feature_status="ok", valid_frames=11, total_frames=11)
        ok.update(f.score_rep(rep_pose(11), 0, 10)["features"])
        missing = dict(base, source="pilot", person_id="Ann", recording_id="r1", orientation_deg=0,
                       rep_index=1, camera_id="phone", view_deg=45, fps=30, target_eligible=0,
                       annotation_status="missing", feature_status="missing_bounds", valid_frames=0)
        return [ok, missing]

    def test_round_trip_is_exact(self):
        rows = self.sample_rows()
        data = f.rows_to_csv(rows)
        back = f.csv_to_rows(data, "features.csv")
        by_rep = {r["rep_index"]: r for r in back}
        for orig in rows:
            got = by_rep[orig["rep_index"]]
            for col in f.COLUMNS:
                self.assertEqual(got[col], orig[col], col)
        self.assertIsNone(by_rep[1]["total_frames"])
        self.assertIsNone(by_rep[1]["knee_flex_max"])

    def test_tampered_csv_is_rejected_by_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            derived = Path(tmp)
            data = f.rows_to_csv(self.sample_rows())
            (derived / "features.csv").write_bytes(data)
            qc = {"features_csv": {"sha256": dmod.sha256_bytes(data)}, "inputs": {}}
            (derived / "qc.json").write_text(json.dumps(qc))
            f.read_verified_features("final", derived_dir=derived)  # accepted as written
            (derived / "features.csv").write_bytes(data.replace(b"Ann", b"Bob", 1))
            with self.assertRaisesRegex(ValidationError, "features.csv: SHA-256 differs"):
                f.read_verified_features("final", derived_dir=derived)

    def test_stale_audit_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            derived = Path(tmp)
            audit = derived / "file_audit.json"
            audit.write_text('{"view_deg": 45}')
            data = f.rows_to_csv(self.sample_rows())
            (derived / "features.csv").write_bytes(data)
            qc = {"features_csv": {"sha256": dmod.sha256_bytes(data)},
                  "inputs": {dmod.rel_key(audit): dmod.sha256_file(audit)}}
            (derived / "qc.json").write_text(json.dumps(qc))
            with mock.patch.object(f, "AUDIT_PATH", audit):
                f.read_verified_features("public", derived_dir=derived)
                audit.write_text('{"view_deg": 55}')
                with self.assertRaisesRegex(ValidationError, "changed since features --split public"):
                    f.read_verified_features("public", derived_dir=derived)


def pilot_rows(n_valid_targets, categories=("correct", "shallow", "inward")):
    """Rows for reps 1-19. The first n_valid_targets of reps 4-19 are valid targets; others fail pose."""
    rows = []
    for rep in range(1, 20):
        valid_target = rep >= 4 and (rep - 3) <= n_valid_targets
        label, fault = 1, "none"
        if rep % 3 == 0:
            label, fault = 0, "shallow"
        if rep % 3 == 1:
            label, fault = 0, "inward"
        if rep == 2:
            label, fault = 1, "none"
        rows.append({
            "rep_index": rep, "annotation_status": "ok", "raw_label": label, "fault": fault,
            "feature_status": "ok" if (rep >= 4 and valid_target) or rep < 4 else "too_few_valid_frames",
            "history": ("h",) if valid_target else None, "target_eligible": 1,
            "person_id": "P", "recording_id": "r1", "orientation_deg": 0, "roles": None,
        })
    return rows


class PilotGateTests(unittest.TestCase):
    def test_fourteen_of_sixteen_passes(self):
        gate = f.pilot_gate(pilot_rows(14))
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["valid_targets"], 14)

    def test_thirteen_of_sixteen_fails_with_count(self):
        gate = f.pilot_gate(pilot_rows(13))
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["valid_targets"], 13)
        self.assertEqual(gate["of"], 16)

    def test_missing_category_is_named(self):
        rows = pilot_rows(16)
        for r in rows:
            if r["fault"] == "inward":
                r["fault"] = "shallow"
        gate = f.pilot_gate(rows)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["missing_categories"], ["inward"])


class CohortAndPreflightTests(unittest.TestCase):
    def target(self, person, label):
        return {"person_id": person, "target_eligible": 1, "feature_status": "ok",
                "history": ("h",), "raw_label": label, "fault": "none", "rep_index": 5,
                "annotation_status": "ok", "orientation_deg": 0}

    def test_floor_names_failing_person(self):
        rows = [self.target("A", 1)] * 4 + [self.target("A", 0)] * 4 + \
               [self.target("B", 1)] * 4 + [self.target("B", 0)] * 3
        floor = f._cohort_floor(rows)
        self.assertFalse(floor["passed"])
        self.assertEqual(floor["failing_people"], ["B"])
        self.assertTrue(floor["per_person"]["A"]["pass"])

    def test_preflight_counts_one_class_person(self):
        rows = [self.target("A", 1)] * 3 + [self.target("A", 0)] * 3 + [self.target("B", 1)] * 3
        pf = f._preflight(rows)
        self.assertEqual(pf["people_with_both_classes"], 1)
        self.assertEqual(pf["per_person_complete_windows_reps_4_19"]["B"], {"correct": 3, "incorrect": 0})


SCHEDULE_HEADER = ("person_id,recording_id,rep_index,start_frame,end_frame,instructed_label,"
                   "instructed_fault,observed_label,observed_fault,annotation_status")


def schedule_reps_csv(recording="r1"):
    labels = dmod.ARM_LABELS["A"]
    rows, k = [], 0
    for i, label in enumerate(labels, start=1):
        if label == 1:
            fault, obs = "none", "1,none"
        else:
            fault = "shallow" if k % 2 == 0 else "inward"
            obs = f"0,{fault}"
            k += 1
        start = (i - 1) * 30
        rows.append(f"P01,{recording},{i},{start},{start + 10},{label},{fault},{obs},ok")
    return SCHEDULE_HEADER + "\n" + "\n".join(rows) + "\n"


class CaptureLockTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.local = self.root / "local"
        self.final = self.local / "final"
        self.final.mkdir(parents=True)
        self.derived = self.root / "derived" / "final"
        self.derived.mkdir(parents=True)
        (self.final / "clip.mp4").write_bytes(b"video")
        (self.final / "sessions.csv").write_text(
            "person_id,recording_id,video_file,fps,view_deg,sequence_arm,first_fault\n"
            "P01,r1,clip.mp4,30,45,A,shallow\n")
        (self.final / "reps.csv").write_text(schedule_reps_csv())
        self.write_qc()
        self.patches = [mock.patch.object(f, "LOCAL_DIR", self.local),
                        mock.patch.object(f, "DERIVED_DIR", self.root / "derived")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self._tmp.cleanup()

    def write_qc(self):
        data = f.rows_to_csv([])
        (self.derived / "features.csv").write_bytes(data)
        inputs = {dmod.rel_key(self.final / "sessions.csv"): dmod.sha256_file(self.final / "sessions.csv"),
                  dmod.rel_key(self.final / "reps.csv"): dmod.sha256_file(self.final / "reps.csv"),
                  dmod.rel_key(self.final / "clip.mp4"): dmod.sha256_file(self.final / "clip.mp4")}
        qc = {"features_csv": {"sha256": dmod.sha256_bytes(data)}, "inputs": inputs}
        (self.derived / "qc.json").write_text(json.dumps(qc))

    def test_create_rerun_and_changed_manifest(self):
        lock = self.final / "capture_lock.json"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(f.lock_capture(), 0)
        first = lock.read_bytes()
        self.assertEqual(json.loads(first)["files"][dmod.rel_key(self.final / "reps.csv")],
                         dmod.sha256_file(self.final / "reps.csv"))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(f.lock_capture(), 0)
        self.assertEqual(lock.read_bytes(), first)

        (self.final / "reps.csv").write_text(schedule_reps_csv(recording="r2"))
        with self.assertRaisesRegex(ValidationError, "reps.csv"):
            f.lock_capture()
        self.assertEqual(lock.read_bytes(), first)

    def test_stale_qc_refuses_lock(self):
        (self.final / "clip.mp4").write_bytes(b"changed video")
        with self.assertRaisesRegex(ValidationError, "clip.mp4 changed since"):
            f.lock_capture()
        self.assertFalse((self.final / "capture_lock.json").exists())


# ---------------------------------------------------------------- end-to-end runs

def fake_ffprobe(width=1080, height=1920):
    stream = {"codec_type": "video", "width": width, "height": height,
              "avg_frame_rate": "30/1", "r_frame_rate": "30/1"}
    pts = "\n".join(f"{i / 30:.6f}" for i in range(600))

    def run(cmd):
        if "-version" in cmd:
            out = "ffprobe version fake"
        elif "-show_streams" in cmd:
            out = json.dumps({"streams": [stream]})
        else:
            out = pts
        return types.SimpleNamespace(returncode=0, stdout=out, stderr="")

    return run


class PilotRunTests(unittest.TestCase):
    def test_pilot_run_writes_gate_panel_and_qc(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local = root / "local"
            pilot = local / "pilot"
            pilot.mkdir(parents=True)
            (pilot / "clip.mp4").write_bytes(b"video")
            (pilot / "sessions.csv").write_text(
                "person_id,recording_id,video_file,fps,view_deg,sequence_arm,first_fault\n"
                "P01,r1,clip.mp4,30,45,A,shallow\n")
            (pilot / "reps.csv").write_text(schedule_reps_csv())
            pose = np.full((19 * 30 + 10, 33, 4), np.nan)
            for i in range(19):
                for t in range(11):
                    pose[i * 30 + t] = frame(BOTTOM if t == 5 else STAND)
            with mock.patch.object(f, "LOCAL_DIR", local), \
                    mock.patch.object(f, "DERIVED_DIR", root / "derived"), \
                    mock.patch.object(pmod, "require_local_video", return_value={"ffmpeg_version": "fake"}), \
                    mock.patch.object(pmod, "extract_video", return_value=pose), \
                    mock.patch.object(pmod, "read_frame", return_value=np.zeros((200, 200, 3), np.uint8)):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(f._run_local("pilot"), 0)
            self.assertIn("pilot gate PASSED", out.getvalue())
            qc = json.loads((root / "derived" / "pilot" / "qc.json").read_text())
            self.assertTrue(qc["pilot_gate"]["passed"])
            self.assertEqual(qc["pilot_gate"]["valid_targets"], 16)
            self.assertTrue((root / "derived" / "pilot" / "landmark_check.png").read_bytes().startswith(b"\x89PNG"))
            self.assertEqual(len(f.read_verified_features("pilot", derived_dir=root / "derived" / "pilot")), 19)

    def test_pilot_rejects_two_takes(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot = Path(tmp) / "pilot"
            pilot.mkdir()
            (pilot / "a.mp4").write_bytes(b"x")
            (pilot / "b.mp4").write_bytes(b"x")
            (pilot / "sessions.csv").write_text(
                "person_id,recording_id,video_file,fps,view_deg,sequence_arm,first_fault\n"
                "P01,r1,a.mp4,30,45,A,shallow\nP01,r2,b.mp4,30,45,B,inward\n")
            with mock.patch.object(f, "LOCAL_DIR", Path(tmp)):
                with self.assertRaisesRegex(ValidationError, "exactly one active take"):
                    f._run_local("pilot")


class PublicRunTests(unittest.TestCase):
    def test_public_run_from_synthetic_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            release = root / "release"
            release.mkdir()
            lines = ["video_id;exercise_id;exercise_subtype;person;repetition_number;first_frame;"
                     "last_frame;person_orientation;correctness_score;error_description;additional_errors"]
            for i in range(1, 7):
                score = 1 if i % 2 else 5
                primary = "" if score == 1 else "ERR_SHALLOW_SQUAT"
                lines.append(f"ex6_Ann;6;;Ann;{i};{i * 20};{i * 20 + 10};20;{score};{primary};")
            (release / "Segmentation.csv").write_text("\n".join(lines) + "\n")
            (release / "Segmentation.txt").write_text("s\n")
            (release / "Error_types.csv").write_text("e\n")
            (release / "joint_names.txt").write_text(
                "\n".join(f"{i}: {n}" for i, n in enumerate(dmod.JOINT_NAMES)) + "\n")
            with zipfile.ZipFile(release / "videos.zip", "w") as zf:
                zf.writestr("videos/ex6/ex6_Ann_cam2.mp4", b"mp4")
            # Normalized pose array: pixel stick figures divided by 1080 and 1920.
            arr = np.zeros((6 * 20 + 20, 33, 4))
            for i in range(1, 7):
                for t in range(11):
                    px = frame(BOTTOM if t == 5 else STAND)
                    arr[i * 20 + t] = px
            arr[..., 0] /= 1080.0
            arr[..., 1] /= 1920.0
            buf = io.BytesIO()
            np.save(buf, arr)
            with zipfile.ZipFile(release / "jointSequences-mediapipe.zip", "w") as zf:
                zf.writestr("mediapipe/ex6/ex6_Ann_cam2_2d.npy", buf.getvalue())

            md5s = {n: dmod.md5_file(release / n) for n in
                    list(dmod.TEXT_FILES) + ["videos.zip", "jointSequences-mediapipe.zip"]}
            reps = dmod.parse_segmentation(release / "Segmentation.csv")
            counts = dmod.annotation_counts(reps)
            audit, _ = dmod.build_audit(release, 45, "released", md5s=md5s, expected=counts,
                                        video_dir=root / "videos", ffprobe_run=fake_ffprobe())
            audit_path = root / "results" / "public" / "file_audit.json"
            audit_path.parent.mkdir(parents=True)
            audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True))

            derived = root / "derived"
            with mock.patch.dict(dmod.RELEASE_MD5, md5s), \
                    mock.patch.object(f, "PUBLIC_DIR", release), \
                    mock.patch.object(f, "AUDIT_PATH", audit_path), \
                    mock.patch.object(f, "DERIVED_DIR", derived):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(f._run_public(), 0)
                    rows = f.read_verified_features("public", derived_dir=derived / "public")
            self.assertIn("cohort floor FAILED: Ann", out.getvalue())
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(r["feature_status"] == "ok" for r in rows))
            self.assertEqual(sum(1 for r in rows if r["camera_id"] == "cam2"), 6)
            qc = json.loads((derived / "public" / "qc.json").read_text())
            self.assertEqual(qc["cohort_floor"]["failing_people"], ["Ann"])


if __name__ == "__main__":
    unittest.main()
