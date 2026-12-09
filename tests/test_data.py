"""Tests for src/data.py on synthetic fixtures: no videos, release files or network are needed."""

import contextlib
import hashlib
import io
import json
import os
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from src import ValidationError
from src import data as d

HEADER = "video_id;exercise_id;exercise_subtype;person;repetition_number;first_frame;last_frame;person_orientation;correctness_score;error_description;additional_errors"


def seg_line(video="ex6_Ann", rep=1, first=0, last=10, orient=0, score=1, primary="", additional="", ex="6", person="Ann"):
    return f"{video};{ex};;{person};{rep};{first};{last};{orient};{score};{primary};{additional}"


def write_segmentation(path, lines):
    path.write_text("\n".join([HEADER, *lines]) + "\n", encoding="utf-8")
    return path


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class HashingTests(TempDirTest):
    def test_known_bytes(self):
        path = self.tmp / "abc.bin"
        path.write_bytes(b"abc")
        self.assertEqual(d.md5_file(path), hashlib.md5(b"abc").hexdigest())
        self.assertEqual(d.sha256_file(path), hashlib.sha256(b"abc").hexdigest())
        self.assertEqual(d.sha256_bytes(b""), hashlib.sha256(b"").hexdigest())

    def test_interrupted_publish_leaves_previous_files_intact(self):
        first, second = self.tmp / "a.txt", self.tmp / "b.txt"
        first.write_text("old a")
        second.write_text("old b")
        real_replace = os.replace
        calls = []

        def flaky(src, dst):
            calls.append(dst)
            if len(calls) == 2:
                raise OSError("interrupted")
            return real_replace(src, dst)

        with mock.patch("src.data.os.replace", side_effect=flaky):
            with self.assertRaises(OSError):
                d.atomic_publish([(first, b"new a"), (second, b"new b")])
        self.assertEqual(first.read_text(), "new a")   # replaced before the interruption
        self.assertEqual(second.read_text(), "old b")  # untouched
        self.assertFalse(any(p.name.startswith(".tmp-") for p in self.tmp.iterdir()))

    def test_failure_while_staging_touches_nothing(self):
        target = self.tmp / "x.json"
        target.write_text("old")
        with mock.patch("src.data.os.replace", side_effect=OSError("boom")):
            with self.assertRaises(OSError):
                d.atomic_publish([(target, b"new")])
        self.assertEqual(target.read_text(), "old")


class SegmentationTests(TempDirTest):
    def test_rows_for_other_exercises_are_skipped(self):
        path = write_segmentation(self.tmp / "s.csv", [
            seg_line(rep=1, score=1),
            seg_line(video="ex1_Ann", ex="1", rep=1, score=1),
        ])
        reps = d.parse_segmentation(path)
        self.assertEqual([r.rep_index for r in reps], [1])

    def test_invalid_rows_name_the_key(self):
        cases = {
            "orientation": (seg_line(orient=15, score=1), "orientation 15"),
            "score": (seg_line(score=3), "correctness_score 3"),
            "bounds": (seg_line(first=20, last=10), "rep ('ex6_Ann', 0, 1)"),
        }
        for name, (line, message) in cases.items():
            with self.subTest(name=name):
                path = write_segmentation(self.tmp / f"{name}.csv", [line])
                with self.assertRaisesRegex(ValidationError, message.replace("(", r"\(").replace(")", r"\)")):
                    d.parse_segmentation(path)

    def test_duplicate_key_is_rejected(self):
        path = write_segmentation(self.tmp / "dup.csv", [seg_line(rep=1), seg_line(rep=1)])
        with self.assertRaisesRegex(ValidationError, "duplicate rep key"):
            d.parse_segmentation(path)

    def test_other_fault_rep_is_context_only(self):
        path = write_segmentation(self.tmp / "o.csv", [
            seg_line(rep=1, score=5, primary="ERR_LIFTED_HEELS"),
        ])
        rep = d.parse_segmentation(path)[0]
        self.assertFalse(rep.eligible)
        self.assertEqual(rep.fault, "other")
        self.assertEqual(rep.label, 0)

    def test_additional_code_only_match(self):
        path = write_segmentation(self.tmp / "a.csv", [
            seg_line(rep=1, score=5, primary="ERR_LIFTED_HEELS", additional="ERR_KNEES_INSIDE, ERR_BENT_ARM"),
        ])
        rep = d.parse_segmentation(path)[0]
        self.assertTrue(rep.eligible)
        self.assertEqual(rep.fault, "inward")
        self.assertEqual(rep.match_source, "additional")

    def test_intended_match_and_both_sources(self):
        path = write_segmentation(self.tmp / "m.csv", [
            seg_line(rep=1, score=5, primary="ERR_SHALLOW_SQUAT"),
            seg_line(rep=2, score=5, primary="ERR_SHALLOW_SQUAT", additional="ERR_KNEES_INSIDE"),
        ])
        first, second = d.parse_segmentation(path)
        self.assertEqual((first.fault, first.match_source), ("shallow", "intended"))
        self.assertEqual((second.fault, second.match_source), ("both", "both"))

    def test_joint_order_mismatch_names_index(self):
        path = self.tmp / "joint_names.txt"
        lines = [f"{i}: {name}" for i, name in enumerate(d.JOINT_NAMES)]
        lines[5] = "5: wrong_name"
        path.write_text("\n".join(lines))
        with self.assertRaisesRegex(ValidationError, "joint index 5"):
            d.check_joint_order(path)


class CameraTests(unittest.TestCase):
    def test_orientation_20(self):
        self.assertEqual(d.select_camera(20, 45), 2)
        self.assertEqual(d.select_camera(20, 55), 3)

    def test_tie_goes_to_lower_camera(self):
        # o=45: cam1 view -45 and cam3 view +45 are equally far from 45 degrees.
        self.assertEqual(d.select_camera(45, 45), 1)

    def test_group_cameras_one_entry_per_group(self):
        reps = [
            d.SquatRep("ex6_Ann", "Ann", 20, i, 0, 10, 1, 1, "", (), True, "none", "")
            for i in range(1, 4)
        ] + [d.SquatRep("ex6_Ann", "Ann", 0, 1, 0, 10, 1, 1, "", (), True, "none", "")]
        chosen = d.group_cameras(reps, 45)
        # o=0: cam2 views at exactly 45 degrees; o=20: cam2 views at 25 degrees.
        self.assertEqual(chosen, {("ex6_Ann", 0): (2, 45), ("ex6_Ann", 20): (2, 25)})


class CountTests(unittest.TestCase):
    def test_mismatch_reports_expected_and_observed(self):
        expected = dict(d.EXPECTED_COUNTS, raw_reps=5)
        counts = {k: v for k, v in d.EXPECTED_COUNTS.items()}
        counts["raw_reps"] = 4
        with self.assertRaisesRegex(ValidationError, "raw_reps: expected 5, observed 4"):
            d.check_counts(counts, expected)


class BuildAuditTests(TempDirTest):
    """A synthetic release with the same layout as the real one."""

    def make_release(self, lines):
        release = self.tmp / "release"
        release.mkdir()
        write_segmentation(release / "Segmentation.csv", lines)
        (release / "Segmentation.txt").write_text("semantics\n")
        (release / "Error_types.csv").write_text("x\n")
        (release / "joint_names.txt").write_text(
            "\n".join(f"{i}: {n}" for i, n in enumerate(d.JOINT_NAMES)) + "\n")
        videos = release / "videos.zip"
        with zipfile.ZipFile(videos, "w") as zf:
            zf.writestr("videos/ex6/ex6_Ann_cam2.mp4", b"fake mp4 bytes")
        pose_zip = release / "jointSequences-mediapipe.zip"
        arr = np.zeros((3, 33, 4))
        import io as _io
        buf = _io.BytesIO()
        np.save(buf, arr)
        with zipfile.ZipFile(pose_zip, "w") as zf:
            zf.writestr("mediapipe/ex6/ex6_Ann_cam2_2d.npy", buf.getvalue())
        md5s = {name: d.md5_file(release / name) for name in
                list(d.TEXT_FILES) + ["videos.zip", "jointSequences-mediapipe.zip"]}
        return release, md5s

    def fake_ffprobe(self, width=1080, height=1920, rotation=0):
        streams = {"streams": [{"codec_type": "video", "width": width, "height": height,
                                "avg_frame_rate": "30/1", "r_frame_rate": "30/1",
                                **({"side_data_list": [{"rotation": rotation}]} if rotation else {})}]}
        pts = "\n".join(f"{i / 30:.6f}" for i in range(12))

        def run(cmd):
            if "-version" in cmd:
                out = "ffprobe version 7.0 fake"
            elif "-show_streams" in cmd:
                out = json.dumps(streams)
            else:
                out = pts
            return types.SimpleNamespace(returncode=0, stdout=out, stderr="")

        return run

    def test_build_audit_records_dimensions_and_member_hashes(self):
        lines = [seg_line(video="ex6_Ann", rep=i, first=i * 20, last=i * 20 + 10, orient=20,
                          score=1 if i % 2 else 5, primary="" if i % 2 else "ERR_SHALLOW_SQUAT")
                 for i in range(1, 4)]
        release, md5s = self.make_release(lines)
        reps = d.parse_segmentation(release / "Segmentation.csv")
        counts = d.annotation_counts(reps)
        expected = {k: counts[k] for k in d.EXPECTED_COUNTS}
        audit, _ = d.build_audit(release, 45, "released", md5s=md5s, expected=expected,
                                 video_dir=self.tmp / "videos", ffprobe="ffprobe",
                                 ffprobe_run=self.fake_ffprobe(rotation=-90))
        stream = audit["streams"]["ex6_Ann_cam2"]
        self.assertEqual((stream["width"], stream["height"]), (1920, 1080))  # rotation swaps dims
        self.assertEqual(stream["frame_count"], 12)
        self.assertEqual(stream["released_member"], "mediapipe/ex6/ex6_Ann_cam2_2d.npy")
        self.assertEqual(len(stream["video_sha256"]), 64)
        self.assertEqual(audit["groups"][0]["camera_id"], "cam2")
        self.assertEqual(audit["groups"][0]["signed_view_deg"], 25)
        self.assertIn("normalized", audit["format_deviation"])

    def test_mismatched_counts_write_no_audit(self):
        release, md5s = self.make_release([seg_line(rep=1, score=1)])
        with self.assertRaisesRegex(ValidationError, "raw_reps: expected 554, observed 1"):
            d.build_audit(release, 45, "released", md5s=md5s, video_dir=self.tmp / "v",
                          ffprobe="ffprobe", ffprobe_run=self.fake_ffprobe())

    def test_checksum_mismatch_names_the_file(self):
        release, md5s = self.make_release([seg_line(rep=1, score=1)])
        (release / "Error_types.csv").write_text("changed\n")
        with self.assertRaisesRegex(ValidationError, "Error_types.csv: MD5"):
            d.build_audit(release, 45, "released", md5s=md5s, video_dir=self.tmp / "v",
                          ffprobe="ffprobe", ffprobe_run=self.fake_ffprobe())


class ManifestTests(TempDirTest):
    def split_dir(self, arm="A", first_fault="shallow", sessions_rows=None, reps_rows=None):
        split = Path(tempfile.mkdtemp(dir=self.tmp)) / "pilot"
        split.mkdir()
        (split / "clip.mp4").write_bytes(b"x")
        header = "person_id,recording_id,video_file,fps,view_deg,sequence_arm,first_fault"
        rows = sessions_rows if sessions_rows is not None else [f"P01,r1,clip.mp4,30,45,{arm},{first_fault}"]
        (split / "sessions.csv").write_text("\n".join([header, *rows]) + "\n")
        self.write_reps(split, reps_rows)
        return split

    def schedule_rows(self, arm="A", first_fault="shallow", recording="r1"):
        labels = d.ARM_LABELS[arm]
        other = "inward" if first_fault == "shallow" else "shallow"
        rows, k = [], 0
        for i, label in enumerate(labels, start=1):
            if label == 1:
                fault = "none"
                obs = (1, "none")
            else:
                fault = first_fault if k % 2 == 0 else other
                k += 1
                obs = (0, fault)
            start = (i - 1) * 30
            rows.append(f"P01,{recording},{i},{start},{start + 20},{label},{fault},{obs[0]},{obs[1]},ok")
        return rows

    def write_reps(self, split, rows):
        header = ("person_id,recording_id,rep_index,start_frame,end_frame,instructed_label,"
                  "instructed_fault,observed_label,observed_fault,annotation_status")
        body = rows if rows is not None else self.schedule_rows()
        (split / "reps.csv").write_text("\n".join([header, *body]) + "\n")

    def load(self, split):
        sessions = d.read_sessions(split)
        return d.read_reps(split, sessions)

    def test_valid_manifest_loads(self):
        split = self.split_dir()
        self.assertEqual(len(self.load(split)), 19)

    def test_absolute_and_escaping_paths_are_rejected(self):
        for video in ("/etc/passwd", "../outside.mp4"):
            with self.subTest(video=video):
                split = self.split_dir(sessions_rows=[f"P01,r1,{video},30,45,A,shallow"])
                with self.assertRaisesRegex(ValidationError, "relative path inside"):
                    d.read_sessions(split)

    def test_duplicate_session_and_wrong_fps(self):
        split = self.split_dir(sessions_rows=["P01,r1,clip.mp4,30,45,A,shallow",
                                              "P01,r1,clip.mp4,30,45,A,shallow"])
        with self.assertRaisesRegex(ValidationError, "duplicate session P01/r1"):
            d.read_sessions(split)
        split = self.split_dir(sessions_rows=["P02,r1,clip.mp4,25,45,A,shallow"])
        with self.assertRaisesRegex(ValidationError, "fps is 25"):
            d.read_sessions(split)

    def test_missing_scheduled_rep(self):
        rows = self.schedule_rows()[:-1]
        split = self.split_dir(reps_rows=rows)
        with self.assertRaisesRegex(ValidationError, "no row for rep index 19"):
            self.load(split)

    def test_overlapping_bounds_name_both_keys(self):
        rows = self.schedule_rows()
        rows[1] = rows[1].replace(",30,50,", ",10,40,")
        split = self.split_dir(reps_rows=rows)
        with self.assertRaisesRegex(ValidationError, r"P01/r1/2 overlaps rep P01/r1/1"):
            self.load(split)

    def test_ambiguous_with_observed_label_is_rejected(self):
        rows = self.schedule_rows()
        rows[0] = "P01,r1,1,0,20,0,shallow,0,shallow,ambiguous"
        split = self.split_dir(reps_rows=rows)
        with self.assertRaisesRegex(ValidationError, "P01/r1/1 must have blank observed fields"):
            self.load(split)

    def test_missing_with_bounds_is_rejected(self):
        rows = self.schedule_rows()
        rows[0] = "P01,r1,1,0,20,1,none,,,missing"
        split = self.split_dir(reps_rows=rows)
        with self.assertRaisesRegex(ValidationError, "missing rep P01/r1/1 must have blank bounds"):
            self.load(split)

    def test_wrong_arm_label_is_rejected(self):
        rows = self.schedule_rows()
        rows[0] = "P01,r1,1,0,20,1,none,1,none,ok"  # arm A starts with 0
        split = self.split_dir(reps_rows=rows)
        with self.assertRaisesRegex(ValidationError, "does not match arm A"):
            self.load(split)

    def test_repeated_fault_breaks_alternation(self):
        rows = self.schedule_rows()
        # Rep 2 is the second instructed 0 and must be inward after shallow.
        rows[1] = rows[1].replace(",0,inward,0,inward,ok", ",0,shallow,0,shallow,ok")
        split = self.split_dir(reps_rows=rows)
        with self.assertRaisesRegex(ValidationError, "breaks alternation"):
            self.load(split)

    def test_label_mismatch_and_ok_fault_rules(self):
        rows = self.schedule_rows()
        rows[4] = "P01,r1,5,120,140,1,none,1,shallow,ok"  # correct but fault not none
        split = self.split_dir(reps_rows=rows)
        with self.assertRaisesRegex(ValidationError, "P01/r1/5 is correct"):
            self.load(split)


if __name__ == "__main__":
    unittest.main()
