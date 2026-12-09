"""Tests for src/pose.py: released-array rules, FFprobe parsing and the extractor, on fake inputs."""

import io
import json
import types
import unittest

import numpy as np

from src import ValidationError
from src import pose as pm


def fake_probe(width=1080, height=1920, rotation=0, times=None, avg="30/1", rate="30/1"):
    stream = {"codec_type": "video", "width": width, "height": height,
              "avg_frame_rate": avg, "r_frame_rate": rate}
    if rotation:
        stream["side_data_list"] = [{"rotation": rotation}]
    times = times if times is not None else [i / 30 for i in range(12)]
    pts = "\n".join(f"{t:.6f}" for t in times)

    def run(cmd):
        if "-version" in cmd:
            out = "ffprobe version 7.1 fake"
        elif "-show_streams" in cmd:
            out = json.dumps({"streams": [stream]})
        else:
            out = pts
        return types.SimpleNamespace(returncode=0, stdout=out, stderr="")

    return run


class ReleasedArrayTests(unittest.TestCase):
    def valid(self, frames=3):
        arr = np.zeros((frames, 33, 4))
        arr[:, :, 0] = 0.5
        arr[:, :, 1] = 0.25
        arr[:, :, 3] = 1.0
        return arr

    def test_wrong_dtype_is_rejected(self):
        with self.assertRaisesRegex(ValidationError, "m.npy: dtype float32"):
            pm.validate_released_array(self.valid().astype(np.float32), "m.npy")

    def test_wrong_shape_is_rejected(self):
        with self.assertRaisesRegex(ValidationError, r"shape \(3, 32, 4\)"):
            pm.validate_released_array(np.zeros((3, 32, 4)), "m.npy")

    def test_pixel_units_fail_the_range_guard(self):
        arr = self.valid()
        arr[0, 0, 0] = 540.0
        with self.assertRaisesRegex(ValidationError, "pixel-unit"):
            pm.validate_released_array(arr, "m.npy")

    def test_non_finite_is_rejected(self):
        arr = self.valid()
        arr[1, 2, 2] = np.nan
        with self.assertRaisesRegex(ValidationError, "non-finite"):
            pm.validate_released_array(arr, "m.npy")

    def test_pickle_is_not_loaded(self):
        buf = io.BytesIO()
        np.save(buf, np.array([{"a": 1}], dtype=object), allow_pickle=True)
        with self.assertRaisesRegex(ValidationError, "plain .npy"):
            pm.load_npy_bytes(buf.getvalue(), "m.npy")

    def test_rescaling_and_zero_rows_to_nan(self):
        arr = self.valid(frames=2)
        arr[1] = 0.0
        px = pm.released_to_pixels(arr, 1080, 1920)
        self.assertAlmostEqual(px[0, 0, 0], 540.0)
        self.assertAlmostEqual(px[0, 0, 1], 480.0)
        self.assertEqual(px[0, 0, 3], 1.0)           # visibility unscaled
        self.assertTrue(np.isnan(px[1]).all())        # zero row becomes missing at the same index
        self.assertFalse(np.isnan(px[0]).any())


class ProbeTests(unittest.TestCase):
    def test_constant_rotated_stream_swaps_dimensions(self):
        info = pm.probe_video("v.mp4", ffprobe="ffprobe", run=fake_probe(rotation=-90))
        self.assertEqual((info["width"], info["height"]), (1920, 1080))
        self.assertEqual((info["coded_width"], info["coded_height"]), (1080, 1920))
        self.assertTrue(info["constant_30fps"])
        self.assertEqual(info["frame_count"], 12)
        self.assertIn("ffprobe version 7.1", info["ffmpeg_version"])

    def test_variable_frame_rate_is_not_constant(self):
        times = [0.0, 0.033, 0.1, 0.133]
        info = pm.probe_video("v.mp4", ffprobe="ffprobe", run=fake_probe(times=times, avg="0/0"))
        self.assertFalse(info["constant_30fps"])

    def test_local_video_rejection_names_normalization_command(self):
        with self.assertRaisesRegex(ValidationError, "-map 0:v:0 -vf fps=30 -c:v libx264 -pix_fmt yuv420p -an"):
            pm.require_local_video("clip.mp4", ffprobe="ffprobe", run=fake_probe(times=[0, 0.1, 0.2]))

    def test_local_rotation_is_rejected(self):
        with self.assertRaisesRegex(ValidationError, "rotation metadata -90"):
            pm.require_local_video("clip.mp4", ffprobe="ffprobe", run=fake_probe(rotation=-90))

    def test_upright_constant_video_passes(self):
        info = pm.require_local_video("clip.mp4", ffprobe="ffprobe", run=fake_probe())
        self.assertEqual(info["rotation"], 0)


class FakePose:
    instances = []

    def __init__(self, **settings):
        self.settings = settings
        self.calls = 0
        self.closed = False
        FakePose.instances.append(self)

    def process(self, rgb):
        self.calls += 1
        self.last_shape = rgb.shape
        if self.calls == 2:  # second frame is undetected
            return types.SimpleNamespace(pose_landmarks=None)
        landmarks = [types.SimpleNamespace(x=0.5, y=0.25, z=0.1, visibility=0.9) for _ in range(33)]
        return types.SimpleNamespace(pose_landmarks=types.SimpleNamespace(landmark=landmarks))

    def close(self):
        self.closed = True


class ExtractorTests(unittest.TestCase):
    def setUp(self):
        FakePose.instances = []

    def frames(self, n):
        return [np.zeros((1920, 1080, 3), dtype=np.uint8) for _ in range(n)]

    def test_settings_and_nan_rows(self):
        lm = pm.extract_landmarks(self.frames(3), 1080, 1920, pose_factory=FakePose)
        self.assertEqual(lm.shape, (3, 33, 4))
        self.assertEqual(lm[0, 0, 0], 540.0)
        self.assertEqual(lm[0, 0, 1], 480.0)
        self.assertTrue(np.isnan(lm[1]).all())        # undetected frame keeps its index
        self.assertEqual(lm[2, 0, 0], 540.0)
        tracker = FakePose.instances[0]
        self.assertEqual(tracker.settings, pm.POSE_SETTINGS)
        self.assertEqual(tracker.settings["model_complexity"], 1)
        self.assertFalse(tracker.settings["smooth_landmarks"])
        self.assertFalse(tracker.settings["enable_segmentation"])
        self.assertTrue(tracker.closed)

    def test_fresh_tracker_per_video(self):
        pm.extract_landmarks(self.frames(2), 1080, 1920, pose_factory=FakePose)
        pm.extract_landmarks(self.frames(2), 1080, 1920, pose_factory=FakePose)
        self.assertEqual(len(FakePose.instances), 2)
        self.assertIsNot(FakePose.instances[0], FakePose.instances[1])

    def test_bgr_is_converted_to_rgb(self):
        frame = np.zeros((4, 6, 3), dtype=np.uint8)
        frame[..., 0] = 255  # blue channel in BGR
        seen = {}

        class Capture(FakePose):
            def process(self, rgb):
                seen["first"] = rgb[0, 0].tolist()
                return types.SimpleNamespace(pose_landmarks=None)

        pm.extract_landmarks([frame], 6, 4, pose_factory=Capture)
        self.assertEqual(seen["first"], [0, 0, 255])


class OverlayTests(unittest.TestCase):
    def test_overlay_and_grid_are_png(self):
        frame = np.zeros((200, 150, 3), dtype=np.uint8)
        lm = np.full((33, 4), 50.0)
        png = pm.render_overlay(frame, lm, "check")
        self.assertTrue(png.startswith(b"\x89PNG"))
        cells = [[(frame, lm, "note"), None, None], [None, None, None], [None, None, None]]
        grid = pm.render_landmark_grid(cells, ["correct", "shallow", "inward"],
                                       ["first valid", "bottom", "last valid"])
        self.assertTrue(grid.startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
