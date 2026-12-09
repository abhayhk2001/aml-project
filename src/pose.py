"""Landmark sources: released REHAB26 arrays, local/public video extraction, FFprobe checks and overlays.

Every source yields float64 arrays of shape (frames, 33, 4) with channels
x_px, y_px, z, visibility. A frame without a detection is a row of NaN at its
own index.
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np

from src import ValidationError

POSE_SETTINGS = {
    "static_image_mode": False,
    "model_complexity": 1,
    "smooth_landmarks": False,
    "enable_segmentation": False,
    "min_detection_confidence": 0.5,
    "min_tracking_confidence": 0.5,
}
N_JOINTS = 33
NORMALIZED_RANGE = (-0.5, 1.5)
NORMALIZE_COMMAND = (
    "ffmpeg -i {src} -map 0:v:0 -vf fps=30 -c:v libx264 -pix_fmt yuv420p -an {dst}"
)
TIMING_TOLERANCE_S = 5e-4


# ---------------------------------------------------------------- released arrays

def load_npy_bytes(raw: bytes, member: str) -> np.ndarray:
    """Load a .npy payload with pickling disabled."""
    try:
        return np.load(io.BytesIO(raw), allow_pickle=False)
    except Exception as exc:  # numpy raises several types for bad payloads
        raise ValidationError(f"{member}: cannot load as a plain .npy array ({exc})") from None


def validate_released_array(arr: np.ndarray, member: str) -> np.ndarray:
    """Check dtype, shape, finiteness and the normalized-range guard."""
    if arr.dtype != np.float64:
        raise ValidationError(f"{member}: dtype {arr.dtype} must be float64")
    if arr.ndim != 3 or arr.shape[1:] != (N_JOINTS, 4):
        raise ValidationError(f"{member}: shape {arr.shape} must be (frames, 33, 4)")
    if not np.isfinite(arr).all():
        raise ValidationError(f"{member}: contains non-finite values")
    nonzero = ~np.all(arr == 0, axis=(1, 2))
    xy = arr[nonzero][..., :2]
    if xy.size and (xy.min() < NORMALIZED_RANGE[0] or xy.max() > NORMALIZED_RANGE[1]):
        raise ValidationError(
            f"{member}: x/y range [{xy.min():.3f}, {xy.max():.3f}] is outside the normalized range "
            f"{NORMALIZED_RANGE}; this looks like a pixel-unit array and must not be rescaled again")
    return arr


def released_to_pixels(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Rescale normalized x/y to pixels and turn all-zero frames into NaN rows."""
    if width <= 0 or height <= 0:
        raise ValidationError(f"invalid frame size {width}x{height}")
    out = np.array(arr, dtype=np.float64, copy=True)
    out[..., 0] *= width
    out[..., 1] *= height
    zero_frames = np.all(arr == 0, axis=(1, 2))
    out[zero_frames] = np.nan
    return out


# ---------------------------------------------------------------- FFprobe

def _default_run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def find_ffprobe() -> str:
    path = shutil.which("ffprobe")
    if path is None:
        raise ValidationError("ffprobe not found; install FFmpeg (brew install ffmpeg)")
    return path


def probe_video(path, *, ffprobe: str | None = None, run=None) -> dict:
    """Return timing, dimensions and rotation for one video. Commands are injectable."""
    path = Path(path)
    ffprobe = ffprobe or find_ffprobe()
    run = run or _default_run

    def call(args):
        proc = run([ffprobe, "-v", "error", *args])
        if proc.returncode != 0:
            raise ValidationError(f"{path}: ffprobe failed: {proc.stderr.strip()}")
        return proc.stdout

    info = json.loads(call(["-print_format", "json", "-show_streams", str(path)]))
    streams = info.get("streams", [])
    videos = [s for s in streams if s.get("codec_type") == "video"]
    video = videos[0] if videos else {}
    rotation = 0
    for side in video.get("side_data_list", []) or []:
        if "rotation" in side:
            rotation = int(side["rotation"])
    if not rotation and "rotate" in (video.get("tags") or {}):
        rotation = int(video["tags"]["rotate"])
    rot = abs(rotation) % 360
    coded_w, coded_h = int(video.get("width", 0)), int(video.get("height", 0))
    if rot in (90, 270):
        width, height = coded_h, coded_w
    else:
        width, height = coded_w, coded_h

    pts_raw = call(["-select_streams", "v:0", "-show_entries", "frame=pts_time",
                    "-of", "csv=p=0", str(path)]).split()
    times = []
    for token in pts_raw:
        token = token.rstrip(",")
        if token in ("N/A", ""):
            times = None
            break
        times.append(float(token))
    avg = video.get("avg_frame_rate", "")
    rate = video.get("r_frame_rate", "")
    if times is None or len(times) < 2:
        max_err = float("inf")
    else:
        diffs = np.diff(np.asarray(times))
        max_err = float(np.max(np.abs(diffs - 1.0 / 30.0)))
    constant = avg == "30/1" and rate == "30/1" and max_err <= TIMING_TOLERANCE_S
    version_out = run([ffprobe, "-version"])
    version = (version_out.stdout.splitlines() or ["unknown"])[0].strip()
    return {
        "path": str(path),
        "video_streams": len(videos),
        "avg_frame_rate": avg,
        "r_frame_rate": rate,
        "rotation": rotation,
        "coded_width": coded_w,
        "coded_height": coded_h,
        "width": width,
        "height": height,
        "frame_count": len(times) if times is not None else 0,
        "constant_30fps": bool(constant),
        "timing_max_error_s": None if max_err == float("inf") else max_err,
        "ffmpeg_version": version,
    }


def require_local_video(path, *, ffprobe: str | None = None, run=None) -> dict:
    """Reject local video that is not one upright constant-30-fps stream."""
    info = probe_video(path, ffprobe=ffprobe, run=run)
    problems = []
    if info["video_streams"] != 1:
        problems.append(f"{info['video_streams']} video streams (need 1)")
    if not info["constant_30fps"]:
        problems.append(f"timing is not constant 30 fps (avg {info['avg_frame_rate']}, "
                        f"max timing error {info['timing_max_error_s']} s)")
    if info["rotation"] != 0:
        problems.append(f"rotation metadata {info['rotation']} (need upright)")
    if problems:
        cmd = NORMALIZE_COMMAND.format(src=path, dst=str(Path(path).with_suffix(".norm.mp4")))
        raise ValidationError(
            f"{path}: " + "; ".join(problems) + f". Normalize before annotation: {cmd}")
    return info


# ---------------------------------------------------------------- extraction

def default_pose_factory(**settings):
    import mediapipe as mp  # imported lazily so tests need no MediaPipe

    return mp.solutions.pose.Pose(**settings)


def extract_landmarks(frames, width: int, height: int, pose_factory=None) -> np.ndarray:
    """Run one fresh tracker over BGR frames. Returns (n, 33, 4) pixel landmarks."""
    factory = pose_factory or default_pose_factory
    pose = factory(**POSE_SETTINGS)
    rows = []
    try:
        for frame in frames:
            if width is None or height is None:
                height, width = frame.shape[:2]
            rgb = np.ascontiguousarray(frame[..., ::-1])
            result = pose.process(rgb)
            lms = getattr(result, "pose_landmarks", None)
            if lms is None:
                rows.append(np.full((N_JOINTS, 4), np.nan))
                continue
            points = list(lms.landmark)
            if len(points) != N_JOINTS:
                raise ValidationError(f"pose returned {len(points)} landmarks, expected {N_JOINTS}")
            rows.append([[p.x * width, p.y * height, p.z, p.visibility] for p in points])
    finally:
        close = getattr(pose, "close", None)
        if callable(close):
            close()
    return np.asarray(rows, dtype=np.float64).reshape(-1, N_JOINTS, 4)


def extract_video(path, *, pose_factory=None) -> np.ndarray:
    """Decode the video sequentially and extract landmarks with the shared settings."""
    import cv2

    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValidationError(f"{path}: OpenCV cannot open the video")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def frames():
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame
        finally:
            cap.release()

    return extract_landmarks(frames(), width, height, pose_factory)


def read_frame(path, index: int) -> np.ndarray:
    """Return the BGR frame at a 0-based index."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValidationError(f"{path}: cannot decode frame {index}")
    return frame


# ---------------------------------------------------------------- overlays

LEG_JOINTS = {"hips": (23, 24), "knees": (25, 26), "ankles": (27, 28)}
LEG_COLORS = {"hips": "tab:blue", "knees": "tab:orange", "ankles": "tab:green"}


def _draw_legs(ax, lm_px: np.ndarray) -> None:
    for name, (left, right) in LEG_JOINTS.items():
        pts = lm_px[[left, right], :2]
        ax.scatter(pts[:, 0], pts[:, 1], s=28, c=LEG_COLORS[name], edgecolors="white", linewidths=0.6)
    for left, right in ((23, 25), (25, 27), (24, 26), (26, 28)):
        pts = lm_px[[left, right], :2]
        ax.plot(pts[:, 0], pts[:, 1], color="white", linewidth=1.2)


def _figure_png(fig) -> bytes:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    FigureCanvasAgg(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    return buf.getvalue()


def render_overlay(frame_bgr: np.ndarray, lm_px: np.ndarray, title: str) -> bytes:
    """One frame with hips, knees and ankles drawn on it, as PNG bytes."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(5, 8))
    ax = fig.add_subplot(111)
    ax.imshow(np.asarray(frame_bgr)[..., ::-1])
    if np.isfinite(lm_px[23:29, :2]).all():
        _draw_legs(ax, lm_px)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    return _figure_png(fig)


def render_landmark_grid(cells, row_labels, col_labels) -> bytes:
    """A category-by-frame-role grid. cells[r][c] is (frame, landmarks, note) or None."""
    from matplotlib.figure import Figure

    nrows, ncols = len(row_labels), len(col_labels)
    fig = Figure(figsize=(3.2 * ncols, 4.2 * nrows))
    for r in range(nrows):
        for c in range(ncols):
            ax = fig.add_subplot(nrows, ncols, r * ncols + c + 1)
            ax.axis("off")
            cell = cells[r][c]
            if cell is None:
                ax.text(0.5, 0.5, "no accepted example", ha="center", va="center", fontsize=9)
                continue
            frame, lm, note = cell
            ax.imshow(np.asarray(frame)[..., ::-1])
            _draw_legs(ax, lm)
            ax.set_title(note, fontsize=8)
            if c == 0:
                ax.text(-0.05, 0.5, row_labels[r], transform=ax.transAxes, rotation=90,
                        va="center", ha="right", fontsize=10)
    for c, label in enumerate(col_labels):
        fig.text((c + 0.5) / ncols, 0.985, label, ha="center", va="top", fontsize=10)
    fig.tight_layout(rect=(0.03, 0, 1, 0.96))
    return _figure_png(fig)


def write_public_overlays(audit: dict, reps, release_dir: Path, out_dir: Path) -> list:
    """One overlay per selected stream on the mid frame of its first rep. Returns written paths."""
    from src.data import atomic_publish  # local import: data imports pose at module load

    release_dir, out_dir = Path(release_dir), Path(out_dir)
    video_dir = release_dir / "videos" / "ex6"
    written: list = []
    pairs = []
    with zipfile.ZipFile(release_dir / "jointSequences-mediapipe.zip") as pz:
        for group in audit["groups"]:
            stream = group["stream"]
            if stream in written_streams(written):
                continue
            rec = audit["streams"][stream]
            first = min(
                (r for r in reps if r.video_id == group["video_id"] and r.orientation == group["orientation_deg"]),
                key=lambda r: r.rep_index,
            )
            mid = (first.first_frame + first.last_frame) // 2
            arr = validate_released_array(load_npy_bytes(pz.read(rec["released_member"]), rec["released_member"]),
                                          rec["released_member"])
            px = released_to_pixels(arr, rec["width"], rec["height"])
            frame = read_frame(video_dir / rec["video_file"], mid)
            title = f"{stream} rep {first.rep_index} frame {mid} (released pose)"
            target = out_dir / f"overlay_{stream}.png"
            pairs.append((target, render_overlay(frame, px[mid], title)))
            written.append(target)
    atomic_publish(pairs)
    return written


def written_streams(written: list) -> set:
    return {p.stem[len("overlay_"):] for p in written}
