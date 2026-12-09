"""Per-rep features, quality status, the shared history lookup, features.csv/qc.json, the pilot gate and the capture lock.

Usage: `run(args)` for `features --split {pilot,public,final}`, and `lock_capture()`
for `--lock-capture`. Readers use `read_verified_features(split)`, which checks
the CSV hash and the audit hash against qc.json.
"""

from __future__ import annotations

import csv
import io
import json
import os
import platform
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib import metadata

import numpy as np

from src import ValidationError
from src import data as dmod
from src import pose as pmod
from src.data import (
    AUDIT_PATH, DERIVED_DIR, FPS, LOCAL_DIR, PUBLIC_DIR, ROOT, atomic_publish,
    rel_key, sha256_bytes, sha256_file,
)

LANDMARK_IDX = (11, 12, 23, 24, 25, 26, 27, 28)  # S(L,R) H K A
VIS_MIN = 0.5
MIN_TORSO_PX = 1.0
MIN_SEP_FRACTION = 0.05
MIN_VECTOR_PX = 1.0
MIN_VALID = 10
MIN_VALID_FRACTION = 0.80
MAX_INVALID_RUN = 6
MIN_PHASE_FRAMES = 3
FLOOR_PER_CLASS = 4
GATE_REQUIRED, GATE_OF = 14, 16
GATE_REPS = range(4, 20)
SOURCE_PUBLIC = "rehab26"
CATEGORIES = ("correct", "shallow", "inward")
FRAME_ROLES = ("first valid", "bottom", "last valid")

BASE_FEATURES = (
    "knee_flex_max", "knee_flex_range", "hip_flex_max", "hip_flex_range",
    "torso_tilt_max", "torso_tilt_mean", "hip_drop_range",
    "knee_ankle_ratio_min", "knee_ankle_ratio_bottom", "duration_seconds",
    "hip_above_knee_bottom", "worst_inward_max",
)
PHASE_FEATURES = (
    "knee_descent_mean", "knee_ascent_mean", "hip_descent_mean", "hip_ascent_mean",
    "torso_descent_mean", "torso_ascent_mean",
)
FEATURE_COLUMNS = BASE_FEATURES + PHASE_FEATURES
KEY_COLUMNS = ("source", "person_id", "recording_id", "orientation_deg", "rep_index")
META_COLUMNS = (
    "camera_id", "view_deg", "start_frame", "end_frame", "fps", "raw_label",
    "target_eligible", "fault", "annotation_status",
)
STATUS_COLUMNS = ("feature_status", "valid_frames", "total_frames")
COLUMNS = KEY_COLUMNS + META_COLUMNS + STATUS_COLUMNS + FEATURE_COLUMNS
INT_COLUMNS = {"orientation_deg", "rep_index", "view_deg", "start_frame", "end_frame", "fps",
               "raw_label", "target_eligible", "valid_frames", "total_frames"}
STR_COLUMNS = {"source", "person_id", "recording_id", "camera_id", "fault",
               "annotation_status", "feature_status"}
FLOAT_COLUMNS = set(FEATURE_COLUMNS)
STATUS_ORDER = ("missing_bounds", "source_unusable", "frame_bounds_outside_source",
                "too_few_valid_frames", "low_valid_fraction", "long_invalid_run",
                "no_two_phases", "ok")
CONVENTIONS = {
    "landmark_indices": {"shoulders": [11, 12], "hips": [23, 24], "knees": [25, 26], "ankles": [27, 28]},
    "visibility_min": VIS_MIN,
    "torso_px_min": MIN_TORSO_PX,
    "ankle_sep_fraction_min": MIN_SEP_FRACTION,
    "hip_ankle_vertical_fraction_min": MIN_SEP_FRACTION,
    "vector_px_min": MIN_VECTOR_PX,
    "min_valid_frames": MIN_VALID,
    "min_valid_fraction": MIN_VALID_FRACTION,
    "max_invalid_run": MAX_INVALID_RUN,
    "min_phase_frames": MIN_PHASE_FRAMES,
    "angles": "unsigned degrees, cosine clipped to [-1, 1]",
    "bottom": "earliest valid frame with minimum q = (mid(A).y - mid(H).y) / T",
    "fps": FPS,
    "status_order": list(STATUS_ORDER),
}
GROUND_TRUTH_LABEL = "1 = correct, 0 = incorrect (semantic label)"


# ---------------------------------------------------------------- geometry

def _angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        dot = np.sum(u * v, axis=-1)
        norms = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
        cos = np.clip(dot / norms, -1.0, 1.0)
        return np.degrees(np.arccos(cos))


def valid_mask(span: np.ndarray) -> np.ndarray:
    """Frames with all eight joints visible and passing the geometry rules."""
    with np.errstate(invalid="ignore", divide="ignore"):
        pts = span[:, LANDMARK_IDX, :]
        xy = pts[..., :2]
        vis = pts[..., 3]
        ok = np.isfinite(xy).all(axis=(1, 2)) & np.isfinite(vis).all(axis=1)
        ok &= np.all(vis >= VIS_MIN, axis=1)
        S, H, K, A = xy[:, 0:2], xy[:, 2:4], xy[:, 4:6], xy[:, 6:8]
        mid_s = S.mean(axis=1)
        mid_h = H.mean(axis=1)
        torso = np.linalg.norm(mid_s - mid_h, axis=-1)
        ankle_sep = np.linalg.norm(A[:, 0] - A[:, 1], axis=-1)
        ok &= np.isfinite(torso) & (torso >= MIN_TORSO_PX)
        ok &= ankle_sep >= MIN_SEP_FRACTION * torso
        for side in (0, 1):
            ok &= np.abs(H[:, side, 1] - A[:, side, 1]) >= MIN_SEP_FRACTION * torso
            for vec in (S[:, side] - H[:, side], K[:, side] - H[:, side], A[:, side] - K[:, side]):
                ok &= np.linalg.norm(vec, axis=-1) >= MIN_VECTOR_PX
    return np.asarray(ok, dtype=bool)


def _frame_quantities(span: np.ndarray) -> dict:
    """Per-frame geometry for every frame. Invalid frames hold NaN and are masked later."""
    with np.errstate(invalid="ignore", divide="ignore"):
        xy = span[:, LANDMARK_IDX, :2]
        S, H, K, A = xy[:, 0:2], xy[:, 2:4], xy[:, 4:6], xy[:, 6:8]
        mid_s, mid_h = S.mean(axis=1), H.mean(axis=1)
        mid_k, mid_a = K.mean(axis=1), A.mean(axis=1)
        torso = np.linalg.norm(mid_s - mid_h, axis=-1)
        knee = np.mean([180.0 - _angle(H[:, i] - K[:, i], A[:, i] - K[:, i]) for i in (0, 1)], axis=0)
        hip = np.mean([180.0 - _angle(S[:, i] - H[:, i], K[:, i] - H[:, i]) for i in (0, 1)], axis=0)
        torso_tilt = _angle(mid_s - mid_h, np.array([0.0, -1.0]))
        q = (mid_a[:, 1] - mid_h[:, 1]) / torso
        ratio = np.abs(K[:, 0, 0] - K[:, 1, 0]) / np.abs(A[:, 0, 0] - A[:, 1, 0])
        inward = np.zeros(len(span))
        sides = []
        for side, opp in ((0, 1), (1, 0)):
            hx, hy = H[:, side, 0], H[:, side, 1]
            ax_, ay = A[:, side, 0], A[:, side, 1]
            kx, ky = K[:, side, 0], K[:, side, 1]
            x_line = hx + (ax_ - hx) * (ky - hy) / (ay - hy)
            sign = np.sign(A[:, opp, 0] - ax_)
            sides.append((kx - x_line) * sign / torso)
        inward = np.maximum(0.0, np.maximum(sides[0], sides[1]))
    return {"knee": knee, "hip": hip, "torso": torso_tilt, "q": q, "ratio": ratio,
            "inward": inward, "mid_k_y": mid_k[:, 1], "mid_h_y": mid_h[:, 1], "torso_len": torso}


def compute_features(span: np.ndarray, valid: np.ndarray, fps: int, total: int):
    """Return (features dict, bottom index within span, frame roles) or (None, None, None) if phases are too short."""
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return None, None, None
    qt = _frame_quantities(span)
    b = int(idx[int(np.argmin(qt["q"][idx]))])
    before = idx[idx < b]
    after = idx[idx > b]
    if before.size < MIN_PHASE_FRAMES or after.size < MIN_PHASE_FRAMES:
        return None, None, None
    knee, hip, torso, q = qt["knee"][idx], qt["hip"][idx], qt["torso"][idx], qt["q"][idx]
    ratio = qt["ratio"][idx]
    feats = {
        "knee_flex_max": float(knee.max()),
        "knee_flex_range": float(knee.max() - knee.min()),
        "hip_flex_max": float(hip.max()),
        "hip_flex_range": float(hip.max() - hip.min()),
        "torso_tilt_max": float(torso.max()),
        "torso_tilt_mean": float(torso.mean()),
        "hip_drop_range": float(q.max() - q.min()),
        "knee_ankle_ratio_min": float(ratio.min()),
        "knee_ankle_ratio_bottom": float(qt["ratio"][b]),
        "duration_seconds": float(total) / fps,
        "hip_above_knee_bottom": float((qt["mid_k_y"][b] - qt["mid_h_y"][b]) / qt["torso_len"][b]),
        "worst_inward_max": float(qt["inward"][idx].max()),
        "knee_descent_mean": float(qt["knee"][before].mean()),
        "knee_ascent_mean": float(qt["knee"][after].mean()),
        "hip_descent_mean": float(qt["hip"][before].mean()),
        "hip_ascent_mean": float(qt["hip"][after].mean()),
        "torso_descent_mean": float(qt["torso"][before].mean()),
        "torso_ascent_mean": float(qt["torso"][after].mean()),
    }
    roles = {"first valid": int(idx[0]), "bottom": b, "last valid": int(idx[-1])}
    return feats, b, roles


def _longest_run(flags: np.ndarray) -> int:
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def score_rep(pose, start, end, fps: int = FPS, *, unusable: bool = False) -> dict:
    """Apply the status cascade to one rep. pose is the full (frames, 33, 4) pixel array or None."""
    if start is None or end is None:
        return {"feature_status": "missing_bounds", "valid_frames": 0, "total_frames": None,
                "features": None, "roles": None}
    total = int(end) - int(start) + 1
    if unusable:
        return {"feature_status": "source_unusable", "valid_frames": 0, "total_frames": total,
                "features": None, "roles": None}
    if pose is None or end >= len(pose):
        return {"feature_status": "frame_bounds_outside_source", "valid_frames": 0,
                "total_frames": total, "features": None, "roles": None}
    span = pose[start:end + 1]
    valid = valid_mask(span)
    n_valid = int(valid.sum())
    base = {"valid_frames": n_valid, "total_frames": total}
    if n_valid < MIN_VALID:
        return {**base, "feature_status": "too_few_valid_frames", "features": None, "roles": None}
    if n_valid / total < MIN_VALID_FRACTION:
        return {**base, "feature_status": "low_valid_fraction", "features": None, "roles": None}
    if _longest_run(~valid) > MAX_INVALID_RUN:
        return {**base, "feature_status": "long_invalid_run", "features": None, "roles": None}
    feats, b, roles = compute_features(span, valid, fps, total)
    if feats is None:
        return {**base, "feature_status": "no_two_phases", "features": None, "roles": None}
    roles = {name: int(start) + i for name, i in roles.items()}
    return {**base, "feature_status": "ok", "features": feats, "roles": roles}


# ---------------------------------------------------------------- rows and history

def row_key(row: dict) -> tuple:
    return (row["source"], row["person_id"], row["recording_id"],
            row["orientation_deg"], row["camera_id"], row["rep_index"])


def history_window(rows_by_key: dict, key: tuple):
    """The three immediate predecessors of key (reps i-3, i-2, i-1) if all are ok, else None."""
    source, person, recording, orientation, camera, rep = key
    preds = []
    for k in (rep - 3, rep - 2, rep - 1):
        pk = (source, person, recording, orientation, camera, k)
        row = rows_by_key.get(pk)
        if row is None or row["feature_status"] != "ok":
            return None
        preds.append(pk)
    return tuple(preds)


def attach_history(rows: list) -> dict:
    index = {row_key(r): r for r in rows}
    for r in rows:
        r["history"] = history_window(index, row_key(r))
    return index


def _blank_row(**values) -> dict:
    row = {c: None for c in COLUMNS}
    row.update(values)
    return row


def _with_score(row: dict, score: dict) -> dict:
    row["feature_status"] = score["feature_status"]
    row["valid_frames"] = score["valid_frames"]
    row["total_frames"] = score["total_frames"]
    if score["features"] is not None:
        row.update(score["features"])
    row["roles"] = score.get("roles")
    return row


# ---------------------------------------------------------------- CSV

def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _sort_key(row):
    return (row["source"], row["person_id"], row["recording_id"],
            row["orientation_deg"], row["rep_index"])


def rows_to_csv(rows: list) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    for row in sorted(rows, key=_sort_key):
        writer.writerow([_fmt(row.get(c)) for c in COLUMNS])
    return out.getvalue().encode("utf-8")


def _typed(column: str, text: str):
    if text == "":
        return None
    if column in INT_COLUMNS:
        return int(text)
    if column in FLOAT_COLUMNS:
        return float(text)
    return text


def csv_to_rows(data: bytes, where: str) -> list:
    reader = csv.reader(io.StringIO(data.decode("utf-8")))
    header = next(reader, None)
    if header is None or tuple(header) != COLUMNS:
        raise ValidationError(f"{where}: header does not match the feature columns")
    rows = []
    for lineno, rec in enumerate(reader, start=2):
        if len(rec) != len(COLUMNS):
            raise ValidationError(f"{where}:{lineno}: expected {len(COLUMNS)} columns")
        rows.append({c: _typed(c, v) for c, v in zip(COLUMNS, rec)})
    return rows


# ---------------------------------------------------------------- hashing and readers

def package_versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("numpy", "mediapipe", "opencv-contrib-python", "scikit-learn", "matplotlib"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def code_hashes() -> dict:
    base = ROOT / "src"
    return {name: sha256_file(base / name) for name in ("data.py", "pose.py", "features.py")}


def _split_dir(split: str):
    return DERIVED_DIR / split


def read_verified_features(split: str, *, derived_dir=None, root=ROOT) -> list:
    """Load features.csv for a split, rejecting a hash that disagrees with qc.json."""
    derived = derived_dir or _split_dir(split)
    qc_path = derived / "qc.json"
    csv_path = derived / "features.csv"
    if not qc_path.is_file():
        raise ValidationError(f"{qc_path}: missing; run features --split {split}")
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    data = csv_path.read_bytes() if csv_path.is_file() else None
    if data is None:
        raise ValidationError(f"{csv_path}: missing feature table")
    if sha256_bytes(data) != qc["features_csv"]["sha256"]:
        raise ValidationError(f"{csv_path}: SHA-256 differs from {qc_path}; the table was edited after QC")
    if split == "public":
        current = sha256_file(AUDIT_PATH) if AUDIT_PATH.is_file() else None
        recorded = qc["inputs"].get(rel_key(AUDIT_PATH, root))
        if current != recorded:
            raise ValidationError(
                f"{AUDIT_PATH}: changed since features --split public ran; rerun the features command")
    return csv_to_rows(data, str(csv_path))


def _load_audit() -> dict:
    if not AUDIT_PATH.is_file():
        raise ValidationError(f"{AUDIT_PATH}: missing; run check-public first")
    return json.loads(AUDIT_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- QC

def _exclusion(row: dict):
    if row["target_eligible"] != 1:
        return "not_target"
    if row["feature_status"] != "ok":
        return row["feature_status"]
    if row.get("history") is None:
        return "history_unavailable"
    return None


def _count_block(rows: list) -> dict:
    persons = sorted({r["person_id"] for r in rows})
    per_person = {}
    for p in persons:
        mine = [r for r in rows if r["person_id"] == p]
        per_person[p] = {
            "reps": len(mine),
            "feature_ok": sum(r["feature_status"] == "ok" for r in mine),
            "by_status": dict(Counter(r["feature_status"] for r in mine)),
        }
    targets = [r for r in rows if r["target_eligible"] == 1 and r["feature_status"] == "ok"
               and r.get("history") is not None]
    return {
        "per_person": per_person,
        "by_status": dict(Counter(r["feature_status"] for r in rows)),
        "targets_with_history": {
            "by_class": dict(Counter(_class_name(r["raw_label"]) for r in targets)),
            "by_fault": dict(Counter(r["fault"] for r in targets)),
            "by_angle": dict(Counter(str(r["orientation_deg"]) for r in targets)),
            "by_person_class": {
                p: {c: sum(1 for r in targets if r["person_id"] == p and _class_name(r["raw_label"]) == c)
                    for c in ("correct", "incorrect")}
                for p in persons
            },
        },
        "first_exclusion": dict(Counter(_exclusion(r) or "included" for r in rows)),
    }


def _class_name(raw_label) -> str:
    return {1: "correct", 0: "incorrect"}.get(raw_label, "unknown")


def _cohort_floor(rows: list) -> dict:
    per_person = {}
    failing = []
    for p in sorted({r["person_id"] for r in rows}):
        counts = {"correct": 0, "incorrect": 0}
        for r in rows:
            if r["person_id"] == p and r["target_eligible"] == 1 and r["feature_status"] == "ok" \
                    and r.get("history") is not None:
                counts[_class_name(r["raw_label"])] += 1
        ok = counts["correct"] >= FLOOR_PER_CLASS and counts["incorrect"] >= FLOOR_PER_CLASS
        per_person[p] = {**counts, "pass": ok}
        if not ok:
            failing.append(p)
    return {"minimum_per_class": FLOOR_PER_CLASS, "per_person": per_person,
            "passed": not failing, "failing_people": failing}


def pilot_gate(rows: list) -> dict:
    """Count pose-valid labeled targets in reps 4-19 with history, and check the three example categories."""
    targets = [r for r in rows if r["rep_index"] in GATE_REPS and r["annotation_status"] == "ok"
               and r["feature_status"] == "ok" and r.get("history") is not None]
    labeled = [r for r in rows if r["rep_index"] in GATE_REPS and r["annotation_status"] == "ok"]
    accepted = [r for r in rows if r["annotation_status"] == "ok" and r["feature_status"] == "ok"]

    def category(r):
        if r["raw_label"] == 1:
            return "correct"
        if r["raw_label"] == 0 and r["fault"] == "shallow":
            return "shallow"
        if r["raw_label"] == 0 and r["fault"] == "inward":
            return "inward"
        return None

    counts = {c: 0 for c in CATEGORIES}
    earliest = {}
    for r in sorted(accepted, key=lambda r: r["rep_index"]):
        cat = category(r)
        if cat is None:
            continue
        counts[cat] += 1
        earliest.setdefault(cat, r["rep_index"])
    missing = [c for c in CATEGORIES if counts[c] == 0]
    passed = len(targets) >= GATE_REQUIRED and not missing
    return {
        "passed": passed,
        "valid_targets": len(targets),
        "labeled_reps_4_19": len(labeled),
        "required": GATE_REQUIRED,
        "of": GATE_OF,
        "category_counts": counts,
        "earliest_example_rep": earliest,
        "missing_categories": missing,
    }


def _preflight(rows: list) -> dict:
    per_person = {}
    for p in sorted({r["person_id"] for r in rows}):
        counts = {"correct": 0, "incorrect": 0}
        for r in rows:
            if r["person_id"] == p and r["rep_index"] in GATE_REPS and r["annotation_status"] == "ok" \
                    and r["feature_status"] == "ok" and r.get("history") is not None:
                counts[_class_name(r["raw_label"])] += 1
        per_person[p] = counts
    both = sum(1 for c in per_person.values() if c["correct"] > 0 and c["incorrect"] > 0)
    return {"per_person_complete_windows_reps_4_19": per_person,
            "people_with_both_classes": both, "people": len(per_person)}


def build_qc(split: str, rows: list, csv_bytes: bytes, *, view_deg, pose_source: str,
             inputs: dict, extra: dict, ffmpeg_versions) -> dict:
    qc = {
        "schema": 1,
        "split": split,
        "view_deg": view_deg,
        "pose_source": pose_source,
        "features_csv": {"path": rel_key(_split_dir(split) / "features.csv"), "sha256": sha256_bytes(csv_bytes),
                         "rows": len(rows)},
        "inputs": dict(sorted(inputs.items())),
        "code_sha256": code_hashes(),
        "packages": package_versions(),
        "ffmpeg_versions": sorted(set(ffmpeg_versions)),
        "conventions": CONVENTIONS,
        "counts": _count_block(rows),
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    qc.update(extra)
    return qc


# ---------------------------------------------------------------- public route

def _public_groups(audit: dict, reps) -> dict:
    by_group = defaultdict(list)
    for r in reps:
        by_group[r.group].append(r)
    return by_group


def _run_public() -> int:
    audit = _load_audit()
    audit_sha = sha256_file(AUDIT_PATH)
    segmentation = PUBLIC_DIR / "Segmentation.csv"
    if dmod.md5_file(segmentation) != dmod.RELEASE_MD5["Segmentation.csv"]:
        raise ValidationError(f"{segmentation}: changed since check-public; rerun check-public")
    reps = dmod.parse_segmentation(segmentation)
    if dmod.annotation_counts(reps) != audit["annotation_counts"]:
        raise ValidationError(f"{segmentation}: annotation counts differ from file_audit.json; rerun check-public")
    pose_source = audit["pose_source"]
    inputs = {rel_key(AUDIT_PATH): audit_sha, rel_key(segmentation): sha256_file(segmentation)}
    if pose_source == "released":
        zip_path = PUBLIC_DIR / "jointSequences-mediapipe.zip"
        inputs[rel_key(zip_path)] = sha256_file(zip_path)
    by_group = _public_groups(audit, reps)
    rows, ffmpeg_versions = [], []
    group_rows = {(g["video_id"], g["orientation_deg"]): g for g in audit["groups"]}
    by_stream = defaultdict(list)
    for key, g in group_rows.items():
        by_stream[g["stream"]].append(key)
    if pose_source == "released":
        import zipfile
        zf_ctx = zipfile.ZipFile(PUBLIC_DIR / "jointSequences-mediapipe.zip")
    else:
        zf_ctx = None
    try:
        for stream, group_keys in sorted(by_stream.items()):
            rec = audit["streams"][stream]
            ffmpeg_versions.append(rec.get("ffmpeg_version", "unknown"))
            px, unusable = None, bool(rec.get("source_unusable"))
            if pose_source == "released":
                px = _released_pixels(zf_ctx, rec)
            elif not unusable:
                video = PUBLIC_DIR / "videos" / "ex6" / rec["video_file"]
                if sha256_file(video) != rec["video_sha256"]:
                    raise ValidationError(f"{video}: SHA-256 differs from file_audit.json; rerun check-public")
                inputs[rel_key(video)] = rec["video_sha256"]
                px = pmod.extract_video(video)
            for gk in group_keys:
                g = group_rows[gk]
                for r in by_group[gk]:
                    score = score_rep(px, r.first_frame, r.last_frame, FPS, unusable=unusable)
                    row = _blank_row(
                        source=SOURCE_PUBLIC, person_id=r.person, recording_id=r.video_id,
                        orientation_deg=r.orientation, rep_index=r.rep_index,
                        camera_id=g["camera_id"], view_deg=g["signed_view_deg"],
                        start_frame=r.first_frame, end_frame=r.last_frame, fps=FPS,
                        raw_label=r.label, target_eligible=int(r.eligible), fault=r.fault,
                        annotation_status="ok",
                    )
                    rows.append(_with_score(row, score))
    finally:
        if zf_ctx is not None:
            zf_ctx.close()
    attach_history(rows)
    floor = _cohort_floor(rows)
    extra = {"cohort_floor": floor, "audit_view_deg": audit["view_deg"]}
    return _publish_split("public", rows, inputs, view_deg=audit["view_deg"],
                          pose_source=pose_source, extra=extra, ffmpeg_versions=ffmpeg_versions,
                          pairs=[])


def _released_pixels(zf, rec: dict) -> np.ndarray:
    member = rec["released_member"]
    raw = zf.read(member)
    if sha256_bytes(raw) != rec.get("released_sha256"):
        raise ValidationError(f"{member}: SHA-256 differs from file_audit.json; rerun check-public")
    arr = pmod.validate_released_array(pmod.load_npy_bytes(raw, member), member)
    return pmod.released_to_pixels(arr, rec["width"], rec["height"])


# ---------------------------------------------------------------- local route

def _run_local(split: str) -> int:
    split_dir = LOCAL_DIR / split
    sessions = dmod.read_sessions(split_dir)
    if not sessions:
        raise ValidationError(f"{split_dir / 'sessions.csv'}: no sessions listed")
    if split == "pilot" and len(sessions) != 1:
        raise ValidationError(
            f"{split_dir / 'sessions.csv'}: the pilot manifest must list exactly one active take, found {len(sessions)}")
    reps = dmod.read_reps(split_dir, sessions)
    inputs = {rel_key(split_dir / "sessions.csv"): sha256_file(split_dir / "sessions.csv"),
              rel_key(split_dir / "reps.csv"): sha256_file(split_dir / "reps.csv")}
    view = None
    if split == "final":
        audit = _load_audit()
        inputs[rel_key(AUDIT_PATH)] = sha256_file(AUDIT_PATH)
        view = audit["view_deg"]
        for skey, s in sessions.items():
            if s["view_deg"] != view:
                raise ValidationError(
                    f"{split_dir / 'sessions.csv'}: session {skey[0]}/{skey[1]} view_deg {s['view_deg']} "
                    f"differs from the public audit {view}")

    rows, poses, ffmpeg_versions = [], {}, []
    for skey, session in sorted(sessions.items()):
        video = session["video_path"]
        info = pmod.require_local_video(video)
        ffmpeg_versions.append(info["ffmpeg_version"])
        inputs[rel_key(video)] = sha256_file(video)
        lm = pmod.extract_video(video)
        session_reps = sorted((v for k, v in reps.items() if k[:2] == skey), key=lambda r: r["rep_index"])
        last = max((r["end_frame"] for r in session_reps if r["end_frame"] is not None), default=-1)
        if len(lm) <= last:
            raise ValidationError(
                f"{video}: decoder produced {len(lm)} frames but the last annotated frame is {last}")
        poses[skey] = (video, lm)
        for r in session_reps:
            score = score_rep(lm, r["start_frame"], r["end_frame"], FPS)
            row = _blank_row(
                source=split, person_id=skey[0], recording_id=skey[1], orientation_deg=0,
                rep_index=r["rep_index"], camera_id="phone", view_deg=session["view_deg"],
                start_frame=r["start_frame"], end_frame=r["end_frame"], fps=FPS,
                raw_label=r["observed_label"],
                target_eligible=int(r["observed_label"] is not None),
                fault=r["observed_fault"], annotation_status=r["annotation_status"],
            )
            rows.append(_with_score(row, score))
    attach_history(rows)

    extra, pairs = {}, []
    if split == "pilot":
        gate = pilot_gate(rows)
        extra["pilot_gate"] = gate
        png = _pilot_panel(rows, poses)
        pairs.append((DERIVED_DIR / "pilot" / "landmark_check.png", png))
        extra["landmark_check_sha256"] = sha256_bytes(png)
        inputs[rel_key(DERIVED_DIR / "pilot" / "landmark_check.png")] = sha256_bytes(png)
    if split == "final":
        extra["preflight"] = _preflight(rows)
    return _publish_split(split, rows, inputs, view_deg=view, pose_source="video",
                          extra=extra, ffmpeg_versions=ffmpeg_versions, pairs=pairs)


def _pilot_panel(rows: list, poses: dict) -> bytes:
    examples = {}
    for cat in CATEGORIES:
        candidates = []
        for r in rows:
            if r["annotation_status"] != "ok" or r["feature_status"] != "ok":
                continue
            if cat == "correct" and r["raw_label"] == 1:
                candidates.append(r)
            elif cat in ("shallow", "inward") and r["raw_label"] == 0 and r["fault"] == cat:
                candidates.append(r)
        if candidates:
            examples[cat] = min(candidates, key=lambda r: r["rep_index"])
    cells = []
    for cat in CATEGORIES:
        row_cells = []
        r = examples.get(cat)
        for role in FRAME_ROLES:
            if r is None:
                row_cells.append(None)
                continue
            video, lm = poses[(r["person_id"], r["recording_id"])]
            frame_idx = r["roles"][role]
            frame = pmod.read_frame(video, frame_idx)
            note = f"{cat} rep {r['rep_index']} {role} (frame {frame_idx})"
            row_cells.append((frame, lm[frame_idx], note))
        cells.append(row_cells)
    return pmod.render_landmark_grid(cells, list(CATEGORIES), list(FRAME_ROLES))


def _publish_split(split, rows, inputs, *, view_deg, pose_source, extra, ffmpeg_versions, pairs):
    csv_bytes = rows_to_csv(rows)
    out_dir = _split_dir(split)
    qc = build_qc(split, rows, csv_bytes, view_deg=view_deg, pose_source=pose_source,
                  inputs=inputs, extra=extra, ffmpeg_versions=ffmpeg_versions)
    qc_bytes = (json.dumps(qc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    publish = list(pairs) + [(out_dir / "features.csv", csv_bytes), (out_dir / "qc.json", qc_bytes)]
    atomic_publish(publish)
    print(f"wrote {len(rows)} rows to {out_dir / 'features.csv'}")
    print(f"QC: {out_dir / 'qc.json'}")
    if split == "pilot":
        gate = extra["pilot_gate"]
        print(f"pilot gate {'PASSED' if gate['passed'] else 'FAILED'}: "
              f"{gate['valid_targets']}/{gate['of']} valid targets (need {gate['required']}); "
              f"missing categories: {gate['missing_categories'] or 'none'}")
    if split == "public":
        floor = extra["cohort_floor"]
        print(f"cohort floor {'PASSED' if floor['passed'] else 'FAILED'}"
              + (f": {', '.join(floor['failing_people'])}" if floor["failing_people"] else ""))
    return 0


# ---------------------------------------------------------------- capture lock

def lock_capture() -> int:
    final_dir = LOCAL_DIR / "final"
    derived = DERIVED_DIR / "final"
    lock_path = final_dir / "capture_lock.json"
    read_verified_features("final", derived_dir=derived)
    qc = json.loads((derived / "qc.json").read_text(encoding="utf-8"))
    recorded = qc["inputs"]

    current = {}
    sessions_path, reps_path = final_dir / "sessions.csv", final_dir / "reps.csv"
    current[rel_key(sessions_path)] = sha256_file(sessions_path)
    current[rel_key(reps_path)] = sha256_file(reps_path)
    sessions = dmod.read_sessions(final_dir)
    for s in sessions.values():
        current[rel_key(s["video_path"])] = sha256_file(s["video_path"])
    for key, sha in sorted(current.items()):
        if recorded.get(key) != sha:
            raise ValidationError(
                f"{key} changed since features --split final ran (QC is stale); rerun it before locking")
    for key in recorded:
        if key.startswith("data/local/final/") and key not in current:
            raise ValidationError(f"{key} is in the final QC but no longer referenced by the manifests")

    if lock_path.exists():
        existing = json.loads(lock_path.read_text(encoding="utf-8"))["files"]
        if existing == current:
            print(f"capture lock unchanged: {lock_path}")
            return 0
        changed = sorted(k for k in set(existing) | set(current) if existing.get(k) != current.get(k))
        raise ValidationError(
            f"{lock_path} exists and {changed[0]} differs from it; the lock was not replaced")

    payload = {"schema": 1, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "files": dict(sorted(current.items()))}
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-capture_lock-", dir=lock_path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        try:
            os.link(tmp, lock_path)
        except FileExistsError:
            raise ValidationError(f"{lock_path} appeared while locking; rerun --lock-capture") from None
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print(f"capture lock written: {lock_path} ({len(current)} files)")
    return 0


# ---------------------------------------------------------------- entry point

def run(args) -> int:
    if getattr(args, "lock_capture", False):
        return lock_capture()
    if args.split == "public":
        return _run_public()
    return _run_local(args.split)
