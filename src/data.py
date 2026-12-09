"""Release constants, annotation parsing, camera choice, local manifests, the public audit and shared file helpers.

Paths are project-relative. Functions take explicit directories so tests can
run on fixtures; the command handlers use the module-level defaults.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src import ValidationError
from src import pose as pose_mod

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DIR = ROOT / "data" / "public" / "rehab26"
LOCAL_DIR = ROOT / "data" / "local"
DERIVED_DIR = ROOT / "data" / "derived"
RESULTS_DIR = ROOT / "results"
AUDIT_PATH = RESULTS_DIR / "public" / "file_audit.json"

FPS = 30
EXERCISE_ID = "6"
RELEASE_RECORD = "https://zenodo.org/records/23018128"
RELEASE_MD5 = {
    "Segmentation.csv": "3d1cf6b552f60ef03eb8f5db977c139f",
    "Segmentation.txt": "502475f709390d96b599da65fa45ffd3",
    "Error_types.csv": "2f89da48c2c26b4868a59deaa4fb3ed9",
    "joint_names.txt": "2d6999cedf3775d3e9dded2e87b8d035",
    "jointSequences-mediapipe.zip": "303ba8e1c236ee52dac7c0b8ac23789f",
    "videos.zip": "f21dc596f4ef84e21060a43a65c2f30b",
}
TEXT_FILES = ("Segmentation.csv", "Segmentation.txt", "Error_types.csv", "joint_names.txt")
JOINT_NAMES = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left",
    "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index",
    "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
)
ORIENTATIONS = frozenset({0, 10, 20, 30, 40, 45, 50, 60, 70, 80, 90})
CAMERAS = (1, 2, 3)
VIEW_ANGLES = (35, 45, 55)
CODE_INWARD = "ERR_KNEES_INSIDE"
CODE_SHALLOW = "ERR_SHALLOW_SQUAT"
MATCH_CODES = {CODE_INWARD: "inward", CODE_SHALLOW: "shallow"}

# Arm A is the instructed sequence; arm B is its complement.
ARM_A = (0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0)
ARM_LABELS = {
    "A": ARM_A,
    "B": tuple(1 - label for label in ARM_A),
}
REPS_PER_SESSION = len(ARM_A)

# Counts expected from the verified REHAB26 release, before any pose check.
EXPECTED_COUNTS = {
    "raw_reps": 554, "raw_correct": 276, "raw_incorrect": 278,
    "people": 5, "groups": 55,
    "targets": 388, "targets_correct": 276, "targets_incorrect": 112,
    "targets_shallow": 56, "targets_inward": 56, "targets_both": 0,
    "match_intended": 112, "match_additional": 0, "match_both": 0,
    "history_targets": 223, "history_correct": 111, "history_incorrect": 112,
    "strict_targets": 56, "strict_correct": 0, "strict_incorrect": 56,
}

SESSION_COLUMNS = (
    "person_id", "recording_id", "video_file", "fps", "view_deg", "sequence_arm", "first_fault",
)
REP_COLUMNS = (
    "person_id", "recording_id", "rep_index", "start_frame", "end_frame",
    "instructed_label", "instructed_fault", "observed_label", "observed_fault",
    "annotation_status",
)
SEGMENTATION_COLUMNS = (
    "video_id", "exercise_id", "exercise_subtype", "person", "repetition_number",
    "first_frame", "last_frame", "person_orientation", "correctness_score",
    "error_description", "additional_errors",
)
FORMAT_DEVIATION = (
    "Documented format says pixel coordinates and NaN for missing detections. "
    "Released 2D x/y are normalized to [0,1] image coordinates and missing detections "
    "are all-zero rows. Each stream is rescaled by its measured displayed width and height."
)


# ---------------------------------------------------------------- file helpers

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_stream(fh, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: fh.read(chunk), b""):
        digest.update(block)
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as fh:
        return sha256_stream(fh)


def md5_file(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.md5()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def rel_key(path: Path, root: Path = ROOT) -> str:
    """Project-relative POSIX path used as a key in every hash map (absolute if outside root)."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def atomic_publish(pairs) -> None:
    """Write each (path, bytes) pair beside its target, then os.replace them in the given order.

    A failure while staging leaves every target untouched. A failure during the
    replacements leaves the targets not yet replaced untouched.
    """
    staged: list[tuple[Path, Path]] = []
    try:
        for target, content in pairs:
            target = Path(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=f".tmp-{target.name}-", dir=target.parent)
            with os.fdopen(fd, "wb") as fh:
                fh.write(content)
            staged.append((Path(tmp), target))
        for tmp, target in staged:
            os.replace(tmp, target)
    except BaseException:
        for tmp, _ in staged:
            if tmp.exists():
                tmp.unlink()
        raise


def require_file(path: Path, what: str = "file") -> Path:
    if not Path(path).is_file():
        raise ValidationError(f"{path}: missing {what}")
    return Path(path)


# ---------------------------------------------------------------- annotations

@dataclass(frozen=True)
class SquatRep:
    video_id: str
    person: str
    orientation: int
    rep_index: int
    first_frame: int
    last_frame: int
    score: int
    label: int          # 1 correct, 0 incorrect
    primary: str
    additional: tuple
    eligible: bool      # supervised target
    fault: str          # none, shallow, inward, both, other
    match_source: str   # intended, additional, both, or "" when no rubric match

    @property
    def group(self) -> tuple:
        return (self.video_id, self.orientation)

    @property
    def key(self) -> str:
        return f"{self.video_id}/o{self.orientation}/rep{self.rep_index}"


def classify_rep(label: int, primary: str, additional: tuple) -> tuple:
    """Return (eligible, fault, match_source) for one squat rep."""
    primary_match = MATCH_CODES.get(primary)
    additional_matches = {MATCH_CODES[c] for c in additional if c in MATCH_CODES}
    if label == 1:
        return True, "none", ""
    faults = set(additional_matches)
    if primary_match:
        faults.add(primary_match)
    if faults == {"shallow", "inward"}:
        fault = "both"
    elif faults == {"shallow"}:
        fault = "shallow"
    elif faults == {"inward"}:
        fault = "inward"
    else:
        fault = "other"
    eligible = fault != "other"
    if primary_match and not additional_matches:
        source = "intended"
    elif primary_match and additional_matches:
        source = "both"
    elif additional_matches:
        source = "additional"
    else:
        source = ""
    return eligible, fault, source


def _int_field(raw: str, field: str, where: str) -> int:
    try:
        return int(raw.strip())
    except ValueError:
        raise ValidationError(f"{where}: {field} {raw!r} is not an integer") from None


def parse_segmentation(path: Path) -> list[SquatRep]:
    """Parse the squat rows of Segmentation.csv (semicolon-separated, UTF-8)."""
    path = require_file(path, "release file")
    reps: list[SquatRep] = []
    seen: set = set()
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter=";")
        header = next(reader, None)
        if header is None or tuple(header) != SEGMENTATION_COLUMNS:
            raise ValidationError(f"{path}: header does not match the documented columns")
        for lineno, rec in enumerate(reader, start=2):
            if len(rec) != len(SEGMENTATION_COLUMNS):
                raise ValidationError(f"{path}:{lineno}: expected {len(SEGMENTATION_COLUMNS)} columns")
            row = dict(zip(SEGMENTATION_COLUMNS, rec))
            if row["exercise_id"].strip() != EXERCISE_ID:
                continue
            where = f"{path}:{lineno} ({row['video_id']})"
            orientation = _int_field(row["person_orientation"], "person_orientation", where)
            rep_index = _int_field(row["repetition_number"], "repetition_number", where)
            first = _int_field(row["first_frame"], "first_frame", where)
            last = _int_field(row["last_frame"], "last_frame", where)
            score = _int_field(row["correctness_score"], "correctness_score", where)
            key = (row["video_id"], orientation, rep_index)
            if orientation not in ORIENTATIONS:
                raise ValidationError(f"{where}: orientation {orientation} is not an allowed angle")
            if score not in (1, 5):
                raise ValidationError(f"{where}: correctness_score {score} is not 1 or 5")
            if first < 0 or first > last:
                raise ValidationError(f"{where}: rep {key} has bounds {first}..{last}")
            if key in seen:
                raise ValidationError(f"{where}: duplicate rep key {key}")
            seen.add(key)
            label = 1 if score == 1 else 0
            primary = row["error_description"].strip()
            additional = tuple(c.strip() for c in row["additional_errors"].split(",") if c.strip())
            eligible, fault, source = classify_rep(label, primary, additional)
            reps.append(SquatRep(
                video_id=row["video_id"], person=row["person"].strip(),
                orientation=orientation, rep_index=rep_index,
                first_frame=first, last_frame=last, score=score, label=label,
                primary=primary, additional=additional, eligible=eligible,
                fault=fault, match_source=source,
            ))
    return reps


def check_joint_order(path: Path, expected=JOINT_NAMES) -> None:
    lines = [ln for ln in require_file(path, "release file").read_text(encoding="utf-8").splitlines() if ln.strip()]
    names = []
    for ln in lines:
        idx, sep, name = ln.partition(":")
        if not sep or not idx.strip().isdigit():
            raise ValidationError(f"{path}: cannot parse joint line {ln!r}")
        names.append((int(idx), name.strip()))
    if len(names) != len(expected):
        raise ValidationError(f"{path}: expected {len(expected)} joints, found {len(names)}")
    for i, (idx, name) in enumerate(names):
        if idx != i or name != expected[i]:
            raise ValidationError(
                f"{path}: joint index {i} is {name!r}, expected {expected[i]!r}"
            )


# ---------------------------------------------------------------- cameras

def signed_view(camera: int, orientation: int) -> int:
    return {1: -orientation, 2: 45 - orientation, 3: 90 - orientation}[camera]


def select_camera(orientation: int, deg: int) -> int:
    """Camera whose |viewing angle| is closest to deg; ties go to the lower camera."""
    return min(CAMERAS, key=lambda c: (abs(abs(signed_view(c, orientation)) - deg), c))


def group_cameras(reps, deg: int) -> dict:
    """Map each (video_id, orientation) group to (camera, signed view)."""
    groups = {r.group for r in reps}
    chosen = {}
    for video_id, orientation in sorted(groups):
        cam = select_camera(orientation, deg)
        chosen[(video_id, orientation)] = (cam, signed_view(cam, orientation))
    return chosen


def stream_name(video_id: str, camera: int) -> str:
    return f"{video_id}_cam{camera}"


# ---------------------------------------------------------------- counts

def annotation_counts(reps) -> dict:
    targets = [r for r in reps if r.eligible]
    t_correct = [r for r in targets if r.label == 1]
    t_incorrect = [r for r in targets if r.label == 0]
    by_index = defaultdict(dict)
    for r in reps:
        by_index[r.group][r.rep_index] = r
    history = [r for r in targets if all(
        by_index[r.group].get(r.rep_index - k) is not None for k in (3, 2, 1))]
    strict = [r for r in history if all(
        by_index[r.group][r.rep_index - k].eligible for k in (3, 2, 1))]
    counts = {
        "raw_reps": len(reps),
        "raw_correct": sum(r.label == 1 for r in reps),
        "raw_incorrect": sum(r.label == 0 for r in reps),
        "people": len({r.person for r in reps}),
        "groups": len({r.group for r in reps}),
        "targets": len(targets),
        "targets_correct": len(t_correct),
        "targets_incorrect": len(t_incorrect),
        "targets_shallow": sum(r.fault == "shallow" for r in targets),
        "targets_inward": sum(r.fault == "inward" for r in targets),
        "targets_both": sum(r.fault == "both" for r in targets),
        "match_intended": sum(r.match_source == "intended" for r in t_incorrect),
        "match_additional": sum(r.match_source == "additional" for r in t_incorrect),
        "match_both": sum(r.match_source == "both" for r in t_incorrect),
        "history_targets": len(history),
        "history_correct": sum(r.label == 1 for r in history),
        "history_incorrect": sum(r.label == 0 for r in history),
        "strict_targets": len(strict),
        "strict_correct": sum(r.label == 1 for r in strict),
        "strict_incorrect": sum(r.label == 0 for r in strict),
    }
    per_person = {}
    for person in sorted({r.person for r in reps}):
        mine = [r for r in reps if r.person == person]
        mine_t = [r for r in mine if r.eligible]
        per_person[person] = {
            "raw_reps": len(mine),
            "raw_correct": sum(r.label == 1 for r in mine),
            "raw_incorrect": sum(r.label == 0 for r in mine),
            "targets": len(mine_t),
            "targets_correct": sum(r.label == 1 for r in mine_t),
            "targets_incorrect": sum(r.label == 0 for r in mine_t),
            "targets_shallow": sum(r.fault == "shallow" for r in mine_t),
            "targets_inward": sum(r.fault == "inward" for r in mine_t),
            "targets_both": sum(r.fault == "both" for r in mine_t),
        }
    counts["by_person"] = per_person
    return counts


def check_counts(counts: dict, expected: dict = EXPECTED_COUNTS) -> None:
    mismatches = [
        f"{name}: expected {want}, observed {counts.get(name)}"
        for name, want in expected.items() if counts.get(name) != want
    ]
    if mismatches:
        raise ValidationError("annotation counts differ from the release audit: " + "; ".join(mismatches))


# ---------------------------------------------------------------- public audit

def _member_names(zip_path: Path) -> set:
    with zipfile.ZipFile(zip_path) as zf:
        return set(zf.namelist())


def released_member(video_id: str, camera: int) -> str:
    return f"mediapipe/ex6/{video_id}_cam{camera}_2d.npy"


def video_member(video_id: str, camera: int) -> str:
    return f"videos/ex6/{video_id}_cam{camera}.mp4"


def extract_member(zf: zipfile.ZipFile, member: str, dest: Path) -> str:
    """Copy one zip member to dest unless an identical-size file is already there. Returns its SHA-256."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = zf.getinfo(member).file_size
    if not (dest.is_file() and dest.stat().st_size == size):
        fd, tmp = tempfile.mkstemp(prefix=f".tmp-{dest.name}-", dir=dest.parent)
        try:
            with zf.open(member) as src, os.fdopen(fd, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            os.replace(tmp, dest)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
    return sha256_file(dest)


def build_audit(release_dir: Path, view_deg: int, pose_source: str, *,
                md5s: dict = RELEASE_MD5, expected: dict = EXPECTED_COUNTS,
                video_dir: Path | None = None, ffprobe=None, ffprobe_run=None) -> tuple:
    """Validate the release and return (audit dict, list of selected stream records).

    Nothing is written here. The caller publishes the audit.
    """
    release_dir = Path(release_dir)
    video_dir = Path(video_dir) if video_dir else release_dir / "videos" / "ex6"
    required = list(TEXT_FILES) + ["videos.zip"]
    if pose_source == "released":
        required.append("jointSequences-mediapipe.zip")
    observed_md5 = {}
    for name in required:
        path = release_dir / name
        if not path.is_file():
            raise ValidationError(f"{path}: missing release file (see README, Public data)")
        observed_md5[name] = md5_file(path)
        if observed_md5[name] != md5s[name]:
            raise ValidationError(
                f"{path}: MD5 {observed_md5[name]} does not match the recorded {md5s[name]}"
            )

    check_joint_order(release_dir / "joint_names.txt")
    reps = parse_segmentation(release_dir / "Segmentation.csv")
    counts = annotation_counts(reps)
    check_counts(counts, expected)
    groups = group_cameras(reps, view_deg)

    streams = {}
    for (video_id, orientation), (cam, _) in groups.items():
        streams.setdefault(stream_name(video_id, cam), (video_id, cam))

    videos_zip = release_dir / "videos.zip"
    names = _member_names(videos_zip)
    for name, (video_id, cam) in streams.items():
        member = video_member(video_id, cam)
        if member not in names:
            raise ValidationError(f"{videos_zip}: selected member {member} is missing")

    pose_zip = release_dir / "jointSequences-mediapipe.zip"
    pose_names = _member_names(pose_zip) if pose_source == "released" else set()
    stream_records = {}
    with zipfile.ZipFile(videos_zip) as vz:
        for name, (video_id, cam) in sorted(streams.items()):
            member = video_member(video_id, cam)
            dest = video_dir / f"{video_id}_cam{cam}.mp4"
            video_sha = extract_member(vz, member, dest)
            probe = pose_mod.probe_video(dest, ffprobe=ffprobe, run=ffprobe_run)
            record = {
                "video_id": video_id,
                "camera_id": f"cam{cam}",
                "video_member": member,
                "video_sha256": video_sha,
                "video_file": dest.name,
                "width": probe["width"],
                "height": probe["height"],
                "rotation": probe["rotation"],
                "frame_count": probe["frame_count"],
                "avg_frame_rate": probe["avg_frame_rate"],
                "constant_30fps": probe["constant_30fps"],
                "timing_max_error_s": probe["timing_max_error_s"],
                "ffmpeg_version": probe["ffmpeg_version"],
                "source_unusable": False,
            }
            if pose_source == "released":
                pmember = released_member(video_id, cam)
                if pmember not in pose_names:
                    raise ValidationError(f"{pose_zip}: selected member {pmember} is missing")
                record["released_member"] = pmember
            if pose_source == "reextract" and not probe["constant_30fps"]:
                record["source_unusable"] = True
            stream_records[name] = record

    if pose_source == "released":
        with zipfile.ZipFile(pose_zip) as pz:
            for name, rec in stream_records.items():
                raw = pz.read(rec["released_member"])
                arr = pose_mod.validate_released_array(
                    pose_mod.load_npy_bytes(raw, rec["released_member"]), rec["released_member"])
                rec["released_sha256"] = sha256_bytes(raw)
                rec["pose_frames"] = int(arr.shape[0])

    group_rows = [
        {"video_id": v, "orientation_deg": o, "camera_id": f"cam{cam}",
         "signed_view_deg": sv, "stream": stream_name(v, cam)}
        for (v, o), (cam, sv) in sorted(groups.items())
    ]
    audit = {
        "schema": 1,
        "view_deg": view_deg,
        "pose_source": pose_source,
        "release_record": RELEASE_RECORD,
        "release_md5": {name: observed_md5[name] for name in required},
        "joint_order": "ok",
        "format_deviation": FORMAT_DEVIATION,
        "annotation_counts": counts,
        "groups": group_rows,
        "streams": stream_records,
    }
    return audit, reps


def check_public(args: argparse.Namespace) -> int:
    """Validate the release, select cameras, write results/public/file_audit.json."""
    audit, reps = build_audit(PUBLIC_DIR, args.view, args.pose_source)
    audit_bytes = (json.dumps(audit, indent=2, sort_keys=True) + "\n").encode("utf-8")
    atomic_publish([(AUDIT_PATH, audit_bytes)])
    if args.pose_source == "released":
        overlays = pose_mod.write_public_overlays(
            audit, reps, PUBLIC_DIR, DERIVED_DIR / "public")
        print(f"wrote {len(overlays)} public overlays under {DERIVED_DIR / 'public'}")
    c = audit["annotation_counts"]
    print(
        f"audit: {c['raw_reps']} reps, {c['targets']} targets, "
        f"{c['history_targets']} with history, {len(audit['streams'])} streams -> {AUDIT_PATH}"
    )
    return 0


# ---------------------------------------------------------------- local manifests

def read_csv_rows(path: Path, columns: tuple) -> list:
    path = Path(path)
    if not path.is_file():
        raise ValidationError(f"{path}: missing manifest")
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None or tuple(h.strip() for h in header) != columns:
            raise ValidationError(f"{path}: header must be {','.join(columns)}")
        rows = []
        for lineno, rec in enumerate(reader, start=2):
            if not rec or all(not c.strip() for c in rec):
                continue
            if len(rec) != len(columns):
                raise ValidationError(f"{path}:{lineno}: expected {len(columns)} columns, found {len(rec)}")
            rows.append((lineno, {k: v.strip() for k, v in zip(columns, rec)}))
    return rows


def _opt_int(raw: str):
    return int(raw) if raw != "" else None


def read_sessions(split_dir: Path) -> dict:
    split_dir = Path(split_dir)
    path = split_dir / "sessions.csv"
    sessions = {}
    for lineno, row in read_csv_rows(path, SESSION_COLUMNS):
        where = f"{path}:{lineno}"
        key = (row["person_id"], row["recording_id"])
        if not all(key):
            raise ValidationError(f"{where}: person_id and recording_id are required")
        if key in sessions:
            raise ValidationError(f"{where}: duplicate session {key[0]}/{key[1]}")
        fps = _int_field(row["fps"], "fps", where)
        if fps != FPS:
            raise ValidationError(f"{where}: session {key[0]}/{key[1]} fps is {fps}, must be {FPS}")
        view = _int_field(row["view_deg"], "view_deg", where)
        if row["sequence_arm"] not in ("A", "B"):
            raise ValidationError(f"{where}: sequence_arm must be A or B")
        if row["first_fault"] not in ("shallow", "inward"):
            raise ValidationError(f"{where}: first_fault must be shallow or inward")
        video_file = row["video_file"]
        rel = Path(video_file)
        if not video_file or rel.is_absolute() or ".." in rel.parts:
            raise ValidationError(
                f"{where}: video_file {video_file!r} for {key[0]}/{key[1]} must be a relative path inside {split_dir}")
        resolved = (split_dir / rel).resolve()
        try:
            resolved.relative_to(split_dir.resolve())
        except ValueError:
            raise ValidationError(
                f"{where}: video_file {video_file!r} for {key[0]}/{key[1]} resolves outside {split_dir}") from None
        if not resolved.is_file():
            raise ValidationError(f"{where}: video file {resolved} for {key[0]}/{key[1]} does not exist")
        sessions[key] = {
            "person_id": key[0], "recording_id": key[1],
            "video_path": resolved, "video_file": video_file,
            "fps": fps, "view_deg": view,
            "sequence_arm": row["sequence_arm"], "first_fault": row["first_fault"],
        }
    return sessions


def read_reps(split_dir: Path, sessions: dict) -> dict:
    """Return {(person, recording, rep_index): row}. Validates the full manifest."""
    path = Path(split_dir) / "reps.csv"
    rows: dict = {}
    per_session: dict = defaultdict(dict)
    for lineno, rec in read_csv_rows(path, REP_COLUMNS):
        where = f"{path}:{lineno}"
        skey = (rec["person_id"], rec["recording_id"])
        if skey not in sessions:
            raise ValidationError(f"{where}: rep row has no session {skey[0]}/{skey[1]} in sessions.csv")
        idx = _int_field(rec["rep_index"], "rep_index", where)
        key = (skey[0], skey[1], idx)
        name = f"{skey[0]}/{skey[1]}/{idx}"
        if idx in per_session[skey]:
            raise ValidationError(f"{where}: duplicate rep key {name}")
        if not 1 <= idx <= REPS_PER_SESSION:
            raise ValidationError(f"{where}: rep {name} index must be 1..{REPS_PER_SESSION}")
        status = rec["annotation_status"]
        start, end = _opt_int(rec["start_frame"]), _opt_int(rec["end_frame"])
        obs_label, obs_fault = _opt_int(rec["observed_label"]), rec["observed_fault"] or None
        instr_label = _int_field(rec["instructed_label"], "instructed_label", where)
        instr_fault = rec["instructed_fault"]
        if status == "ok":
            if start is None or end is None:
                raise ValidationError(f"{where}: rep {name} is ok but has no bounds")
            if obs_label == 1 and obs_fault != "none":
                raise ValidationError(f"{where}: rep {name} is correct (1) so observed_fault must be none")
            if obs_label == 0 and obs_fault not in ("shallow", "inward", "both", "undetermined"):
                raise ValidationError(f"{where}: rep {name} is incorrect (0) with invalid observed_fault {obs_fault!r}")
            if obs_label not in (0, 1):
                raise ValidationError(f"{where}: rep {name} is ok but observed_label is blank")
        elif status == "ambiguous":
            if start is None or end is None:
                raise ValidationError(f"{where}: ambiguous rep {name} requires bounds")
            if obs_label is not None or obs_fault is not None:
                raise ValidationError(f"{where}: ambiguous rep {name} must have blank observed fields")
        elif status == "missing":
            if start is not None or end is not None:
                raise ValidationError(f"{where}: missing rep {name} must have blank bounds")
            if obs_label is not None or obs_fault is not None:
                raise ValidationError(f"{where}: missing rep {name} must have blank observed fields")
        else:
            raise ValidationError(f"{where}: rep {name} has unknown annotation_status {status!r}")
        if start is not None and end is not None and (start < 0 or start > end):
            raise ValidationError(f"{where}: rep {name} has bounds {start}..{end}")
        row = {
            "person_id": skey[0], "recording_id": skey[1], "rep_index": idx,
            "start_frame": start, "end_frame": end,
            "instructed_label": instr_label, "instructed_fault": instr_fault,
            "observed_label": obs_label, "observed_fault": obs_fault,
            "annotation_status": status, "line": lineno,
        }
        per_session[skey][idx] = row
        rows[key] = row

    for skey, session in sessions.items():
        present = per_session.get(skey, {})
        for idx in range(1, REPS_PER_SESSION + 1):
            if idx not in present:
                raise ValidationError(
                    f"{path}: session {skey[0]}/{skey[1]} has no row for rep index {idx}")
        check_schedule(path, skey, session, present)
        check_overlaps(path, skey, present)
    return rows


def check_schedule(path, skey, session, present: dict) -> None:
    labels = ARM_LABELS[session["sequence_arm"]]
    expected_zero_faults = []
    for idx in range(1, REPS_PER_SESSION + 1):
        row = present[idx]
        name = f"{skey[0]}/{skey[1]}/{idx}"
        if row["instructed_label"] != labels[idx - 1]:
            raise ValidationError(
                f"{path}: rep {name} instructed_label {row['instructed_label']} does not match arm "
                f"{session['sequence_arm']}")
        if labels[idx - 1] == 1:
            if row["instructed_fault"] != "none":
                raise ValidationError(f"{path}: rep {name} instructed 1 must have instructed_fault none")
        else:
            expected_zero_faults.append((name, row["instructed_fault"]))
    first = session["first_fault"]
    other = "inward" if first == "shallow" else "shallow"
    for k, (name, fault) in enumerate(expected_zero_faults):
        want = first if k % 2 == 0 else other
        if fault != want:
            raise ValidationError(
                f"{path}: rep {name} instructed_fault {fault!r} breaks alternation (expected {want!r})")


def check_overlaps(path, skey, present: dict) -> None:
    spans = sorted(
        (row["start_frame"], row["end_frame"], f"{skey[0]}/{skey[1]}/{idx}")
        for idx, row in present.items() if row["start_frame"] is not None
    )
    prev = None
    for start, end, name in spans:
        if prev is not None and start <= prev[1]:
            raise ValidationError(f"{path}: rep {name} overlaps rep {prev[2]} ({start} <= {prev[1]})")
        if prev is None or end > prev[1]:
            prev = (start, end, name)
