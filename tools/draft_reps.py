"""Draft rep bounds for the web clips and prepare blind labeling material.

    python tools/draft_reps.py draft   # clips -> reps_draft.csv + labeling/<rep_id>.jpg + labels.csv
    python tools/draft_reps.py merge   # labels.csv (filled in) + reps_draft.csv -> reps.csv

Bounds come from the hip-to-ankle height over torso length, the same pose pipeline as the
models use. They are drafts: check them, and edit start/end frames in reps_draft.csv if needed.
Labeling sheets are named by a shuffled opaque id (seed 441) so the labeler sees no clip name.
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import pose as pmod  # noqa: E402
from src.data import ROOT  # noqa: E402

WEB_DIR = ROOT / "data" / "local" / "web"
CLIPS_DIR = WEB_DIR / "clips"
SHEET_DIR = WEB_DIR / "labeling"
DRAFT = WEB_DIR / "reps_draft.csv"
LABELS = WEB_DIR / "labels.csv"
REPS = WEB_DIR / "reps.csv"
SEED = 441
MIN_PROMINENCE = 0.06  # in torso lengths; mini squats move about 0.1-0.2


def height_signal(lm: np.ndarray) -> np.ndarray:
    """(ankle_y - hip_y) / median torso of the clip, NaN where the legs are not visible.

    A per-clip scale, not per-frame: a forward lean shortens the 2D torso as the hip drops,
    which would cancel the signal (the failure seen in the pilot).
    """
    sh = lm[:, [11, 12], :2].mean(1)
    hip = lm[:, [23, 24], :2].mean(1)
    ank = lm[:, [27, 28], :2].mean(1)
    torso = np.linalg.norm(sh - hip, axis=1)
    vis = (lm[:, [23, 24, 25, 26, 27, 28], 3] > 0.5).all(1) & (torso > 1)
    scale = np.nanmedian(np.where(vis, torso, np.nan))
    q = (ank[:, 1] - hip[:, 1]) / scale
    q[~vis] = np.nan
    return q


def detect_reps(q: np.ndarray) -> list:
    """[(start, bottom, end)] frames. A rep runs from the start of descent back to standing."""
    idx = np.arange(len(q))
    ok = ~np.isnan(q)
    if ok.sum() < 30:
        return []
    filled = np.interp(idx, idx[ok], q[ok])
    smooth = np.convolve(filled, np.ones(5) / 5, mode="same")
    span = np.nanpercentile(q, 95) - np.nanpercentile(q, 5)
    bottoms, _ = find_peaks(-smooth, prominence=max(MIN_PROMINENCE, 0.3 * span), distance=20)
    reps, prev_end = [], -1
    for k, b in enumerate(bottoms):
        lo = bottoms[k - 1] if k else 0
        hi = bottoms[k + 1] if k + 1 < len(bottoms) else len(q) - 1
        left_top = lo + int(np.argmax(smooth[lo:b + 1]))
        right_top = b + int(np.argmax(smooth[b:hi + 1]))
        drop_l = smooth[left_top] - smooth[b]
        drop_r = smooth[right_top] - smooth[b]
        start = b
        while start > left_top and smooth[start - 1] < smooth[left_top] - 0.1 * drop_l:
            start -= 1
        end = b
        while end < right_top and smooth[end + 1] < smooth[right_top] - 0.1 * drop_r:
            end += 1
        start = max(start - 2, prev_end + 1, 0)
        end = min(end + 2, len(q) - 1)
        if end - start >= 15:
            reps.append((start, int(b), end))
            prev_end = end
    return reps


def sheet(video: Path, frames: list, title: str) -> np.ndarray:
    import cv2

    cells = []
    for name, f in frames:
        img = pmod.read_frame(video, f)
        img = cv2.resize(img, (int(360 * img.shape[1] / img.shape[0]), 360))
        cv2.putText(img, f"{name} (frame {f})", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cells.append(img)
    row = np.hstack(cells)
    bar = np.zeros((40, row.shape[1], 3), np.uint8)
    cv2.putText(bar, title, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return np.vstack([bar, row])


def draft() -> int:
    import cv2

    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    with (WEB_DIR / "sources.csv").open(newline="") as fh:
        listed = [r["clip_id"].strip() for r in csv.DictReader(fh)]
    rows = []
    for video in sorted(CLIPS_DIR / f"{c}.mp4" for c in listed):
        pmod.require_local_video(video)
        cache = WEB_DIR / "pose_cache" / f"{video.stem}.npy"
        if cache.exists() and cache.stat().st_mtime > video.stat().st_mtime:
            lm = np.load(cache)
        else:
            lm = pmod.extract_video(video)
            cache.parent.mkdir(exist_ok=True)
            np.save(cache, lm)
        reps = detect_reps(height_signal(lm))
        print(f"{video.stem}: {len(reps)} reps")
        for i, (s, b, e) in enumerate(reps, start=1):
            rows.append({"clip_id": video.stem, "rep_index": i, "start_frame": s, "bottom_frame": b,
                         "end_frame": e})
    rng = random.Random(SEED)
    ids = [f"r{n:03d}" for n in range(1, len(rows) + 1)]
    rng.shuffle(ids)
    for row, rid in zip(rows, ids):
        row["rep_id"] = rid
        mid_descent = (row["start_frame"] + row["bottom_frame"]) // 2
        img = sheet(CLIPS_DIR / f"{row['clip_id']}.mp4",
                    [("start", row["start_frame"]), ("descent", mid_descent), ("bottom", row["bottom_frame"]),
                     ("end", row["end_frame"])], f"rep {rid}")
        cv2.imwrite(str(SHEET_DIR / f"{rid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    with DRAFT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, ["rep_id", "clip_id", "rep_index", "start_frame", "bottom_frame", "end_frame"])
        w.writeheader()
        w.writerows(rows)
    if not LABELS.exists():
        with LABELS.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["rep_id", "observed_label", "observed_fault", "comment"])
            for rid in sorted(ids):
                w.writerow([rid, "", "", ""])
    print(f"{len(rows)} reps -> {DRAFT.relative_to(ROOT)}, sheets in {SHEET_DIR.relative_to(ROOT)}, "
          f"fill {LABELS.relative_to(ROOT)}")
    return 0


def merge() -> int:
    """Join filled labels onto the drafts. Unlabeled reps stay as unlabeled history context."""
    with DRAFT.open(newline="") as fh:
        drafts = list(csv.DictReader(fh))
    with LABELS.open(newline="") as fh:
        labels = {r["rep_id"]: r for r in csv.DictReader(fh)}
    out, n_labeled = [], 0
    for d in drafts:
        lab = labels.get(d["rep_id"], {})
        value = (lab.get("observed_label") or "").strip()
        if value.lower() == "drop":
            continue
        fault = (lab.get("observed_fault") or "").strip()
        if value == "1" and not fault:
            fault = "none"
        n_labeled += value in ("0", "1")
        # Keep the drafted rep_index: a dropped rep leaves a gap, and a gap breaks history
        # (it is never bridged, as in the spec).
        out.append({"clip_id": d["clip_id"], "rep_index": int(d["rep_index"]),
                    "start_frame": d["start_frame"], "end_frame": d["end_frame"],
                    "observed_label": value if value in ("0", "1") else "",
                    "observed_fault": fault if value in ("0", "1") else ""})
    with REPS.open("w", newline="") as fh:
        w = csv.DictWriter(fh, ["clip_id", "rep_index", "start_frame", "end_frame", "observed_label",
                                "observed_fault"])
        w.writeheader()
        w.writerows(sorted(out, key=lambda r: (r["clip_id"], r["rep_index"])))
    print(f"{len(out)} reps ({n_labeled} labeled) -> {REPS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("draft", "merge"):
        sys.exit("usage: python tools/draft_reps.py draft|merge")
    sys.exit(draft() if cmd == "draft" else merge())
