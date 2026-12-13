"""External validation of the frozen KineSquat models on a small set of labeled web clips.

This is not the test set. It never tunes anything and never touches data/local/final.

    python tools/validate_web.py fetch   # sources.csv -> clips/<clip_id>.mp4 (yt-dlp + ffmpeg)
    python tools/validate_web.py score   # reps.csv + clips -> results/web/

Inputs live in data/local/web/:

sources.csv  clip_id, url, licence, person_id, start_s, end_s, view_deg, notes
reps.csv     clip_id, rep_index, start_frame, end_frame, observed_label, observed_fault

Frame indices in reps.csv refer to the normalized clip. observed_label is 1 (correct),
0 (incorrect) or blank (ambiguous; the rep is still used as history context).
rep_index may have gaps where a non-squat was dropped; a gap breaks the history window.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import ValidationError  # noqa: E402
from src import pose as pmod  # noqa: E402
from src.data import FPS, ROOT  # noqa: E402
from src.evaluate import load_bundle, score_reps  # noqa: E402
from src.features import _blank_row, _with_score, score_rep  # noqa: E402
from src.train import MODEL_IDS  # noqa: E402

WEB_DIR = ROOT / "data" / "local" / "web"
CLIPS_DIR = WEB_DIR / "clips"
OUT_DIR = ROOT / "results" / "web"
MODEL_DIRS = (ROOT / "results" / "public" / "model", ROOT / "model")
SOURCE_COLUMNS = ("clip_id", "url", "licence", "person_id", "start_s", "end_s", "view_deg")
REP_COLUMNS = ("clip_id", "rep_index", "start_frame", "end_frame", "observed_label", "observed_fault")
FAULTS = {1: {"none"}, 0: {"shallow", "inward", "both", "undetermined"}}


def read_csv(path: Path, required: tuple) -> list:
    if not path.is_file():
        raise ValidationError(f"{path}: missing")
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValidationError(f"{path}: missing columns {sorted(missing)}")
        return [{k: (v or "").strip() for k, v in row.items()} for row in reader]


def read_sources() -> dict:
    sources = {}
    for row in read_csv(WEB_DIR / "sources.csv", SOURCE_COLUMNS):
        if row["clip_id"] in sources:
            raise ValidationError(f"sources.csv: duplicate clip_id {row['clip_id']}")
        sources[row["clip_id"]] = row
    return sources


def fetch(_args) -> int:
    for tool in ("yt-dlp", "ffmpeg"):
        if not shutil.which(tool):
            raise ValidationError(f"{tool} not found on PATH (brew install {tool})")
    raw_dir = WEB_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    for clip_id, src in sorted(read_sources().items()):
        out = CLIPS_DIR / f"{clip_id}.mp4"
        if out.exists():
            print(f"skip   {clip_id} (exists)")
            continue
        # One download per source video, shared by every clip cut from it.
        video_key = src["url"].rstrip("/").rsplit("=", 1)[-1].rsplit("/", 1)[-1]
        raw = raw_dir / f"{video_key}.mp4"
        if not raw.exists():
            subprocess.run(["yt-dlp", "-f", "bv*[ext=mp4]/bv*/b", "--remux-video", "mp4",
                            "-o", str(raw), src["url"]], check=True)
        cut = ["-ss", src["start_s"]] if src["start_s"] else []
        cut += ["-to", src["end_s"]] if src["end_s"] else []
        # Same normalization as docs/capture_protocol.md: one upright constant-30-fps stream, no audio.
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *cut, "-i", str(raw), "-map", "0:v:0",
                        "-vf", f"fps={FPS}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(out)],
                       check=True)
        print(f"wrote  {out.relative_to(ROOT)}")
    return 0


def read_reps(sources: dict) -> dict:
    """{clip_id: [rep dict sorted by rep_index]}, rejecting gaps and bad labels."""
    by_clip: dict = {}
    for n, row in enumerate(read_csv(WEB_DIR / "reps.csv", REP_COLUMNS), start=2):
        where = f"reps.csv:{n}"
        if row["clip_id"] not in sources:
            raise ValidationError(f"{where}: clip_id {row['clip_id']} not in sources.csv")
        label = int(row["observed_label"]) if row["observed_label"] else None
        fault = row["observed_fault"] or None
        if label is not None and fault not in FAULTS.get(label, ()):
            raise ValidationError(f"{where}: observed_fault {fault!r} invalid for label {label}")
        start, end = int(row["start_frame"]), int(row["end_frame"])
        if not 0 <= start < end:
            raise ValidationError(f"{where}: bad bounds {start}..{end}")
        by_clip.setdefault(row["clip_id"], []).append(
            {"rep_index": int(row["rep_index"]), "start": start, "end": end, "label": label, "fault": fault})
    for clip_id, reps in by_clip.items():
        reps.sort(key=lambda r: r["rep_index"])
        idx = [r["rep_index"] for r in reps]
        if idx[0] < 1 or len(set(idx)) != len(idx):
            raise ValidationError(f"reps.csv: clip {clip_id} rep_index must be unique and >= 1 (gaps allowed)")
        for a, b in zip(reps, reps[1:]):
            if b["start"] <= a["end"]:
                raise ValidationError(f"reps.csv: clip {clip_id} reps {a['rep_index']} and {b['rep_index']} overlap")
    return by_clip


def build_rows(sources: dict, by_clip: dict) -> list:
    rows = []
    for clip_id, reps in sorted(by_clip.items()):
        video = CLIPS_DIR / f"{clip_id}.mp4"
        pmod.require_local_video(video)
        print(f"pose   {clip_id}")
        # Same extractor and settings; draft_reps.py caches its output per clip.
        cache = WEB_DIR / "pose_cache" / f"{clip_id}.npy"
        if cache.exists() and cache.stat().st_mtime > video.stat().st_mtime:
            lm = np.load(cache)
        else:
            lm = pmod.extract_video(video)
        view = int(sources[clip_id]["view_deg"]) if sources[clip_id]["view_deg"] else None
        for r in reps:
            row = _blank_row(
                source="web", person_id=sources[clip_id]["person_id"], recording_id=clip_id,
                orientation_deg=0, rep_index=r["rep_index"], camera_id="web", view_deg=view,
                start_frame=r["start"], end_frame=r["end"], fps=FPS, raw_label=r["label"],
                target_eligible=int(r["label"] is not None), fault=r["fault"], annotation_status="ok",
            )
            rows.append(_with_score(row, score_rep(lm, r["start"], r["end"], FPS)))
    return rows


def metrics(results: list, model: str) -> dict:
    """Pooled balanced accuracy, incorrect-rep recall and per-fault recall over labeled scored reps."""
    scored = [x for x in results if model in x["scores"] and x["row"]["raw_label"] is not None]
    hits = Counter()
    totals = Counter()
    for x in scored:
        label, pred_incorrect = x["row"]["raw_label"], x["scores"][model][1]
        cls = "correct" if label == 1 else x["row"]["fault"]
        totals[cls] += 1
        hits[cls] += int(pred_incorrect == (label == 0))
    n_c = totals["correct"]
    n_i = sum(v for k, v in totals.items() if k != "correct")
    h_i = sum(v for k, v in hits.items() if k != "correct")
    rec_c = hits["correct"] / n_c if n_c else None
    rec_i = h_i / n_i if n_i else None
    return {
        "n_scored": len(scored), "n_correct": n_c, "n_incorrect": n_i,
        "balanced_accuracy": (rec_c + rec_i) / 2 if n_c and n_i else None,
        "recall_correct": rec_c, "recall_incorrect": rec_i,
        "recall_by_class": {k: hits[k] / totals[k] for k in sorted(totals)},
        "n_by_class": dict(sorted(totals.items())),
    }


def score(args) -> int:
    model_dir = Path(args.model_dir) if args.model_dir else next(
        (d for d in MODEL_DIRS if (d / "bundle.pkl").is_file()), None)
    if model_dir is None:
        raise ValidationError("no bundle.pkl found; run `python -m src train` first or pass --model-dir")
    sources = read_sources()
    rows = build_rows(sources, read_reps(sources))
    results = score_reps(rows, load_bundle(model_dir))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["clip_id", "person_id", "rep_index", "view_deg", "observed_label", "observed_fault",
                    "feature_status", "role", *[f"{m}_{c}" for m in MODEL_IDS for c in ("p_incorrect", "pred")]])
        for x in results:
            r = x["row"]
            cells = []
            for m in MODEL_IDS:
                p, pred = x["scores"].get(m, (None, None))
                cells += ["" if p is None else f"{p:.4f}", "" if pred is None else int(pred)]
            w.writerow([r["recording_id"], r["person_id"], r["rep_index"], r["view_deg"] or "",
                        "" if r["raw_label"] is None else r["raw_label"], r["fault"] or "",
                        r["feature_status"], x["role"], *cells])

    summary = {
        "note": "External validation on web clips; not the KineSquat test set. Frozen models, no tuning.",
        "model_dir": str(model_dir.relative_to(ROOT) if model_dir.is_relative_to(ROOT) else model_dir),
        "n_clips": len({r["recording_id"] for r in rows}),
        "n_people": len({r["person_id"] for r in rows}),
        "n_reps": len(rows),
        "feature_status": dict(Counter(r["feature_status"] for r in rows)),
        "roles": dict(Counter(x["role"] for x in results)),
        "models": {m: metrics(results, m) for m in MODEL_IDS},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download, cut and normalize clips listed in sources.csv").set_defaults(func=fetch)
    s = sub.add_parser("score", help="score labeled reps with the frozen models")
    s.add_argument("--model-dir", help="directory holding bundle.pkl (default: results/public/model, then model/)")
    s.set_defaults(func=score)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
