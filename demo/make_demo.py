"""Build the local demo page (demo/index.html) from the final test run.

Reads only:
  results/final/{summary.json,metrics.csv,predictions.csv}   the frozen final evaluation
  data/derived/final/features.csv                            per-rep features
  data/local/final/{sessions.csv,reps.csv,*.norm.mp4}        test recordings and rep bounds
  results/web/summary.json (optional)                        aggregate external validation

Writes demo/index.html and copies the test videos into demo/media/ (no re-encoding).
Nothing is re-scored: probabilities and predictions are the ones the evaluation wrote.
Participants appear only by ID. Copied videos are named by ID, e.g. media/P01.norm.mp4.

Run from the project root:  python demo/make_demo.py
"""

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO = Path(__file__).resolve().parent
MEDIA = DEMO / "media"
FINAL = ROOT / "results/final"
RECORDINGS = ROOT / "data/local/final"
FEATURES = ROOT / "data/derived/final/features.csv"
VALIDATION = ROOT / "results/web/summary.json"

MODELS = [("current", "Single rep"), ("history", "3-rep history"),
          ("history_only", "History only"), ("smoothed", "Smoothed")]
FEATURE_COLUMNS = ("knee_flex_max", "hip_flex_max", "torso_tilt_max", "knee_ankle_ratio_min")
VALIDATION_FIELDS = ("balanced_accuracy", "recall_correct", "recall_incorrect",
                     "n_correct", "n_incorrect")


def fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    sys.exit(1)


def read_csv(path: Path) -> list:
    if not path.is_file():
        fail(f"missing input: {path}")
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(text: str):
    return round(float(text), 4) if text not in ("", "NA", None) else None


def load_validation():
    """Aggregates only. Returns None when the file is absent."""
    if not VALIDATION.exists():
        return None
    s = json.loads(VALIDATION.read_text())
    return {
        "n_clips": s["n_clips"], "n_people": s["n_people"], "n_reps": s["n_reps"],
        "models": {m: {k: s["models"][m][k] for k in VALIDATION_FIELDS} for m, _ in MODELS},
    }


def main() -> None:
    summary = json.loads((FINAL / "summary.json").read_text())
    # The page must show exactly what was evaluated.
    for name in ("metrics.csv", "predictions.csv"):
        if sha256(FINAL / name) != summary["output_sha256"][name]:
            fail(f"{FINAL / name} differs from the evaluation's summary.json")

    predictions = read_csv(FINAL / "predictions.csv")
    metrics = read_csv(FINAL / "metrics.csv")
    features = {(r["person_id"], r["rep_index"]): r for r in read_csv(FEATURES)}
    bounds = {(r["person_id"], r["rep_index"]): r for r in read_csv(RECORDINGS / "reps.csv")}
    sessions = read_csv(RECORDINGS / "sessions.csv")

    def metric(name, model="", group="", person=""):
        for r in metrics:
            if (r["metric"], r["model"], r["group"], r["person_id"]) == (name, model, group, person):
                return r
        fail(f"metrics.csv lacks {name} {model} {group} {person}")

    MEDIA.mkdir(parents=True, exist_ok=True)
    people = []
    for s in sessions:
        pid, video = s["person_id"], RECORDINGS / s["video_file"]
        if sha256(video) != summary["input_sha256"][f"data/local/final/{s['video_file']}"]:
            fail(f"{video} is not the recording that was evaluated")
        media_name = pid + "".join(video.suffixes)
        shutil.copyfile(video, MEDIA / media_name)
        fps = float(s["fps"])

        reps = []
        for p in (r for r in predictions if r["person_id"] == pid):
            key = (pid, p["rep_index"])
            label = p["observed_label"]
            reps.append({
                "rep": int(p["rep_index"]),
                "start": round(int(bounds[key]["start_frame"]) / fps, 2),
                "fault": p["observed_fault"],
                "incorrect": None if label == "" else label == "0",
                "compared": p["comparison_set"] == "1",
                "why": p["exclusion_reason"],
                "p": {m: number(p[f"{m}_p_incorrect"]) for m, _ in MODELS},
                "flag": {m: (None if p[f"{m}_pred"] == "" else p[f"{m}_pred"] == "1") for m, _ in MODELS},
                "f": {c: number(features[key][c]) for c in FEATURE_COLUMNS},
            })
        people.append({
            "id": pid, "src": f"media/{media_name}",
            "reps": reps,
            "ba": {m: number(metric("balanced_accuracy", m, person=pid)["value"]) for m, _ in MODELS},
        })

    def hits(name, model, group):
        r = metric(name, model, group)
        return [int(r["numerator"]), int(r["denominator"])]

    payload = json.dumps({
        "models": [{"id": m, "label": label} for m, label in MODELS],
        "people": people,
        "mean_ba": summary["person_mean_balanced_accuracy"],
        "decision": summary["decision"],
        "criteria": summary["criteria"],
        "paired": summary["paired"],
        "recall": [{"label": label, "hits": {m: hits(name, m, group) for m, _ in MODELS}}
                   for label, name, group in (
                       ("Good reps passed", "fault_correct_predictions", "none"),
                       ("Shallow reps caught", "fault_incorrect_recall", "shallow"),
                       ("Inward-knee reps caught", "fault_incorrect_recall", "inward"),
                       ("Correct → incorrect changes", "transition_hits", "correct_to_incorrect"),
                       ("Incorrect → correct changes", "transition_hits", "incorrect_to_correct"),
                   )],
        "validation": load_validation(),
    }, ensure_ascii=False)

    template = Path(__file__).with_name("template.html").read_text(encoding="utf-8")
    (DEMO / "index.html").write_text(template.replace("__DATA__", payload.replace("</", "<\\/")),
                                     encoding="utf-8")
    print(f"wrote {DEMO / 'index.html'}: {len(people)} participants, "
          f"{sum(len(p['reps']) for p in people)} reps")


if __name__ == "__main__":
    main()
