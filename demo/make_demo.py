"""Build the local demo page (demo/index.html).

Reads only:
  data/derived/pilot/features.csv        per-rep features (pilot, 35 degrees)
  data/derived/pilot/qc.json             pilot gate result
  model/bundle.pkl                       the four frozen models
  results/web/summary.json (optional)    aggregate external validation, never predictions.csv
  data/local/pilot/*.norm.mp4            normalized takes (copied, not re-encoded)
  data/derived/pilot/landmark_check.png  pose overlay (copied)

Writes demo/index.html and demo/media/. Nothing under data/, src/ or model/ changes.

Per-rep probabilities for all four models come from the project's own scoring code
(src.train.build_inputs, incorrect_probability, smoothed_score), using inference-time
(chronological) history, as the frozen evaluation does. The page displays them; it does
not re-implement the models.

Run from the project root:  python demo/make_demo.py
"""

import json
import pickle
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DEMO = Path(__file__).resolve().parent
MEDIA = DEMO / "media"
FEATURES = ROOT / "data/derived/pilot/features.csv"
QC = ROOT / "data/derived/pilot/qc.json"
BUNDLE = ROOT / "model/bundle.pkl"
OVERLAY = ROOT / "data/derived/pilot/landmark_check.png"
LOCAL_PILOT = ROOT / "data/local/pilot"
VALIDATION = ROOT / "results/web/summary.json"

sys.path.insert(0, str(ROOT))
from src.features import attach_history  # noqa: E402
from src.train import MODEL_IDS, build_inputs, incorrect_probability, smoothed_score  # noqa: E402

MODEL_LABELS = {
    "current": "Single rep",
    "history": "3-rep history",
    "history_only": "History only",
    "smoothed": "Smoothed",
}

# Scored take first; the rest are shown but not scored.
TAKES = [
    ("trial_35", "35° re-shoot", "trial_35.norm.mp4", True),
    ("pilot_35", "35° pilot", "pilot_35.norm.mp4", False),
    ("pilot_45", "45° pilot", "pilot_45.norm.mp4", False),
    ("pilot_55", "55° pilot", "pilot_55.norm.mp4", False),
]

TABLE_COLUMNS = [
    "rep_index", "fault", "feature_status", "duration_seconds",
    "knee_flex_max", "hip_flex_max", "torso_tilt_max", "knee_ankle_ratio_min",
]

VALIDATION_FIELDS = ("balanced_accuracy", "recall_correct", "recall_incorrect",
                     "n_correct", "n_incorrect")


def fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    sys.exit(1)


def clean(value):
    """NaN becomes None, so the page shows a dash instead of a fake zero."""
    if pd.isna(value):
        return None
    if isinstance(value, (float, np.floating)):
        return round(float(value), 4)
    return value


def load_bundle() -> dict:
    bundle = pickle.loads(BUNDLE.read_bytes())
    # Pickled with sklearn 1.4.2; this environment has a newer sklearn that expects one
    # extra private attribute on SimpleImputer. Set it on the loaded objects only.
    for m in ("current", "history", "history_only"):  # 'smoothed' reuses the current pipeline
        imp = bundle[m]["pipeline"].named_steps["impute"]
        if not hasattr(imp, "_fill_dtype"):
            imp._fill_dtype = imp.statistics_.dtype
    return bundle


def score_all_models(df: pd.DataFrame, bundle: dict) -> dict:
    """Return {model_id: {rep_index: p_incorrect}} using the project's scoring code."""
    cur = bundle["current"]
    columns = list(cur["features"])
    rows = df.to_dict("records")
    attach_history(rows)  # sets r["history"]: the three predecessor keys, or None

    out = {}
    for m in MODEL_IDS:
        needs_history = m != "current"
        targets = [r for r in rows
                   if r["feature_status"] == "ok" and (not needs_history or r["history"] is not None)]
        if not targets:
            out[m] = {}
            continue
        inputs = build_inputs(m, rows, targets=targets, columns=columns, purpose="inference")
        if m == "smoothed":
            # The smoothed model reuses the current pipeline, with the selected weight.
            p = smoothed_score(cur["pipeline"], inputs, bundle["current"]["smoothing"]["w"])
        else:
            p = incorrect_probability(bundle[m]["pipeline"], inputs.X)
        out[m] = {int(t["rep_index"]): float(v) for t, v in zip(targets, p)}
    return out


def model_thresholds(bundle: dict) -> dict:
    thr = {m: float(bundle[m]["threshold"]) for m in ("current", "history", "history_only")}
    thr["smoothed"] = float(bundle["current"]["smoothing"]["threshold"])
    return thr


def load_validation():
    """Aggregates only. Never reads predictions.csv (contains person IDs).

    Returns None when the file is absent, so the page shows the pending state.
    """
    if not VALIDATION.exists():
        return None
    s = json.loads(VALIDATION.read_text())
    return {
        "n_clips": int(s["n_clips"]),
        "n_people": int(s["n_people"]),
        "n_reps": int(s["n_reps"]),
        "models": {m: {k: s["models"][m][k] for k in VALIDATION_FIELDS} for m in MODEL_IDS},
    }


def main() -> None:
    for path in (FEATURES, QC, BUNDLE, OVERLAY):
        if not path.exists():
            fail(f"missing input: {path}")
    for _, _, name, _ in TAKES:
        if not (LOCAL_PILOT / name).exists():
            fail(f"missing take: {LOCAL_PILOT / name}")

    df = pd.read_csv(FEATURES)
    gate = json.loads(QC.read_text())["pilot_gate"]
    bundle = load_bundle()

    if int(bundle["current"]["view_deg"]) != 35:
        fail(f"bundle is for {bundle['current']['view_deg']} degrees; this page expects 35")
    feature_cols = list(bundle["current"]["features"])
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        fail(f"features.csv lacks model columns: {missing}")

    probs = score_all_models(df, bundle)
    thr = model_thresholds(bundle)

    # Build-time check: the smoothed model with w=1 must equal the single-rep model.
    w = bundle["current"]["smoothing"]["w"]
    if w == 1:
        for rep, p in probs["smoothed"].items():
            if abs(p - probs["current"][rep]) > 1e-9:
                fail(f"smoothed != current at rep {rep} although w=1")
        print("check: smoothed (w=1) equals single-rep model on every scored rep")

    reps = []
    for _, row in df.iterrows():
        idx = int(row["rep_index"])
        p = {m: (round(probs[m][idx], 4) if idx in probs[m] else None) for m in MODEL_IDS}
        flags = {m: (None if p[m] is None else bool(p[m] >= thr[m])) for m in MODEL_IDS}
        reps.append({
            "rep_index": idx,
            "fault": row["fault"],
            "feature_status": row["feature_status"],
            "table": {c: clean(row[c]) for c in TABLE_COLUMNS},
            "p": p,
            "flag": flags,
        })

    models = [{
        "id": m,
        "label": MODEL_LABELS[m],
        "threshold": thr[m],
        "n_scored": len(probs[m]),
        "weight": w if m == "smoothed" else None,
    } for m in MODEL_IDS]

    counts = {
        "reps": int(len(df)),
        "pose_ok": int((df["feature_status"] == "ok").sum()),
        "labelled_reps": int(gate["of"]),
        "valid_targets": int(gate["valid_targets"]),
        "required": int(gate["required"]),
        "passed": bool(gate["passed"]),
    }

    # Media: copy only. No re-encoding, per the capture protocol.
    MEDIA.mkdir(parents=True, exist_ok=True)
    for old in DEMO.glob("*.mp4"):
        old.unlink()
    takes = []
    for key, label, name, scored in TAKES:
        shutil.copyfile(LOCAL_PILOT / name, MEDIA / name)
        takes.append({"key": key, "label": label, "src": f"media/{name}", "scored": scored})
    shutil.copyfile(OVERLAY, MEDIA / "pose_overlay.png")

    payload = json.dumps({
        "reps": reps, "counts": counts, "models": models, "takes": takes,
        "gate": gate, "validation": load_validation(),
        "view_deg": int(bundle["current"]["view_deg"]),
        "n_people": int(bundle["current"]["n_people"]),
    }, ensure_ascii=False)
    html = TEMPLATE.replace("__DATA__", payload.replace("</", "<\\/"))
    (DEMO / "index.html").write_text(html)
    print(f"wrote {DEMO / 'index.html'}")
    print(json.dumps({"counts": counts, "scored_per_model": {m["id"]: m["n_scored"] for m in models}}))


TEMPLATE = Path(__file__).with_name("template.html").read_text(encoding="utf-8") \
    if Path(__file__).with_name("template.html").exists() else ""


if __name__ == "__main__":
    if not TEMPLATE:
        fail("demo/template.html is missing")
    main()
