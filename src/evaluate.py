"""Phase 4, part 1: provenance, score-set rules, per-rep scoring, and the staged output tables.

`verify_provenance` runs before `bundle.pkl` is deserialized; nothing here opens the bundle for
loading until it has passed. Metrics, the decision rule and publication to `results/final/` are
a later change. Semantic label: 1 = correct, 0 = incorrect; scores are p(incorrect).
"""

from __future__ import annotations

import csv
import io
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from src import ValidationError
from src.data import ROOT, atomic_publish, rel_key, sha256_file
from src.features import (CONVENTIONS, GATE_REPS, attach_history, csv_to_rows, package_versions, row_key)
from src.train import (BUNDLE_KEYS, MODEL_IDS, build_inputs, incorrect_probability, predict_incorrect,
                       smoothed_score)

STAGING_DIR = ROOT / "results" / "final_staging"
WARMUP_REPS = (1, 2, 3)
FROZEN_SRC_CODE = ("data.py", "pose.py", "features.py")
_load_pickle = pickle.loads  # a seam: tests assert it is never reached on a failed verification


# ---------------------------------------------------------------- provenance

def _installed_packages() -> list:
    from src.train import _installed_packages as installed
    return installed()


def _check_hash_map(freeze: dict, root: Path) -> None:
    for key, digest in sorted(freeze["sha256"].items()):
        path = root / key
        if not path.is_file():
            raise ValidationError(f"{path}: listed in freeze.json but missing")
        if sha256_file(path) != digest:
            raise ValidationError(f"{path}: SHA-256 differs from freeze.json")


def _check_environment(freeze: dict, freeze_path: Path) -> None:
    if freeze["python"] != package_versions()["python"]:
        raise ValidationError(
            f"python {package_versions()['python']} differs from {freeze['python']} recorded in {freeze_path}")
    recorded, now = set(freeze["packages"]), set(_installed_packages())
    diff = sorted(recorded ^ now)
    if diff:
        raise ValidationError(f"installed packages differ from {freeze_path} (first difference: {diff[0]})")


def _check_capture_lock(lock_path: Path, root: Path) -> dict:
    if not lock_path.is_file():
        raise ValidationError(f"{lock_path}: missing; the final capture was never locked")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))["files"]
    for key, digest in sorted(lock.items()):
        path = root / key
        if not path.is_file():
            raise ValidationError(f"{path}: listed in {lock_path} but missing")
        if sha256_file(path) != digest:
            raise ValidationError(f"{path}: SHA-256 differs from the capture lock {lock_path}")
    return lock


def _check_final_qc(freeze: dict, lock: dict, root: Path, derived_dir: Path):
    qc_path, csv_path = derived_dir / "qc.json", derived_dir / "features.csv"
    if not qc_path.is_file():
        raise ValidationError(f"{qc_path}: missing; run features --split final")
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    if qc.get("split") != "final":
        raise ValidationError(f"{qc_path}: split is {qc.get('split')!r}, expected 'final'")
    if not csv_path.is_file():
        raise ValidationError(f"{csv_path}: missing feature table")
    data = csv_path.read_bytes()
    from src.data import sha256_bytes
    if sha256_bytes(data) != qc["features_csv"]["sha256"]:
        raise ValidationError(f"{csv_path}: SHA-256 differs from {qc_path}; the table was edited after QC")

    # The QC must describe exactly the locked files. A regenerated QC never replaces the lock.
    locked_in_qc = {k: v for k, v in qc["inputs"].items() if k.startswith("data/local/final/")}
    for key in sorted(set(lock) | set(locked_in_qc)):
        if lock.get(key) != locked_in_qc.get(key):
            raise ValidationError(f"{root / key}: final QC {qc_path} disagrees with the capture lock")

    audit_key = next((k for k in freeze["sha256"] if k.endswith("file_audit.json")), None)
    if audit_key is None or qc["inputs"].get(audit_key) != freeze["sha256"][audit_key]:
        raise ValidationError(f"{root / (audit_key or 'results/public/file_audit.json')}: "
                              f"final QC {qc_path} was built against a different public audit")
    if qc.get("view_deg") != freeze["view_deg"]:
        raise ValidationError(
            f"{qc_path}: view {qc.get('view_deg')} differs from the frozen view {freeze['view_deg']}")
    # pose_source may differ by design (released public poses, video-extracted final poses):
    # extractor settings are compared only where both sides use shared video extraction.
    if qc.get("pose_source") != "video":
        raise ValidationError(f"{qc_path}: final pose_source is {qc.get('pose_source')!r}, expected 'video'")
    for name in FROZEN_SRC_CODE:
        if qc["code_sha256"].get(name) != sha256_file(root / "src" / name):
            raise ValidationError(f"{root / 'src' / name}: code differs from the code recorded in {qc_path}")
    now = package_versions()
    for name in sorted(set(now) | set(qc["packages"])):
        if now.get(name) != qc["packages"].get(name):
            raise ValidationError(
                f"package {name}: version {now.get(name)} differs from {qc['packages'].get(name)} "
                f"recorded in {qc_path}")
    if qc.get("conventions") != json.loads(json.dumps(CONVENTIONS)):
        raise ValidationError(f"{qc_path}: feature and coordinate conventions differ from the current code")
    return qc, csv_to_rows(data, str(csv_path))


def verify_provenance(freeze_dir, final_dir, *, root=ROOT, derived_dir=None) -> tuple:
    """Verify freeze, environment, capture lock and final QC. Returns (freeze record, final rows).

    `final_dir` is the local final directory holding `capture_lock.json`. `bundle.pkl` is only
    hashed here, never deserialized. Any mismatch raises ValidationError naming the path.
    """
    root, freeze_dir, final_dir = Path(root), Path(freeze_dir), Path(final_dir)
    derived_dir = Path(derived_dir) if derived_dir else root / "data" / "derived" / "final"
    freeze_path = freeze_dir / "freeze.json"
    if not freeze_path.is_file():
        raise ValidationError(f"{freeze_path}: missing; the model has not been frozen")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    _check_hash_map(freeze, root)
    _check_environment(freeze, freeze_path)
    lock = _check_capture_lock(final_dir / "capture_lock.json", root)
    _, rows = _check_final_qc(freeze, lock, root, derived_dir)
    return freeze, rows


def load_bundle(freeze_dir) -> dict:
    """Deserialize the bundle. Call only after `verify_provenance` has passed."""
    bundle = _load_pickle((Path(freeze_dir) / "bundle.pkl").read_bytes())
    if tuple(sorted(bundle)) != tuple(sorted(BUNDLE_KEYS)):
        raise ValidationError(f"{Path(freeze_dir) / 'bundle.pkl'}: keys {sorted(bundle)} differ from {sorted(BUNDLE_KEYS)}")
    return bundle


# ---------------------------------------------------------------- score-set rules

def classify(rows: list) -> dict:
    """Role of every row, from pose and history alone. Labels are never read.

    Returns {row_key: "score" | "fallback" | "unscorable"}. The score set is reps 4-19 with an
    accepted current pose and three accepted predecessors; any other accepted pose is a fallback.
    """
    index = attach_history(rows)
    roles = {}
    for key, r in index.items():
        if r["feature_status"] != "ok":
            roles[key] = "unscorable"
        elif r["rep_index"] in GATE_REPS and r["history"] is not None:
            roles[key] = "score"
        else:
            roles[key] = "fallback"
    return roles


def attrition_flags(row: dict) -> dict:
    """Overlapping reasons a rep is short of the comparison set, in attrition order."""
    return {
        "missing_bounds": row["feature_status"] == "missing_bounds",
        "pose_unavailable": row["feature_status"] != "ok",
        "history_unavailable": row.get("history") is None,
        "label_unavailable": row["raw_label"] is None,
    }


def exclusion_reason(row: dict) -> str:
    """First reason, in attrition order. Warm-up reps 1-3 with a good pose read `warmup`."""
    flags = attrition_flags(row)
    for name in ("missing_bounds", "pose_unavailable"):
        if flags[name]:
            return "missing_target_bounds" if name == "missing_bounds" else "target_pose_unavailable"
    if row["rep_index"] in WARMUP_REPS:
        return "warmup"
    if flags["history_unavailable"]:
        return "history_unavailable"
    if flags["label_unavailable"]:
        return "target_label_unavailable"
    return ""


# ---------------------------------------------------------------- scoring

def _summary(entry: dict) -> str:
    return entry["summary"] or "median"


def _score_model(model_id: str, bundle: dict, rows: list, targets: list) -> tuple:
    """(p_incorrect, predicted incorrect) arrays for `targets`, using only frozen settings."""
    if not targets:
        return np.array([]), np.array([], dtype=bool)
    if model_id == "smoothed":
        entry, sm = bundle["current"], bundle["current"]["smoothing"]
        inputs = build_inputs("smoothed", rows, targets=targets, columns=tuple(entry["features"]),
                              purpose="inference")
        p = smoothed_score(entry["pipeline"], inputs, sm["w"])
        return p, p >= sm["threshold"]
    entry = bundle[model_id]
    inputs = build_inputs(model_id, rows, targets=targets, columns=tuple(entry["features"]),
                          summary=_summary(entry), purpose="inference")
    return incorrect_probability(entry["pipeline"], inputs.X), predict_incorrect(entry["pipeline"], inputs.X,
                                                                                  entry["threshold"])


def score_reps(rows: list, bundle: dict) -> list:
    """One result dict per scheduled rep, in row order.

    Score-set reps get all four models, labeled or not. A fallback rep gets `current` only.
    An unavailable current vector gets blank scores and `unscorable`.
    """
    roles = classify(rows)
    index = {row_key(r): r for r in rows}
    scores = {}  # row_key -> {model: (p, pred)}
    for model_id in MODEL_IDS:
        if model_id == "current":
            targets = [r for r in rows if roles[row_key(r)] in ("score", "fallback")]
        else:
            targets = [r for r in rows if roles[row_key(r)] == "score"]
        p, pred = _score_model(model_id, bundle, rows, targets)
        for r, pi, di in zip(targets, p, pred):
            scores.setdefault(row_key(r), {})[model_id] = (float(pi), bool(di))

    out = []
    for r in rows:
        key = row_key(r)
        role = roles[key]
        prior = index.get(key[:-1] + (r["rep_index"] - 1,))
        in_score = role == "score"
        out.append({
            "row": r, "role": role,
            "score_set": int(in_score),
            "comparison_set": int(in_score and r["raw_label"] is not None and r["target_eligible"] == 1),
            "fallback": int(role == "fallback"),
            "unscorable": int(role == "unscorable"),
            "observed_prior_label": None if prior is None else prior["raw_label"],
            "history_ids": r["history"] if in_score else None,
            "exclusion_reason": exclusion_reason(r),
            "scores": scores.get(key, {}),
        })
    return out


# ---------------------------------------------------------------- predictions.csv

def _model_columns() -> tuple:
    return tuple(c for m in MODEL_IDS for c in (f"{m}_p_incorrect", f"{m}_pred"))


PREDICTION_COLUMNS = (
    "person_id", "recording_id", "rep_index", "score_set", "comparison_set", "observed_label",
    "observed_fault", "observed_prior_label", "history_ids", "fallback", "unscorable", "exclusion_reason",
) + _model_columns()


def _cell(value) -> str:
    return "" if value is None else str(value)


def _history_cell(history) -> str:
    return "" if history is None else ";".join(str(k[-1]) for k in history)


def predictions_csv(results: list) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(PREDICTION_COLUMNS)
    for res in sorted(results, key=lambda x: (x["row"]["person_id"], x["row"]["recording_id"],
                                              x["row"]["rep_index"])):
        r = res["row"]
        cells = [r["person_id"], r["recording_id"], r["rep_index"], res["score_set"], res["comparison_set"],
                 _cell(r["raw_label"]), _cell(r["fault"]), _cell(res["observed_prior_label"]),
                 _history_cell(res["history_ids"]), res["fallback"], res["unscorable"], res["exclusion_reason"]]
        for m in MODEL_IDS:
            p, pred = res["scores"].get(m, (None, None))
            cells += ["" if p is None else repr(p), "" if pred is None else int(pred)]
        writer.writerow(cells)
    return out.getvalue().encode("utf-8")


# ---------------------------------------------------------------- coverage.csv

ATTRITION = ("missing_bounds", "pose_unavailable", "history_unavailable", "label_unavailable")
COVERAGE_COLUMNS = (
    "person_id", "scheduled", "labeled", "warmup_scheduled", "warmup_fallback", "warmup_unscorable",
    "current_pose_failures", "history_failures", "unlabeled_scores", "score_set", "comparison_rows",
    "comparison_correct", "comparison_incorrect", "fallback",
    *(f"overlap_{a}" for a in ATTRITION), *(f"exclusive_{a}" for a in ATTRITION),
    "zero_comparison", "one_class_only",
)


def _coverage_row(person: str, results: list) -> dict:
    scored_range = [x for x in results if x["row"]["rep_index"] in GATE_REPS]
    warm = [x for x in results if x["row"]["rep_index"] in WARMUP_REPS]
    comparison = [x for x in results if x["comparison_set"]]
    correct = sum(x["row"]["raw_label"] == 1 for x in comparison)
    out = {
        "person_id": person,
        "scheduled": len(scored_range),
        "labeled": sum(x["row"]["raw_label"] is not None for x in scored_range),
        "warmup_scheduled": len(warm),
        "warmup_fallback": sum(x["fallback"] for x in warm),
        "warmup_unscorable": sum(x["unscorable"] for x in warm),
        "current_pose_failures": sum(x["row"]["feature_status"] != "ok" for x in scored_range),
        "history_failures": sum(x["row"]["feature_status"] == "ok" and x["row"].get("history") is None
                                for x in scored_range),
        "unlabeled_scores": sum(x["score_set"] and x["row"]["raw_label"] is None for x in results),
        "score_set": sum(x["score_set"] for x in results),
        "comparison_rows": len(comparison),
        "comparison_correct": correct,
        "comparison_incorrect": len(comparison) - correct,
        "fallback": sum(x["fallback"] for x in results),
    }
    for a in ATTRITION:
        out[f"overlap_{a}"] = sum(attrition_flags(x["row"])[a] for x in scored_range)
        out[f"exclusive_{a}"] = 0
    for x in scored_range:
        flags = attrition_flags(x["row"])
        first = next((a for a in ATTRITION if flags[a]), None)
        if first:
            out[f"exclusive_{first}"] += 1
    out["zero_comparison"] = int(not comparison)
    out["one_class_only"] = int(bool(comparison) and (correct == 0 or correct == len(comparison)))
    return out


def coverage_rows(results: list, people=()) -> list:
    by_person = defaultdict(list)
    for x in results:
        by_person[x["row"]["person_id"]].append(x)
    names = sorted(set(by_person) | set(people))
    rows = [_coverage_row(p, by_person.get(p, [])) for p in names]
    overall = {c: sum(r[c] for r in rows) for c in COVERAGE_COLUMNS if c not in ("person_id",)}
    overall["person_id"] = "ALL"
    overall["zero_comparison"] = sum(r["zero_comparison"] for r in rows)
    overall["one_class_only"] = sum(r["one_class_only"] for r in rows)
    return rows + [overall]


def coverage_csv(results: list, people=()) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=COVERAGE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(coverage_rows(results, people))
    return out.getvalue().encode("utf-8")


# ---------------------------------------------------------------- staging and entry point

def write_staging(results: list, staging_dir=STAGING_DIR, people=()) -> list:
    """Write both tables to a local staging directory. Publishing to results/final/ is a later step."""
    staging_dir = Path(staging_dir)
    pairs = [(staging_dir / "predictions.csv", predictions_csv(results)),
             (staging_dir / "coverage.csv", coverage_csv(results, people))]
    atomic_publish(pairs)
    return [p for p, _ in pairs]


def run(args=None, *, root=ROOT, freeze_dir=None, final_dir=None, staging_dir=None) -> int:
    root = Path(root)
    freeze_dir = Path(freeze_dir) if freeze_dir else root / "results" / "public" / "model"
    final_dir = Path(final_dir) if final_dir else root / "data" / "local" / "final"
    staging_dir = Path(staging_dir) if staging_dir else root / "results" / "final_staging"
    freeze, rows = verify_provenance(freeze_dir, final_dir, root=root)
    bundle = load_bundle(freeze_dir)
    results = score_reps(rows, bundle)
    paths = write_staging(results, staging_dir)
    for p in paths:
        print(f"staged {rel_key(p, root) if root in p.parents else p}")
    return 0
