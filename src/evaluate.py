"""Phase 4, part 1: provenance, score-set rules, per-rep scoring, and the staged output tables.

`verify_provenance` runs before `bundle.pkl` is deserialized; nothing here opens the bundle for
loading until it has passed. Metrics, the decision rule and the all-or-nothing publication to
`results/final/` follow the scoring. Semantic label: 1 = correct, 0 = incorrect; scores are
p(incorrect), and `<model>_pred` is a predicted incorrect.
"""

from __future__ import annotations

import csv
import io
import json
import os
import pickle
import shutil
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from src import ValidationError
from src.data import ARM_LABELS, ROOT, rel_key, sha256_bytes, sha256_file
from src.features import (CONVENTIONS, GATE_REPS, attach_history, csv_to_rows, package_versions, row_key)
from src.train import (BUNDLE_KEYS, MODEL_IDS, build_inputs, incorrect_probability, predict_incorrect,
                       smoothed_score)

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


# ---------------------------------------------------------------- statistics (exact fractions)

CONTROLS = ("history_only", "smoothed")
DIRECTIONS = ("correct_to_incorrect", "incorrect_to_correct")  # previous observed label -> current
FAULTS = ("shallow", "inward", "both", "undetermined")
PRIOR_BUCKETS = ("0", "1", "2", "3", "unknown")  # observed incorrect reps among the preceding three
ALPHA = Fraction(1, 20)
MIN_PAIRED = 6
INTERPRETATION = ("This experiment measures chronological context on a controlled task and cannot isolate "
                  "personalization from other information in history.")
NA = "NA"


def _hit(res: dict, model: str) -> bool:
    """A correct prediction on the current rep: predicted incorrect exactly when observed incorrect."""
    if model not in res["scores"]:
        raise ValidationError(f"{res['row']['person_id']} rep {res['row']['rep_index']}: "
                              f"comparison row has no {model} score")
    return bool(res["scores"][model][1]) == (res["row"]["raw_label"] == 0)


def _comparison(results: list) -> list:
    return [x for x in results if x["comparison_set"]]


def balanced_accuracy(correct_hits: int, n_correct: int, incorrect_hits: int, n_incorrect: int):
    """`(recall_correct + recall_incorrect) / 2` as an exact Fraction; None unless both classes are present."""
    if n_correct == 0 or n_incorrect == 0:
        return None
    return (Fraction(correct_hits, n_correct) + Fraction(incorrect_hits, n_incorrect)) / 2


def person_table(results: list, people=()) -> dict:
    """Per person: class counts, per-model hits and balanced accuracy (None when one class or none)."""
    names = sorted({x["row"]["person_id"] for x in results} | set(people))
    table = {p: {"n_correct": 0, "n_incorrect": 0,
                 "correct_hits": dict.fromkeys(MODEL_IDS, 0), "incorrect_hits": dict.fromkeys(MODEL_IDS, 0)}
             for p in names}
    for x in _comparison(results):
        entry = table[x["row"]["person_id"]]
        is_correct = x["row"]["raw_label"] == 1
        entry["n_correct" if is_correct else "n_incorrect"] += 1
        for m in MODEL_IDS:
            if _hit(x, m):
                entry["correct_hits" if is_correct else "incorrect_hits"][m] += 1
    for entry in table.values():
        entry["qualifies"] = entry["n_correct"] > 0 and entry["n_incorrect"] > 0
        entry["ba"] = {m: balanced_accuracy(entry["correct_hits"][m], entry["n_correct"],
                                            entry["incorrect_hits"][m], entry["n_incorrect"])
                       for m in MODEL_IDS}
    return table


def sign_flip_test(diffs) -> dict:
    """Two-sided exact sign-flip test on paired differences, over all 2^n sign assignments.

    Zero differences are omitted (same p-value). The p-value is the share of assignments whose
    absolute mean is at least the absolute observed mean, ties included; None for an empty set.
    """
    diffs = [Fraction(d) for d in diffs]
    nonzero = [abs(d) for d in diffs if d != 0]
    out = {"n_total": len(diffs), "n_nonzero": len(nonzero), "mean": None, "p": None,
           "p_numerator": None, "p_denominator": None}
    if not diffs:
        return out
    out["mean"] = sum(diffs) / len(diffs)
    observed = abs(sum(diffs))
    sums = Counter({Fraction(0): 1})
    for d in nonzero:  # exact distribution of signed sums without listing 2^n tuples
        nxt = Counter()
        for s, c in sums.items():
            nxt[s + d] += c
            nxt[s - d] += c
        sums = nxt
    total = 2 ** len(nonzero)
    hits = sum(c for s, c in sums.items() if abs(s) >= observed)
    out.update(p=Fraction(hits, total), p_numerator=hits, p_denominator=total)
    return out


def _index(results: list) -> dict:
    return {row_key(x["row"]): x for x in results}


def _prior_labels(index: dict, res: dict) -> list:
    key = row_key(res["row"])
    out = []
    for k in (3, 2, 1):
        prev = index.get(key[:-1] + (key[-1] - k,))
        out.append(None if prev is None else prev["row"]["raw_label"])
    return out


def prior_bucket(index: dict, res: dict) -> str:
    """Observed incorrect count among the three predecessors, or `unknown` if any label is unavailable."""
    labels = _prior_labels(index, res)
    return "unknown" if any(v is None for v in labels) else str(sum(v == 0 for v in labels))


def _scheduled_transitions(arms) -> dict:
    out = {d: None for d in DIRECTIONS}
    if arms is None:
        return out
    out = {d: 0 for d in DIRECTIONS}
    for arm in arms.values():
        seq = ARM_LABELS[arm]
        for rep in GATE_REPS:
            prev, cur = seq[rep - 2], seq[rep - 1]
            if prev != cur:
                out["correct_to_incorrect" if prev == 1 else "incorrect_to_correct"] += 1
    return out


def transition_table(results: list, arms=None) -> dict:
    """Per direction: scheduled, observed, comparison counts, fallback and unscored, and hits by model.

    Observed transitions need two known observed labels at adjacent indices in the same recording
    and are counted before pose filtering. The previous label is the raw observed label even if
    the previous rep was ineligible. `arms` maps (person, recording) to the sequence arm.
    """
    index = _index(results)
    scheduled = _scheduled_transitions(arms)
    table = {d: {"scheduled": scheduled[d], "observed": 0, "comparison": 0, "fallback": 0, "unscored": 0,
                 "hits": dict.fromkeys(MODEL_IDS, 0)} for d in DIRECTIONS}
    for x in results:
        r = x["row"]
        if r["rep_index"] not in GATE_REPS or r["raw_label"] is None:
            continue
        prev = index.get(row_key(r)[:-1] + (r["rep_index"] - 1,))
        if prev is None or prev["row"]["raw_label"] is None or prev["row"]["raw_label"] == r["raw_label"]:
            continue
        entry = table["correct_to_incorrect" if prev["row"]["raw_label"] == 1 else "incorrect_to_correct"]
        entry["observed"] += 1
        if x["comparison_set"]:
            entry["comparison"] += 1
            for m in MODEL_IDS:
                entry["hits"][m] += _hit(x, m)
        elif x["fallback"]:
            entry["fallback"] += 1
        elif x["unscorable"]:
            entry["unscored"] += 1
    return table


def _stratum(rows: list) -> dict:
    """Class counts, incorrect recall and correct predictions over the given comparison rows."""
    out = {"n_correct": sum(x["row"]["raw_label"] == 1 for x in rows),
           "n_incorrect": sum(x["row"]["raw_label"] == 0 for x in rows), "incorrect_hits": {}, "hits": {}}
    for m in MODEL_IDS:
        out["hits"][m] = sum(_hit(x, m) for x in rows)
        out["incorrect_hits"][m] = sum(_hit(x, m) for x in rows if x["row"]["raw_label"] == 0)
    return out


def strata_tables(results: list) -> dict:
    """Pooled, fault and prior-incorrect strata over the comparison set. Faults are listed in full."""
    rows = _comparison(results)
    index = _index(results)
    by_fault = {f: [] for f in FAULTS}
    by_fault["none"] = []
    for x in rows:
        if x["row"]["raw_label"] == 1:
            by_fault["none"].append(x)
        else:
            by_fault.setdefault(x["row"]["fault"] or "unspecified", []).append(x)
    by_prior = {b: [] for b in PRIOR_BUCKETS}
    for x in rows:
        by_prior[prior_bucket(index, x)].append(x)
    return {"pooled": _stratum(rows),
            "fault": {k: _stratum(v) for k, v in by_fault.items()},
            "prior_incorrect": {k: _stratum(v) for k, v in by_prior.items()}}


def compute_stats(results: list, arms=None, people=()) -> dict:
    persons = person_table(results, people)
    common = [p for p, e in persons.items() if e["qualifies"]]
    means = {m: (sum(persons[p]["ba"][m] for p in common) / len(common) if common else None)
             for m in MODEL_IDS}
    diffs = {p: persons[p]["ba"]["history"] - persons[p]["ba"]["current"] for p in common}
    return {"persons": persons, "common": common, "means": means, "diffs": diffs,
            "test": sign_flip_test(diffs.values()),
            "transitions": transition_table(results, arms), "strata": strata_tables(results)}


# ---------------------------------------------------------------- decision

SUPPORTED = "supported in this protocol"
NO_GAIN = "no observed gain"
INCONCLUSIVE = "inconclusive"


def decide(stats: dict) -> dict:
    """The fixed three-way rule. `criteria` lists every condition for `supported`; `unmet` the failures."""
    test, means, trans = stats["test"], stats["means"], stats["transitions"]
    mean, p = test["mean"], test["p"]
    criteria = [
        ("at_least_6_nonzero_paired_differences", test["n_nonzero"] >= MIN_PAIRED,
         f"nonzero n = {test['n_nonzero']}"),
        ("positive_mean_gain_with_p_below_.05", mean is not None and mean > 0 and p < ALPHA,
         "no paired people" if mean is None else f"mean {float(mean) * 100:.2f} pp, p = {float(p):.6g}"),
    ]
    for c in CONTROLS:
        beats = means["history"] is not None and means[c] is not None and means["history"] > means[c]
        criteria.append((f"history_beats_{c}_on_person_mean_balanced_accuracy", beats,
                         "no comparable participants" if means["history"] is None
                         else f"history {float(means['history']):.4f} vs {c} {float(means[c]):.4f}"))
    for d in DIRECTIONS:
        criteria.append((f"nonzero_transition_denominator_{d}", trans[d]["comparison"] > 0,
                         f"denominator {trans[d]['comparison']}"))
    for d in DIRECTIONS:
        h, c = trans[d]["hits"]["history"], trans[d]["hits"]["current"]
        criteria.append((f"history_hits_at_least_current_{d}", h >= c, f"history {h} vs current {c}"))
    unmet = [name for name, ok, _ in criteria if not ok]
    if not unmet:
        outcome = SUPPORTED
    elif test["n_total"] >= MIN_PAIRED and mean is not None and mean <= 0:
        outcome = NO_GAIN
    else:
        outcome = INCONCLUSIVE
    return {"outcome": outcome, "unmet": unmet,
            "criteria": [{"name": n, "met": bool(ok), "detail": d} for n, ok, d in criteria],
            "interpretation": INTERPRETATION}


# ---------------------------------------------------------------- metrics.csv

METRIC_COLUMNS = ("metric", "model", "group", "person_id", "numerator", "denominator", "value")


def _ratio(num, den):
    return None if den == 0 else Fraction(num, den)


def _fmt(value) -> str:
    if value is None:
        return NA
    if isinstance(value, Fraction):
        return repr(float(value))
    return repr(value) if isinstance(value, float) else str(value)


def metric_rows(stats: dict) -> list:
    rows = []

    def add(metric, model="", group="", person="", num="", den="", value=""):
        rows.append({"metric": metric, "model": model, "group": group, "person_id": person,
                     "numerator": num, "denominator": den, "value": value})

    for p, e in stats["persons"].items():
        add("person_class_count", group="correct", person=p, num=e["n_correct"])
        add("person_class_count", group="incorrect", person=p, num=e["n_incorrect"])
        for m in MODEL_IDS:
            add("balanced_accuracy", model=m, person=p, value=_fmt(e["ba"][m]))
    for m in MODEL_IDS:
        add("balanced_accuracy_mean", model=m, den=len(stats["common"]), value=_fmt(stats["means"][m]))
    for p, d in stats["diffs"].items():
        add("paired_difference_pp", model="history_minus_current", person=p, value=_fmt(d * 100))
    t = stats["test"]
    add("paired_n_total", den=t["n_total"], value=t["n_total"])
    add("paired_n_nonzero", den=t["n_total"], num=t["n_nonzero"], value=t["n_nonzero"])
    add("paired_mean_difference_pp", model="history_minus_current", den=t["n_total"],
        value=_fmt(None if t["mean"] is None else t["mean"] * 100))
    add("sign_flip_p_two_sided", model="history_minus_current",
        num="" if t["p"] is None else t["p_numerator"], den="" if t["p"] is None else t["p_denominator"],
        value=_fmt(t["p"]))
    for d, e in stats["transitions"].items():
        for name in ("scheduled", "observed", "comparison", "fallback", "unscored"):
            add(f"transition_{name}", group=d, num="" if e[name] is None else e[name],
                value="" if e[name] is None else e[name])
        for m in MODEL_IDS:
            add("transition_hits", model=m, group=d, num=e["hits"][m], den=e["comparison"],
                value=_fmt(_ratio(e["hits"][m], e["comparison"])))

    def strata(kind, table):
        for g, s in table.items():
            add(f"{kind}_class_count", group=f"{g}:correct", num=s["n_correct"])
            add(f"{kind}_class_count", group=f"{g}:incorrect", num=s["n_incorrect"])
            for m in MODEL_IDS:
                add(f"{kind}_incorrect_recall", model=m, group=g, num=s["incorrect_hits"][m],
                    den=s["n_incorrect"], value=_fmt(_ratio(s["incorrect_hits"][m], s["n_incorrect"])))
                n = s["n_correct"] + s["n_incorrect"]
                add(f"{kind}_correct_predictions", model=m, group=g, num=s["hits"][m], den=n,
                    value=_fmt(_ratio(s["hits"][m], n)))

    strata("pooled", {"all": stats["strata"]["pooled"]})
    strata("fault", stats["strata"]["fault"])
    strata("prior_incorrect", stats["strata"]["prior_incorrect"])
    return rows


def metrics_csv(stats: dict) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=METRIC_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(metric_rows(stats))
    return out.getvalue().encode("utf-8")


# ---------------------------------------------------------------- plots (Agg, no display)

def _png(fig) -> bytes:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    FigureCanvasAgg(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    return buf.getvalue()


def person_deltas_png(stats: dict) -> bytes:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(6, 4))
    ax = fig.add_subplot(111)
    t = stats["test"]
    if not stats["diffs"]:
        ax.text(0.5, 0.5, "No comparable participants\n(no one has both observed classes)",
                ha="center", va="center", fontsize=11, transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        names = list(stats["diffs"])
        values = [float(stats["diffs"][p]) * 100 for p in names]
        ax.axhline(0, color="gray", linewidth=1)
        ax.bar(range(len(names)), values, color=["#2a6f97" if v >= 0 else "#c0504d" for v in values])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([f"{p}\n{stats['persons'][p]['n_correct']}c/{stats['persons'][p]['n_incorrect']}i"
                            for p in names], fontsize=8)
        ax.set_ylabel("history minus current balanced accuracy (pp)")
        p_text = "NA" if t["p"] is None else f"{float(t['p']):.5g}"
        ax.set_title(f"Paired differences: n={t['n_total']} ({t['n_nonzero']} nonzero), "
                     f"sign-flip p={p_text}", fontsize=9)
    return _png(fig)


def transitions_png(stats: dict) -> bytes:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 4))
    for i, d in enumerate(DIRECTIONS):
        ax = fig.add_subplot(1, 2, i + 1)
        e = stats["transitions"][d]
        den = e["comparison"]
        ax.set_title(f"{d.replace('_', ' ')} (denominator {den})", fontsize=9)
        if den == 0:
            ax.text(0.5, 0.5, "No comparison-set transitions", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        rates = [e["hits"][m] / den for m in MODEL_IDS]
        ax.bar(range(len(MODEL_IDS)), rates, color="#2a6f97")
        for x, m in enumerate(MODEL_IDS):
            ax.text(x, rates[x] + 0.02, f"{e['hits'][m]}/{den}", ha="center", fontsize=8)
        ax.set_xticks(range(len(MODEL_IDS)))
        ax.set_xticklabels(MODEL_IDS, rotation=20, fontsize=8)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("hit rate")
    return _png(fig)


# ---------------------------------------------------------------- summary, inventory, publication

FINAL_FILES = ("predictions.csv", "metrics.csv", "coverage.csv", "summary.json", "person_deltas.png",
               "transitions.png")


def input_inventory(root, freeze_dir, final_dir, derived_dir=None) -> dict:
    """Recomputed SHA-256 of every input: the freeze map, freeze.json, the capture lock and the files
    it locks, final QC and features, and every src/*.py (the freeze does not pin evaluate.py)."""
    root, freeze_dir, final_dir = Path(root), Path(freeze_dir), Path(final_dir)
    derived_dir = Path(derived_dir) if derived_dir else root / "data" / "derived" / "final"
    freeze_path = freeze_dir / "freeze.json"
    lock_path = final_dir / "capture_lock.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    lock = json.loads(lock_path.read_text(encoding="utf-8"))["files"]
    keys = set(freeze["sha256"]) | set(lock)
    paths = [root / k for k in sorted(keys)]
    paths += [freeze_path, lock_path, derived_dir / "qc.json", derived_dir / "features.csv"]
    paths += sorted((root / "src").glob("*.py"))
    return {rel_key(p, root): sha256_file(p) for p in sorted(set(paths))}


def read_arms(final_dir) -> dict:
    """{(person, recording): 'A'|'B'} from the final sessions manifest; empty if it has no arm column."""
    path = Path(final_dir) / "sessions.csv"
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as fh:
        return {(r["person_id"], r["recording_id"]): r["sequence_arm"] for r in csv.DictReader(fh)
                if r.get("sequence_arm") in ARM_LABELS}


def _summary_json(stats: dict, decision: dict, inventory: dict, outputs: dict) -> bytes:
    t, fl = stats["test"], (lambda v: None if v is None else float(v))
    body = {
        "schema": 1,
        "decision": decision["outcome"],
        "unmet_criteria": decision["unmet"],
        "criteria": decision["criteria"],
        "interpretation": decision["interpretation"],
        "paired": {"n_total": t["n_total"], "n_nonzero": t["n_nonzero"], "mean_difference_pp":
                   None if t["mean"] is None else float(t["mean"] * 100), "p_two_sided": fl(t["p"]),
                   "p_numerator": t["p_numerator"], "p_denominator": t["p_denominator"]},
        "person_mean_balanced_accuracy": {m: fl(v) for m, v in stats["means"].items()},
        "participants": {"comparable": list(stats["common"]),
                         "not_comparable": [p for p, e in stats["persons"].items() if not e["qualifies"]]},
        "transitions": {d: {"scheduled": e["scheduled"], "observed": e["observed"],
                            "comparison": e["comparison"], "fallback": e["fallback"], "unscored": e["unscored"],
                            "hits": e["hits"]} for d, e in stats["transitions"].items()},
        "input_sha256": inventory,
        "output_sha256": outputs,
    }
    return (json.dumps(body, indent=2, sort_keys=True) + "\n").encode("utf-8")


def build_outputs(results: list, inventory: dict, arms=None, people=()) -> dict:
    """The six result files as {name: bytes}. summary.json records the hashes of the other five."""
    stats = compute_stats(results, arms, people)
    files = {"predictions.csv": predictions_csv(results), "metrics.csv": metrics_csv(stats),
             "coverage.csv": coverage_csv(results, people), "person_deltas.png": person_deltas_png(stats),
             "transitions.png": transitions_png(stats)}
    outputs = {k: sha256_bytes(v) for k, v in sorted(files.items())}
    files["summary.json"] = _summary_json(stats, decide(stats), inventory, outputs)
    return files


def _validate_files(directory: Path, what: str) -> dict:
    """All six files present and every recorded output hash matching. Returns the parsed summary."""
    for name in FINAL_FILES:
        if not (directory / name).is_file():
            raise ValidationError(f"{directory / name}: missing from {what}")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    recorded = summary["output_sha256"]
    if sorted(recorded) != sorted(n for n in FINAL_FILES if n != "summary.json"):
        raise ValidationError(f"{directory / 'summary.json'}: output hashes do not cover the five other files")
    for name, digest in recorded.items():
        if sha256_file(directory / name) != digest:
            raise ValidationError(f"{directory / name}: SHA-256 differs from {directory / 'summary.json'}")
    return summary


def publish_final(files: dict, final_dir) -> Path:
    """Write all six files to a sibling temporary directory, validate, then rename into place.

    `final_dir` must not exist. Any failure before the rename leaves no `results/final/`.
    """
    final_dir = Path(final_dir)
    if final_dir.exists():
        raise ValidationError(f"{final_dir}: already exists; published results are never replaced")
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{final_dir.name}-tmp-", dir=final_dir.parent))
    try:
        for name in FINAL_FILES:
            (tmp / name).write_bytes(files[name])
        _validate_files(tmp, "the staging directory")
        os.rename(tmp, final_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final_dir


def reuse_existing(final_dir, inventory: dict) -> None:
    """Accept published results only if all six files verify and the input inventory is identical."""
    final_dir = Path(final_dir)
    summary = _validate_files(final_dir, "the published results")
    if summary["input_sha256"] != inventory:
        changed = sorted(k for k in set(inventory) | set(summary["input_sha256"])
                         if inventory.get(k) != summary["input_sha256"].get(k))
        raise ValidationError(f"{final_dir}: input inventory differs from the recorded one "
                              f"(first difference: {changed[0]}); results left unchanged")


def run(args=None, *, root=ROOT, freeze_dir=None, final_dir=None) -> int:
    root = Path(root)
    freeze_dir = Path(freeze_dir) if freeze_dir else root / "results" / "public" / "model"
    final_dir = Path(final_dir) if final_dir else root / "data" / "local" / "final"
    results_dir = root / "results" / "final"
    freeze, rows = verify_provenance(freeze_dir, final_dir, root=root)
    inventory = input_inventory(root, freeze_dir, final_dir)
    if results_dir.exists():
        reuse_existing(results_dir, inventory)
        print(f"reused verified results in {rel_key(results_dir, root)}")
        return 0
    bundle = load_bundle(freeze_dir)
    results = score_reps(rows, bundle)
    people = sorted({r["person_id"] for r in rows})
    files = build_outputs(results, inventory, read_arms(final_dir) or None, people)
    publish_final(files, results_dir)
    print(f"published {rel_key(results_dir, root)}: {json.loads(files['summary.json'])['decision']}")
    return 0
