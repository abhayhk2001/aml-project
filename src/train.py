"""Phase 3: public cohort, history, order-blind draw, model inputs, the fixed logistic pipeline,
and leave-one-person-out (LOPO) model selection.

Freezing imports these functions unchanged. Rows are the dicts from
`src.features.read_verified_features`. Semantic label: 1 = correct, 0 = incorrect.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import pickle
import shutil
import tempfile
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from importlib import metadata
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import ValidationError
from src.data import ROOT, atomic_publish, rel_key, sha256_bytes, sha256_file
from src.features import (BASE_FEATURES, FEATURE_COLUMNS, FLOOR_PER_CLASS, attach_history, code_hashes,
                          csv_to_rows, package_versions, row_key)

SEED = 441
DRAW_SIZE = 3
SUMMARIES = ("median", "mean")
MODEL_IDS = ("current", "history", "history_only", "smoothed")


class FitError(ValidationError):
    """A logistic fit failed (for example, it did not converge) and must not be used."""


# ---------------------------------------------------------------- cohort

def _class_name(raw_label) -> str:
    return "correct" if raw_label == 1 else "incorrect"


def build_cohort(rows: list) -> dict:
    """Eligible labeled targets with four accepted vectors (the rep and its three predecessors).

    Returns {"targets": [...], "per_person": {person: {correct, incorrect, pass}}, "failing_people": [...]}.
    A person with fewer than FLOOR_PER_CLASS targets in either class is reported by name, never dropped.
    """
    if any("history" not in r for r in rows):
        attach_history(rows)
    targets = [r for r in rows
               if r["target_eligible"] == 1 and r["feature_status"] == "ok" and r.get("history") is not None]
    per_person = {}
    for person in sorted({r["person_id"] for r in rows}):
        counts = {"correct": 0, "incorrect": 0}
        for r in targets:
            if r["person_id"] == person:
                counts[_class_name(r["raw_label"])] += 1
        ok = all(counts[c] >= FLOOR_PER_CLASS for c in counts)
        per_person[person] = {**counts, "pass": ok}
    failing = [p for p, c in per_person.items() if not c["pass"]]
    return {"targets": targets, "per_person": per_person, "failing_people": failing, "rows": rows}


# ---------------------------------------------------------------- vectors and history

def row_vector(row: dict, columns=FEATURE_COLUMNS) -> np.ndarray:
    return np.array([np.nan if row.get(c) is None else row[c] for c in columns], dtype=float)


def history_vector(window, summary: str = "median") -> np.ndarray:
    """Coordinate-wise median or mean of the history vectors (shape (k, d) -> (d,)). Missing values are ignored."""
    if summary not in SUMMARIES:
        raise ValueError(f"summary must be one of {SUMMARIES}, got {summary!r}")
    arr = np.asarray(window, dtype=float)
    func = np.nanmedian if summary == "median" else np.nanmean
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-missing coordinate stays NaN
        return func(arr, axis=0)


# ---------------------------------------------------------------- order-blind draw

def _seed(target: dict) -> int:
    text = "|".join(str(target[k]) for k in
                    ("source", "person_id", "recording_id", "orientation_deg", "camera_id", "rep_index"))
    digest = hashlib.sha256(f"{SEED}|{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _group_id(row: dict) -> tuple:
    return (row["source"], row["person_id"], row["recording_id"], row["orientation_deg"], row["camera_id"])


def order_blind_draw(target: dict, group: list) -> tuple:
    """Three distinct pose-valid reps from the target's group, excluding the target; sorted rep indices.

    Ignores labels and chronology. For training fits only.
    """
    candidates = sorted(r["rep_index"] for r in group
                        if r["feature_status"] == "ok" and _group_id(r) == _group_id(target)
                        and r["rep_index"] != target["rep_index"])
    if len(candidates) < DRAW_SIZE:
        raise ValidationError(f"{row_key(target)}: only {len(candidates)} pose-valid reps to draw from")
    rng = np.random.default_rng(_seed(target))
    picked = rng.choice(np.array(candidates), size=DRAW_SIZE, replace=False)
    return tuple(sorted(int(i) for i in picked))


# ---------------------------------------------------------------- model inputs

class Inputs:
    """Design matrix X (n, d) for a model; `prior` (n, 3, d) holds chronological predecessors for `smoothed`."""

    def __init__(self, X: np.ndarray, prior: np.ndarray | None = None):
        self.X = X
        self.prior = prior


def _chronological(row: dict, index: dict) -> list:
    if row.get("history") is None:
        raise ValidationError(f"{row_key(row)}: no chronological history window")
    return [index[k] for k in row["history"]]


def _drawn(row: dict, groups: dict, index: dict) -> list:
    reps = order_blind_draw(row, groups[_group_id(row)])
    return [index[row_key(row)[:-1] + (i,)] for i in reps]


def build_inputs(model_id: str, rows: list, *, targets: list | None = None, columns=FEATURE_COLUMNS,
                 summary: str = "median", purpose: str = "train") -> Inputs:
    """Build the input matrix for one model.

    `rows` is the full row list (history needs the predecessors). `targets` defaults to the
    public cohort of `rows`; a caller such as a LOPO fold may pass its own subset.

    current: x. history: [x, h, x-h, |x-h|]. history_only: h. smoothed: x, plus chronological prior vectors.
    purpose="train" draws history order-blind; purpose="inference" always uses chronological history.
    """
    if model_id not in MODEL_IDS:
        raise ValueError(f"model_id must be one of {MODEL_IDS}, got {model_id!r}")
    if purpose not in ("train", "inference"):
        raise ValueError("purpose must be 'train' or 'inference'")
    index = {row_key(r): r for r in rows}
    if any("history" not in r for r in rows):
        attach_history(rows)
    if targets is None:
        targets = build_cohort(rows)["targets"]
    groups = defaultdict(list)
    for r in rows:
        groups[_group_id(r)].append(r)

    xs = np.stack([row_vector(t, columns) for t in targets])
    if model_id == "current":
        return Inputs(xs)
    if model_id == "smoothed":
        prior = np.stack([[row_vector(p, columns) for p in _chronological(t, index)] for t in targets])
        return Inputs(xs, prior)

    hs = []
    for t in targets:
        window = _drawn(t, groups, index) if purpose == "train" else _chronological(t, index)
        hs.append(history_vector([row_vector(p, columns) for p in window], summary))
    hs = np.stack(hs)
    if model_id == "history_only":
        return Inputs(hs)
    return Inputs(np.hstack([xs, hs, xs - hs, np.abs(xs - hs)]))


# ---------------------------------------------------------------- pipeline

def make_pipeline(C: float = 1.0) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("logreg", LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=2000, random_state=SEED)),
    ])


def fit_pipeline(X, y, C: float = 1.0) -> Pipeline:
    """Fit on the training fold only. A convergence warning raises FitError; it is never suppressed."""
    y = np.asarray(y)
    if set(np.unique(y)) != {0, 1}:
        raise FitError(f"training labels must contain both classes 0 and 1, got {sorted(set(y.tolist()))}")
    pipe = make_pipeline(C)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe.fit(np.asarray(X, dtype=float), y)
    bad = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    if bad:
        raise FitError(f"logistic fit did not converge: {bad[0].message}")
    return pipe


def incorrect_probability(pipe: Pipeline, X) -> np.ndarray:
    """p(incorrect), read from the class-0 column through classes_."""
    column = list(pipe.classes_).index(0)
    return pipe.predict_proba(np.asarray(X, dtype=float))[:, column]


def predict_incorrect(pipe: Pipeline, X, threshold: float) -> np.ndarray:
    """True where p(incorrect) >= threshold."""
    return incorrect_probability(pipe, X) >= threshold


def smoothed_score(pipe: Pipeline, inputs: Inputs, w: float) -> np.ndarray:
    """w * p(x) + (1 - w) * mean(p over the three predecessors), using the same fitted current model."""
    if inputs.prior is None:
        raise ValueError("smoothed_score needs inputs built with model_id='smoothed'")
    own = incorrect_probability(pipe, inputs.X)
    n, k, d = inputs.prior.shape
    prior = incorrect_probability(pipe, inputs.prior.reshape(n * k, d)).reshape(n, k).mean(axis=1)
    return w * own + (1 - w) * prior


# ================================================================ LOPO selection (plan 6.2 steps 1-4)

EPS = 1e-12
N_PEOPLE = 5
C_GRID = (0.01, 0.1, 1, 10, 100)
THRESHOLD_GRID = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
W_GRID = (0, 0.25, 0.5, 0.75, 1)
SAMPLERS = ("ordered", "order_blind")
STAGING_DIR = ROOT / "results" / "public" / "model_staging"
CV_COLUMNS = ("model", "sampler", "summary", "phase", "C", "threshold", "current_weight", "held_out_person",
              "correct_total", "correct_hits", "incorrect_total", "incorrect_hits",
              "correct_to_incorrect_total", "correct_to_incorrect_hits",
              "incorrect_to_correct_total", "incorrect_to_correct_hits")


def _columns(phase: int) -> tuple:
    return FEATURE_COLUMNS if phase else BASE_FEATURES


def _thr_dist(t: float) -> int:
    """Distance from 0.50 in integer hundredths, so equally spaced thresholds tie exactly."""
    return abs(round(100 * t) - 50)


def _check_floor(cohort: dict) -> None:
    if cohort["failing_people"]:
        names = ", ".join(f"{p} {cohort['per_person'][p]}" for p in cohort["failing_people"])
        raise ValidationError(f"cohort floor failed, selection does not run: {names}")


# ---------------------------------------------------------------- folds and scoring

def lopo_folds(cohort: dict) -> list:
    """[(held_out_person, train_targets, test_targets)] sorted by person; targets keep cohort order."""
    people = sorted({t["person_id"] for t in cohort["targets"]})
    if len(people) != N_PEOPLE:
        raise ValidationError(f"leave-one-person-out needs {N_PEOPLE} people, found {len(people)}: {people}")
    order = sorted(cohort["targets"], key=lambda r: (r["person_id"], r["recording_id"], r["orientation_deg"],
                                                      r["camera_id"], r["rep_index"]))
    return [(p, [t for t in order if t["person_id"] != p], [t for t in order if t["person_id"] == p])
            for p in people]


def balanced_accuracy(y_incorrect, pred_incorrect) -> float:
    y = np.asarray(y_incorrect, dtype=bool)
    p = np.asarray(pred_incorrect, dtype=bool)
    if y.all() or not y.any():
        raise ValidationError("balanced accuracy needs both classes in the held-out person's targets (cohort floor)")
    return float(((p & y).sum() / y.sum() + (~p & ~y).sum() / (~y).sum()) / 2)


def person_mean_balanced_accuracy(scores: dict) -> float:
    """scores: {person: (y_incorrect, pred_incorrect)}. Mean over people of each person's balanced accuracy."""
    return float(np.mean([balanced_accuracy(y, p) for _, (y, p) in sorted(scores.items())]))


def _within(a: float, b: float) -> bool:
    return abs(a - b) <= EPS


def _best(candidates: list, key) -> dict:
    """Highest score; candidates within EPS of it are ordered by `key` (smallest wins)."""
    top = max(c["score"] for c in candidates)
    return min((c for c in candidates if _within(c["score"], top)), key=key)


# ---------------------------------------------------------------- transitions

def _transition_flags(target: dict, index: dict):
    """(previous raw label or None). The previous rep is raw: it need not be eligible or pose-valid."""
    prev = index.get(row_key(target)[:-1] + (target["rep_index"] - 1,))
    if prev is None or prev["raw_label"] not in (0, 1):
        return None
    return prev["raw_label"]


def _person_stats(test: list, pred: np.ndarray, index: dict) -> dict:
    y_inc = np.array([t["raw_label"] == 0 for t in test])
    prev = [_transition_flags(t, index) for t in test]
    s = {"correct_total": int((~y_inc).sum()), "correct_hits": int((~pred & ~y_inc).sum()),
         "incorrect_total": int(y_inc.sum()), "incorrect_hits": int((pred & y_inc).sum())}
    for name, before, after_inc in (("correct_to_incorrect", 1, True), ("incorrect_to_correct", 0, False)):
        mask = np.array([pv == before and bool(yi) == after_inc for pv, yi in zip(prev, y_inc)], dtype=bool)
        s[f"{name}_total"] = int(mask.sum())
        s[f"{name}_hits"] = int((mask & (pred == y_inc)).sum())
    return s


def _transition_hits(per_person: dict) -> int:
    return sum(s["correct_to_incorrect_hits"] + s["incorrect_to_correct_hits"] for s in per_person.values())


# ---------------------------------------------------------------- candidate evaluation

class _Evaluator:
    """Fits each (model, columns, summary, sampler, C) once per fold and scores every threshold from the probabilities."""

    def __init__(self, cohort: dict):
        _check_floor(cohort)
        self.rows = cohort["rows"]
        self.index = {row_key(r): r for r in self.rows}
        self.folds = lopo_folds(cohort)
        self._cache = {}
        self._inputs = {}

    def _build(self, model_id, ids, targets, columns, summary, purpose):
        key = (model_id, tuple(ids), columns, summary, purpose)
        if key not in self._inputs:
            self._inputs[key] = build_inputs(model_id, self.rows, targets=targets, columns=columns,
                                             summary=summary, purpose=purpose)
        return self._inputs[key]

    def probabilities(self, model_id, phase, summary, sampler, C) -> dict:
        """{person: (own p(incorrect), prior mean p(incorrect) or None)} on held-out targets."""
        key = (model_id, phase, summary, sampler, C)
        if key in self._cache:
            return self._cache[key]
        cols = _columns(phase)
        fit_model = "current" if model_id == "smoothed" else model_id
        purpose = "train" if sampler == "order_blind" else "inference"
        out = {}
        for person, train, test in self.folds:
            tr = self._build(fit_model, [row_key(t) for t in train], train, cols, summary, purpose)
            te_model = model_id
            te = self._build(te_model, [row_key(t) for t in test], test, cols, summary, "inference")
            y = np.array([t["raw_label"] for t in train])  # 1 = correct, 0 = incorrect
            pipe = fit_pipeline(tr.X, y, C)
            own = incorrect_probability(pipe, te.X)
            prior = None
            if model_id == "smoothed":
                n, k, d = te.prior.shape
                prior = incorrect_probability(pipe, te.prior.reshape(n * k, d)).reshape(n, k).mean(axis=1)
            out[person] = (own, prior)
        self._cache[key] = out
        return out

    def candidate(self, model_id, phase, summary, sampler, C, threshold, w=None) -> dict:
        probs = self.probabilities(model_id, phase, summary, sampler, C)
        per_person, scores = {}, {}
        for person, _, test in self.folds:
            own, prior = probs[person]
            p = own if w is None else w * own + (1 - w) * prior
            pred = p >= threshold
            scores[person] = ([t["raw_label"] == 0 for t in test], pred)
            per_person[person] = _person_stats(test, pred, self.index)
        return {"model": model_id, "sampler": sampler, "summary": summary, "phase": phase, "C": C,
                "threshold": threshold, "w": w, "score": person_mean_balanced_accuracy(scores),
                "transition_hits": _transition_hits(per_person), "per_person": per_person}


def _grid(ev, model_id, phase, summary, sampler):
    return [ev.candidate(model_id, phase, summary, sampler, C, thr) for C in C_GRID for thr in THRESHOLD_GRID]


def _as_evaluator(cohort_or_ev) -> _Evaluator:
    return cohort_or_ev if isinstance(cohort_or_ev, _Evaluator) else _Evaluator(cohort_or_ev)


# ---------------------------------------------------------------- selection stages
# Tie rules (smallest key wins among candidates within EPS of the top score).

def key_current(c):
    return (_thr_dist(c["threshold"]), c["phase"], c["C"], c["threshold"])


def key_proposed(c):
    return (-c["transition_hits"], _thr_dist(c["threshold"]), SUMMARIES.index(c["summary"]),
            SAMPLERS.index(c["sampler"]), c["C"], c["threshold"])


def key_history_only(c):
    return (_thr_dist(c["threshold"]), c["C"], c["threshold"])


def key_smoothed(c):
    return (-c["w"], _thr_dist(c["threshold"]), c["threshold"])


def select_current(cohort) -> dict:
    """Stage 1: phase / no phase x C x threshold for `current`. Returns {"best", "candidates"}."""
    ev = _as_evaluator(cohort)
    cands = [c for phase in (0, 1) for c in _grid(ev, "current", phase, None, None)]
    best = _best(cands, key_current)
    return {"best": best, "candidates": cands}


def select_proposed(cohort, current_config: dict) -> dict:
    """Stage 2: eight (sampler, summary, phase) combinations of `history` over the C and threshold grids.

    `current_config` is the stage 1 best; it fixes the common feature set that history_only uses later.
    """
    ev = _as_evaluator(cohort)
    cands = [c for sampler, summary, phase in product(SAMPLERS, SUMMARIES, (0, 1))
             for c in _grid(ev, "history", phase, summary, sampler)]
    best = _best(cands, key_proposed)
    return {"best": best, "candidates": cands}


def select_history_only(cohort, summary: str, current_config: dict) -> dict:
    """Stage 3: history_only on the common (stage 1) features, chronological history, the proposed summary."""
    ev = _as_evaluator(cohort)
    cands = _grid(ev, "history_only", current_config["phase"], summary, "ordered")
    best = _best(cands, key_history_only)
    return {"best": best, "candidates": cands}


def tune_smoothed(cohort, current_config: dict) -> dict:
    """Stage 4: w x threshold on the stage 1 current fit in every fold."""
    ev = _as_evaluator(cohort)
    cands = [ev.candidate("smoothed", current_config["phase"], None, None, current_config["C"], thr, w)
             for w in W_GRID for thr in THRESHOLD_GRID]
    best = _best(cands, key_smoothed)
    return {"best": best, "candidates": cands}


# ---------------------------------------------------------------- diagnostics and output

def _phase_ablation(candidates: list) -> dict:
    """Best score with and without phase features. Reported only; never changes a selection."""
    return {str(phase): max(c["score"] for c in candidates if c["phase"] == phase) for phase in (0, 1)}


def _summary(c: dict) -> dict:
    keys = ("model", "sampler", "summary", "phase", "C", "threshold", "w", "score", "transition_hits")
    return {k: c[k] for k in keys}


def run_selection(cohort: dict) -> dict:
    """All four stages, in order. Each stage depends only on earlier ones."""
    ev = _Evaluator(cohort)
    current = select_current(ev)
    proposed = select_proposed(ev, current["best"])
    history_only = select_history_only(ev, proposed["best"]["summary"], current["best"])
    smoothed = tune_smoothed(ev, current["best"])
    diagnostics = {
        "phase_ablation_current": _phase_ablation(current["candidates"]),
        "phase_ablation_proposed": _phase_ablation(proposed["candidates"]),
        "phase_ablation_disagrees_current":
            max(_phase_ablation(current["candidates"]).items(), key=lambda kv: kv[1])[0] != str(current["best"]["phase"]),
        "transition_hits": {name: stage["best"]["transition_hits"] for name, stage in
                            (("current", current), ("proposed", proposed),
                             ("history_only", history_only), ("smoothed", smoothed))},
    }
    return {"current": current, "proposed": proposed, "history_only": history_only, "smoothed": smoothed,
            "diagnostics": diagnostics}


def _blank(v):
    return "" if v is None else v


def cv_rows(result: dict) -> list:
    rows = []
    for stage in ("current", "proposed", "history_only", "smoothed"):
        for c in result[stage]["candidates"]:
            for person, s in sorted(c["per_person"].items()):
                rows.append({"model": c["model"], "sampler": _blank(c["sampler"]), "summary": _blank(c["summary"]),
                             "phase": c["phase"], "C": c["C"], "threshold": c["threshold"],
                             "current_weight": _blank(c["w"]), "held_out_person": person, **s})
    return rows


def cv_csv_bytes(result: dict) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(cv_rows(result))
    return buf.getvalue().encode("utf-8")


def write_staging(result: dict, staging_dir=STAGING_DIR) -> list:
    """Write cv.csv and selection.json to the staging path. Publishing to results/public/model/ is the freeze's job."""
    selection = {"selected": {k: _summary(result[k]["best"]) for k in ("current", "proposed", "history_only", "smoothed")},
                 "diagnostics": result["diagnostics"]}
    pairs = [(staging_dir / "cv.csv", cv_csv_bytes(result)),
             (staging_dir / "selection.json", (json.dumps(selection, indent=2, sort_keys=True) + "\n").encode())]
    atomic_publish(pairs)
    return [p for p, _ in pairs]


# ---------------------------------------------------------------- freeze

FREEZE_DIR = ROOT / "results" / "public" / "model"
FROZEN_SRC = ("__init__.py", "__main__.py", "data.py", "pose.py", "features.py", "train.py")
BUNDLE_KEYS = ("current", "history", "history_only")
CLASS_CONVENTION = "raw_label 1 = correct, 0 = incorrect; p = probability of incorrect"
_rename = os.rename  # a seam: tests make the final rename fail


def check_public_provenance(*, root=ROOT, derived_dir=None, audit_path=None) -> tuple:
    """Verify the public inputs against qc.json and the current code. Returns (qc, rows).

    Reads only the public derived directory and the public audit. Any mismatch raises
    ValidationError naming the offending path, before anything is fitted or written.
    """
    root = Path(root)
    derived_dir = Path(derived_dir) if derived_dir else root / "data" / "derived" / "public"
    audit_path = Path(audit_path) if audit_path else root / "results" / "public" / "file_audit.json"
    qc_path, csv_path = derived_dir / "qc.json", derived_dir / "features.csv"

    if not qc_path.is_file():
        raise ValidationError(f"{qc_path}: missing; run features --split public")
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    if qc.get("split") != "public":
        raise ValidationError(f"{qc_path}: split is {qc.get('split')!r}, expected 'public'")
    if not csv_path.is_file():
        raise ValidationError(f"{csv_path}: missing feature table")
    data = csv_path.read_bytes()
    if sha256_bytes(data) != qc["features_csv"]["sha256"]:
        raise ValidationError(f"{csv_path}: SHA-256 differs from {qc_path}; the table was edited after QC")

    if not audit_path.is_file():
        raise ValidationError(f"{audit_path}: missing; run check-public first")
    if sha256_file(audit_path) != qc["inputs"].get(rel_key(audit_path, root)):
        raise ValidationError(f"{audit_path}: stale; it changed since features --split public ran")

    live = code_hashes()
    for name in sorted(set(live) | set(qc["code_sha256"])):
        if live.get(name) != qc["code_sha256"].get(name):
            raise ValidationError(f"{root / 'src' / name}: code changed since features --split public ran")
    now = package_versions()
    for name in sorted(set(now) | set(qc["packages"])):
        if now.get(name) != qc["packages"].get(name):
            raise ValidationError(
                f"package {name}: version {now.get(name)} differs from {qc['packages'].get(name)} "
                f"recorded in {qc_path}")

    floor = qc["cohort_floor"]
    if not floor["passed"]:
        raise ValidationError(f"{qc_path}: public class floor failed for {', '.join(floor['failing_people'])}")
    return qc, csv_to_rows(data, str(csv_path))


def _fit_model(model_id: str, config: dict, cohort: dict):
    cols = _columns(config["phase"])
    purpose = "train" if config["sampler"] == "order_blind" else "inference"
    inputs = build_inputs(model_id, cohort["rows"], targets=cohort["targets"], columns=cols,
                          summary=config["summary"] or "median", purpose=purpose)
    y = np.array([r["raw_label"] for r in cohort["targets"]])
    return fit_pipeline(inputs.X, y, config["C"]), cols


def refit(cohort: dict, result: dict, *, view_deg, pose_source: str) -> dict:
    """Fit the three frozen pipelines on every public target, using the selection output unchanged."""
    _check_floor(cohort)
    common = {
        "seed": SEED, "class_convention": CLASS_CONVENTION, "view_deg": view_deg, "pose_source": pose_source,
        "n_targets": len(cohort["targets"]), "n_people": len(cohort["per_person"]),
        "cohort_counts": cohort["per_person"],
        "n_trials": len(cohort["rows"]),
    }
    chosen = {"current": ("current", result["current"]["best"]),
              "history": ("history", result["proposed"]["best"]),
              "history_only": ("history_only", result["history_only"]["best"])}
    bundle = {}
    for key, (model_id, cfg) in chosen.items():
        pipe, cols = _fit_model(model_id, cfg, cohort)
        bundle[key] = {"pipeline": pipe, "threshold": cfg["threshold"], "C": cfg["C"], "sampler": cfg["sampler"],
                       "summary": cfg["summary"], "phase": cfg["phase"], "features": list(cols), **common}
    sm = result["smoothed"]["best"]
    bundle["current"]["smoothing"] = {"w": sm["w"], "threshold": sm["threshold"]}
    return bundle


def _installed_packages() -> list:
    names = {f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions() if d.metadata["Name"]}
    return sorted(names)


def _input_paths(root: Path, derived_dir: Path, audit_path: Path) -> list:
    return ([root / "requirements.txt"] + [root / "src" / n for n in FROZEN_SRC]
            + [audit_path, derived_dir / "features.csv", derived_dir / "qc.json"])


def freeze_record(result: dict, bundle_bytes: bytes, cv_bytes: bytes, qc: dict, *, root, derived_dir, audit_path,
                  freeze_dir, now=None) -> dict:
    hashes = {rel_key(p, root): sha256_file(p) for p in _input_paths(root, derived_dir, audit_path)}
    hashes[rel_key(freeze_dir / "cv.csv", root)] = sha256_bytes(cv_bytes)
    hashes[rel_key(freeze_dir / "bundle.pkl", root)] = sha256_bytes(bundle_bytes)
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "frozen_utc": stamp,
        "python": package_versions()["python"],
        "packages": _installed_packages(),
        "view_deg": qc["view_deg"],
        "pose_source": qc["pose_source"],
        "seed": SEED,
        "class_convention": CLASS_CONVENTION,
        "settings": {"current": _summary(result["current"]["best"]),
                     "history": _summary(result["proposed"]["best"]),
                     "history_only": _summary(result["history_only"]["best"]),
                     "smoothed": _summary(result["smoothed"]["best"])},
        "sha256": dict(sorted(hashes.items())),
    }


def _verify_staging(staging: Path, freeze_dir: Path, record: dict, result: dict, root: Path) -> None:
    """Check every hash, the bundle keys and the shapes before the staging directory is published."""
    final = {rel_key(freeze_dir / n, root): staging / n for n in ("cv.csv", "bundle.pkl")}
    for key, digest in record["sha256"].items():
        path = final.get(key, root / key)
        if not path.is_file():
            raise ValidationError(f"{path}: listed in freeze.json but missing")
        if sha256_file(path) != digest:
            raise ValidationError(f"{path}: SHA-256 differs from freeze.json")
    bundle = pickle.loads((staging / "bundle.pkl").read_bytes())
    if tuple(sorted(bundle)) != tuple(sorted(BUNDLE_KEYS)):
        raise ValidationError(f"{staging / 'bundle.pkl'}: keys {sorted(bundle)} differ from {sorted(BUNDLE_KEYS)}")
    for key, entry in bundle.items():
        width = len(entry["features"]) * (4 if key == "history" else 1)  # history is [x, h, x-h, |x-h|]
        if entry["pipeline"].n_features_in_ != width:
            raise ValidationError(f"{staging / 'bundle.pkl'}: {key} input width does not match its feature list")
    cv_lines = (staging / "cv.csv").read_text(encoding="utf-8").splitlines()
    if tuple(cv_lines[0].split(",")) != CV_COLUMNS or len(cv_lines) != 1 + len(cv_rows(result)):
        raise ValidationError(f"{staging / 'cv.csv'}: header or row count differs from the selection")


def freeze(*, root=ROOT, derived_dir=None, audit_path=None, freeze_dir=None, now=None) -> Path:
    """Public provenance, selection, refit, then verified atomic publication. Never replaces a freeze."""
    root = Path(root)
    freeze_dir = Path(freeze_dir) if freeze_dir else root / "results" / "public" / "model"
    derived_dir = Path(derived_dir) if derived_dir else root / "data" / "derived" / "public"
    audit_path = Path(audit_path) if audit_path else root / "results" / "public" / "file_audit.json"
    if freeze_dir.exists():
        raise ValidationError(f"{freeze_dir}: already exists; a freeze is never replaced or modified")

    qc, rows = check_public_provenance(root=root, derived_dir=derived_dir, audit_path=audit_path)
    cohort = build_cohort(rows)
    _check_floor(cohort)
    result = run_selection(cohort)
    bundle = refit(cohort, result, view_deg=qc["view_deg"], pose_source=qc["pose_source"])

    bundle_bytes = pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL)
    cv_bytes = cv_csv_bytes(result)
    record = freeze_record(result, bundle_bytes, cv_bytes, qc, root=root, derived_dir=derived_dir,
                           audit_path=audit_path, freeze_dir=freeze_dir, now=now)

    freeze_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".model-", suffix=".tmp", dir=freeze_dir.parent))
    try:
        (staging / "cv.csv").write_bytes(cv_bytes)
        (staging / "bundle.pkl").write_bytes(bundle_bytes)
        (staging / "freeze.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _verify_staging(staging, freeze_dir, record, result, root)
        if freeze_dir.exists():
            raise ValidationError(f"{freeze_dir}: appeared during the freeze; nothing was published")
        os.chmod(staging, 0o755)
        _rename(staging, freeze_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return freeze_dir


def run(args) -> int:
    path = freeze()
    record = json.loads((path / "freeze.json").read_text(encoding="utf-8"))
    print(f"froze {path} at {record['frozen_utc']}")
    for name, digest in record["sha256"].items():
        print(f"  {digest}  {name}")
    return 0
