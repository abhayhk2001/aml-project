"""Phase 3 part 1: public cohort, history, order-blind draw, model inputs and the fixed logistic pipeline.

Selection (LOPO) and freezing import these functions unchanged. Rows are the dicts from
`src.features.read_verified_features`. Semantic label: 1 = correct, 0 = incorrect.
"""

from __future__ import annotations

import hashlib
import warnings
from collections import defaultdict

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import ValidationError
from src.features import FEATURE_COLUMNS, FLOOR_PER_CLASS, attach_history, row_key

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
    return {"targets": targets, "per_person": per_person, "failing_people": failing}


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


def build_inputs(model_id: str, targets: list, rows: list, *, columns=FEATURE_COLUMNS,
                 summary: str = "median", purpose: str = "train") -> Inputs:
    """Build the input matrix for one model.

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
