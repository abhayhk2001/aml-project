"""Experimental single-view, two-fault MotionBERT probes. Public data only."""

import numpy as np
from sklearn.decomposition import PCA

from src import ValidationError
from src.features import row_key
from src.train import SEED, fit_pipeline, row_vector

FAULTS = ("shallow", "inward")


def unit_mean(vectors):
    mean = np.mean(vectors, axis=0)
    norm = np.linalg.norm(mean)
    if not np.isfinite(norm) or not norm:
        raise ValidationError("undefined embedding reference")
    return mean / norm


def references(targets, vectors):
    """One correct centroid per training person, so frequent performers don't dominate."""
    correct = {}
    for row in targets:
        if row["fault"] == "none":
            correct.setdefault(row["person_id"], []).append(vectors[row_key(row)])
    if len(correct) < 2:
        raise ValidationError("need correct references from at least two training people")
    return {p: unit_mean(values) for p, values in correct.items()}


def design(rows, vectors, pca, templates, *, window=None):
    current = np.stack([vectors[row_key(r)] for r in rows])
    features = [np.stack([row_vector(r) for r in rows]), pca.transform(current)]
    similarity = []
    for row, vector, ref in zip(rows, current, templates, strict=True):
        scores = [vector @ ref]
        if window:
            keys = row.get(window)
            if not keys or len(keys) != 3:
                raise ValidationError(f"{row_key(row)}: incomplete history")
            personal = unit_mean([vectors[k] for k in keys])
            scores.extend([vector @ personal, personal @ ref])
        similarity.append(scores)
    return np.column_stack([*features, similarity])


def fit_heads(X, targets):
    labels = [r["fault"] for r in targets]
    if set(labels) - {"none", "both", *FAULTS}:
        raise ValidationError("unexpected supervised fault label")
    return {fault: fit_pipeline(X, [int(label in (fault, "both")) for label in labels], C=0.1)
            for fault in FAULTS}


def fit(targets, vectors, *, history=False):
    current = np.stack([vectors[row_key(r)] for r in targets])
    pca = PCA(n_components=16, random_state=SEED).fit(current)
    ref = references(targets, vectors)
    # Exclude the training subject from their own correct template.
    templates = {p: unit_mean([v for other, v in ref.items() if other != p])
                 for p in {r["person_id"] for r in targets}}
    X = design(targets, vectors, pca, [templates[r["person_id"]] for r in targets],
               window="drawn" if history else None)
    return {"pca": pca, "reference": unit_mean(list(ref.values())),
            "heads": fit_heads(X, targets), "history": history}


def predict(model, rows, vectors):
    X = design(rows, vectors, model["pca"], [model["reference"]] * len(rows),
               window="history" if model["history"] else None)
    return np.column_stack([model["heads"][f].predict_proba(X)[:, 1] for f in FAULTS])


def score(bundle, row, vectors):
    """Score one valid rep, using the single-rep probe after a gap or during warm-up."""
    name = "history" if row.get("history") else "single"
    scores = predict(bundle[name], [row], vectors)[0]
    return {"model": name, **dict(zip(FAULTS, scores)), "flagged": bool(scores.max() >= 0.5)}
