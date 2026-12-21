"""Run the single-view experiment without modifying the frozen study pipeline."""

import json
import pickle

import numpy as np

from src import ValidationError
from src.data import RESULTS_DIR, atomic_publish
from src.features import attach_history, row_key
from src.probe import FAULTS, fit, predict
from src.probe.motion import CHECKPOINT_SHA, public_embeddings
from src.train import balanced_accuracy, check_public_provenance, lopo_folds, order_blind_draw


def run():
    qc, rows = check_public_provenance()
    attach_history(rows)
    targets = [r for r in rows if r["feature_status"] == "ok" and r["target_eligible"]]
    print("Encoding valid public reps with MotionBERT-Lite…", flush=True)
    vectors = public_embeddings(rows)
    bundle = {"checkpoint_sha256": CHECKPOINT_SHA, "features": qc["features_csv"], "faults": FAULTS}
    results = {}
    matched = [r for r in targets if r["history"]]
    for row in matched:
        row["drawn"] = [row_key(row)[:-1] + (i,) for i in order_blind_draw(row, rows)]
    for name, cohort in (("single", targets), ("matched_single", matched), ("history", matched)):
        use_history = name == "history"
        folds = {}
        for person, train, test in lopo_folds({"targets": cohort}):
            model = fit(train, vectors, history=use_history)
            scores = predict(model, test, vectors)
            flags = scores.max(axis=1) >= 0.5
            truth = [r["raw_label"] == 0 for r in test]
            folds[person] = {
                "balanced_accuracy": balanced_accuracy(truth, flags),
                "predictions": [{"rep": row_key(r), "fault": r["fault"],
                                 **dict(zip(FAULTS, pair)), "flagged": bool(flag)}
                                for r, pair, flag in zip(test, scores, flags)],
            }
        mean = float(np.mean([f["balanced_accuracy"] for f in folds.values()]))
        results[name] = {"mean_balanced_accuracy": mean, "folds": folds}
        print(f"{name}: {len(cohort)} reps, mean balanced accuracy {mean:.2%}")
        if name != "matched_single":
            bundle[name] = fit(cohort, vectors, history=use_history)
    out = RESULTS_DIR / "public" / "probe"
    atomic_publish([(out / "cv.json", json.dumps(results, indent=2, allow_nan=False).encode()),
                    (out / "bundle.pkl", pickle.dumps(bundle))])


if __name__ == "__main__":
    try:
        run()
    except (ImportError, ValidationError) as exc:
        raise SystemExit(f"error: {exc}") from exc
