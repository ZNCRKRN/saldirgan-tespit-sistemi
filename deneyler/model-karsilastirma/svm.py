"""Compare two nonlinear video-level heads on the same held-municipality folds."""

from collections import Counter
from pathlib import Path

import numpy as np
import belediye
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from belediye import split_training, summarize
from ortak import HERE, digest, read, write


def features(rows, include_variation):
    result = []
    for row in rows:
        vectors = np.asarray(row["embeddings"])
        average = vectors.mean(0)
        result.append(np.r_[average, vectors.std(0)] if include_variation else average)
    return np.asarray(result)


def labels(rows):
    return [r["label"] for r in rows]


def main():
    baseline = read(HERE / "belediye-sonuclar.json")
    cache = HERE / ("belediye-cache-" + digest(Path(belediye.__file__))[:12])
    pool = [read(f) for f in cache.glob("*.json")]
    train = [r for r in pool if r["path"].startswith("train/")]
    test = [r for r in pool if r["path"].startswith("val/")]
    if len(train) != baseline["total_fit_pool"] or len(test) != 50:
        raise ValueError("Unexpected video feature cohort.")
    results = {}
    for name, include_variation in (("mean", False), ("mean_and_variation", True)):
        all_decisions = []
        by_city = {}
        for city in baseline["folds"]:
            fit, cal = split_training(train, city)
            check = [r for r in test if r["city"] == city]
            counts = Counter((r["city"], r["label"]) for r in fit)
            weights = [len(fit) / (len(counts) * counts[r["city"], r["label"]]) for r in fit]
            model = make_pipeline(StandardScaler(), SVC(C=4, kernel="rbf"))
            model.fit(features(fit, include_variation), labels(fit), svc__sample_weight=weights)
            cal_scores = model.decision_function(features(cal, include_variation))
            negatives = [score for score, label in zip(cal_scores, labels(cal), strict=True) if not label]
            allowed = int(.20 * len(negatives))
            cuts = [float(min(negatives) - 1)] + [float(np.nextafter(v, np.inf)) for v in negatives]
            threshold = min(c for c in cuts if sum(v >= c for v in negatives) <= allowed)
            scores = model.decision_function(features(check, include_variation))
            decisions = [dict(path=r["path"], label=r["label"], alarm=bool(s >= threshold))
                         for r, s in zip(check, scores, strict=True)]
            all_decisions.extend(decisions)
            by_city[city] = dict(threshold=threshold, metrics=summarize(decisions))
        results[name] = dict(aggregate=summarize(all_decisions), by_city=by_city)
        print(name, results[name]["aggregate"], flush=True)
    write(HERE / "svm-sonuclar.json", dict(
        scope="RBF SVM, C=4. Publisher train only, excluding the held municipality.",
        results=results,
    ))


if __name__ == "__main__":
    main()
