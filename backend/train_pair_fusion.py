"""Train a second-stage decision model. Run only on the development split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from app.ml.pair_fusion import features, predict


def load_split(folder, subset):
    manifest = json.loads((folder / "split.json").read_bytes())
    seen = set()
    rows = []
    for item in manifest:
        key = item["id"]
        if (not key.isalnum() or key in seen or item["split"] not in ("dev", "test")
                or any(f in seen for f in item["files"])):
            raise ValueError("Geçersiz ya da yinelenen sahne.")
        seen.update([key, *item["files"]])
        if item["split"] != subset:
            continue
        row = json.loads((folder / "scores" / f"{key}.json").read_bytes())
        if row["id"] != key or row["label"] != item["label"] or not row["windows"]:
            raise ValueError("Skorlar ve sahne etiketleri uyuşmuyor.")
        rows.append(row)
    return rows


def fit(rows, penalty):
    # Each clip is one bag of windows with one label. Smooth max pooling
    # approximates 'any alarm' without assigning a positive label to every window.
    y = np.array([r["label"] for r in rows])
    counts = np.bincount(y)
    scale = .5 / counts[y]
    bags = [np.array([features(w["views"]) for w in r["windows"]]) for r in rows]
    x = np.vstack(bags)
    centers, spread = x.mean(0), x.std(0).clip(.1)
    x = (x - centers) / spread
    indices = np.repeat(np.arange(len(rows)), [len(b) for b in bags])
    starts = np.r_[0, np.cumsum([len(b) for b in bags[:-1]])]
    weights = np.full(x.shape[1], .15)
    bias = 0.
    for _ in range(800):
        z = x @ weights
        peaks = np.maximum.reduceat(z, starts)
        # Treat almost equally strong windows similarly in the gradient.
        exp = np.exp(6 * (z - peaks[indices]))
        totals = np.add.reduceat(exp, starts)
        logits = peaks + np.log(totals)/6 + bias
        error = scale * (1 / (1 + np.exp(-logits)) - y)
        grad = x.T @ (exp * (error / totals)[indices]) + penalty * weights
        weights = np.maximum(0, weights - .25 * grad)
        bias -= .25 * error.sum()
    weights = weights / spread
    return dict(weights=weights.tolist(), bias=float(bias - centers @ weights),
                threshold=.5, version="AIRTLab-1")


def peak(row, params):
    return max(predict(w["views"], params)["score"] for w in row["windows"])


def train(rows):
    rng = np.random.default_rng(22091221)
    y = np.array([r["label"] for r in rows])
    fold = np.zeros(len(rows), dtype=int)
    for label in (0, 1):
        ix = rng.permutation(np.where(y == label)[0])
        if len(ix) < 5:
            raise ValueError("Her sınıfta en az beş geliştirme sahnesi gerekli.")
        fold[ix] = np.arange(len(ix)) % 5
    candidates = []
    for penalty in (.01, .05, .2):
        scores = np.zeros(len(rows))
        for i in range(5):
            m = fit([r for j, r in enumerate(rows) if fold[j] != i], penalty)
            for j in np.where(fold == i)[0]:
                scores[j] = peak(rows[j], m)
        for threshold in np.arange(25, 81) / 100:
            positive = scores >= threshold
            recall = positive[y == 1].mean()
            specificity = 1 - positive[y == 0].mean()
            # Equal weight for both classes. Break ties in favor of recall.
            candidates.append((round(float((recall + specificity) / 2), 8),
                               float(recall), float(specificity), penalty, float(threshold)))
    balanced, recall, specificity, penalty, threshold = max(candidates)
    params = fit(rows, penalty)
    params.update(threshold=threshold, penalty=penalty, scenes=len(rows),
                  selection=dict(balanced_accuracy=balanced, recall=recall, specificity=specificity))
    return params


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = train(load_split(args.folder, "dev"))
    model["manifest"] = hashlib.sha256((args.folder / "split.json").read_bytes()).hexdigest()
    args.output.write_text(json.dumps(model, indent=2) + "\n", encoding="utf8")
    print(model)
