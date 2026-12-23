"""Select using only development clips. Evaluate a fixed policy on excluded clips."""
import argparse
import json
import math

from app.ml.pair_support import evaluate_clip
from app.ml.pair_fusion import parameters
from app.paired_video import ROOT
from check_pair_blocks import block
from train_pair_fusion import load_split, train


def summary(rows):
    stats = {}
    for key in rows[0]["first"]:
        tp, fn, fp, tn = [sum(r["label"] == y and (r["first"][key] is not None) == p
                              for r in rows)
                          for y, p in ((1, True), (1, False), (0, True), (0, False))]
        stats[key] = dict(tp=tp, fn=fn, fp=fp, tn=tn)
    return stats


def sweep(rows):
    """Diagnostic only. Each offset is relative to that clip's fitted threshold."""
    results = []
    for offset in range(-20, 16):
        hits = [r for r in rows if r["peak"] >= round(r["threshold"] + offset / 100, 8)]
        results.append(dict(offset=offset, tp=sum(r["label"] for r in hits),
                            fp=sum(not r["label"] for r in hits)))
    return results


def select(stats):
    # Limit additional false alarms to five percentage points of normal scenes.
    ref = stats["model"]
    limit = ref["fp"] + math.floor(.05 * (ref["fp"] + ref["tn"]))
    candidates = [k for k, v in stats.items() if k != "both" and v["fp"] <= limit]
    return max(candidates, key=lambda k: (stats[k]["tp"], -stats[k]["fp"]))


def cross_validate(rows):
    report = []
    for fold in range(5):
        model = train([r for r in rows if block(r) != fold])
        for r in rows:
            if block(r) == fold:
                report.append(dict(evaluate_clip(r, model), fold=fold+1))
    return dict(metrics=summary(report), rows=report, sweep=sweep(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "degerlendirme"
    dest = folder / "esik"
    dest.mkdir(exist_ok=True)
    dev = load_split(folder, "dev")
    if not args.evaluate:
        result = cross_validate(sorted(dev, key=lambda r: r["id"]))
        result["policy"] = select(result["metrics"])
        print(result["policy"], result["metrics"])
        (dest / "development.json").write_text(json.dumps(result, indent=1), encoding="utf8")
    else:
        selection = json.loads((dest / "development.json").read_bytes())
        policy = selection["policy"]
        if policy != select(summary(selection["rows"])):
            raise ValueError("Geliştirme sonuçlarıyla seçim uyuşmuyor.")
        test = load_split(folder, "test")
        model = parameters()
        if not model:
            raise ValueError("Karar modeli eksik.")
        trial = [evaluate_clip(r, model) for r in test]
        full = cross_validate(sorted(dev + test, key=lambda r: r["id"]))
        result = dict(policy=policy, test=dict(metrics=summary(trial), rows=trial, sweep=sweep(trial)), blocks=full)
        print(policy, result["test"]["metrics"], full["metrics"])
        (dest / "comparison.json").write_text(json.dumps(result, indent=1), encoding="utf8")
