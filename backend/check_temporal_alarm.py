"""Select a temporal decision rule on dev only. Never count review as an alarm."""
import argparse
import json
from pathlib import Path

from app.ml.temporal_alarm import scale_votes, gated_votes
from app.ml.pair_fusion import parameters
from app.paired_video import ROOT


def first_times(baseline, trial, model=None):
    if model is None:
        model = parameters()
    if (trial["id"], trial["label"]) != (baseline["id"], baseline["label"]):
        raise ValueError("Kayıt kimliği veya etiketi uyuşmuyor.")
    first = {"original": next((w["time"] for w in baseline["windows"]
                               if w["state"] == "alarm"), None)}
    by_time = {}
    for s, windows in trial["windows"].items():
        for w in windows:
            by_time.setdefault(round(w["time"] * 10), {})[int(s)] = w
    previous = set()
    for t, windows in sorted(by_time.items()):
        votes, previous = scale_votes(windows, previous if t - 4 in by_time else set())
        if model:
            votes.update(gated_votes(windows, model))
        for policy, yes in votes.items():
            first.setdefault(policy, None)
            if yes and first[policy] is None:
                first[policy] = t / 10
    return dict(id=trial["id"], label=trial["label"], first=first)


def stats(rows):
    result = {}
    for name in rows[0]["first"]:
        counts = [sum(r["label"] == y and (r["first"][name] is not None) == flag
                      for r in rows)
                  for y, flag in ((1, True), (1, False), (0, True), (0, False))]
        result[name] = dict(zip(("tp", "fn", "fp", "tn"), counts))
    return result


def choose(scores):
    # Lock on development scenes. Require at least as many true positives
    # and no more false positives. Prefer higher balanced accuracy.
    base = scores["original"]
    n_pos, n_neg = base["tp"] + base["fn"], base["fp"] + base["tn"]
    if min(n_pos, n_neg) == 0:
        raise ValueError("Seçim için iki sınıf da gerekli.")
    candidates = [k for k, v in scores.items()
                  if v["tp"] >= base["tp"] and v["fp"] <= base["fp"]]
    return max(candidates, key=lambda k: (scores[k]["tp"] * n_neg - scores[k]["fp"] * n_pos,
                                          scores[k]["tp"]))


def evaluate(specs, old, new, model=None):
    rows = []
    for item in specs:
        path = item["id"] + ".json"
        if not item["id"].isalnum():
            raise ValueError("Geçersiz kimlik.")
        row = first_times(json.loads((old / path).read_bytes()),
                          json.loads((new / path).read_bytes()), model)
        if (item["id"], item["label"]) != (row["id"], row["label"]):
            raise ValueError("Etiket eşleşmiyor.")
        rows.append(row)
    return dict(metrics=stats(rows), rows=rows)


def promotion_check(result):
    """Fail closed without an external check or on either validation regression."""
    policy = result["policy"]
    if policy == "original" or "external" not in result:
        return False
    for key in ("dev", "test", "external"):
        metrics = result[key]["metrics"]
        candidate, base = metrics[policy], metrics["original"]
        if candidate["tp"] < base["tp"] or candidate["fp"] > base["fp"]:
            return False
    return result["all"][policy] != result["all"]["original"]


def refit_blocks(specs, folder, new):
    """Recheck the fixed rules with out-of-block fusion coefficients."""
    from check_pair_blocks import block
    from train_pair_fusion import load_split, train

    data = sorted(load_split(folder, "dev") + load_split(folder, "test"), key=lambda r: r["id"])
    rows = []
    for fold in range(5):
        model = train([r for r in data if block(r) != fold])
        other = [s for s in specs if block(s) == fold]
        trial = evaluate(other, folder / "scores", new, model)
        rows.extend(dict(row, fold=fold + 1) for row in trial["rows"])
    if len(rows) != len(specs):
        raise ValueError("Gruplar tüm kayıtları kapsamıyor.")
    return dict(rows=rows, metrics=stats(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--external", type=Path)
    parser.add_argument("--blocks", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "degerlendirme"
    specs = json.loads((folder / "split.json").read_bytes())
    if len({s["id"] for s in specs}) != len(specs):
        raise ValueError("Yinelenen kimlik.")
    dev = evaluate([s for s in specs if s["split"] == "dev"], folder / "scores", args.scores)
    policy = choose(dev["metrics"])
    print("Geliştirme", policy, dev["metrics"])
    result = dict(policy=policy, dev=dev)
    test = evaluate([s for s in specs if s["split"] == "test"], folder / "scores", args.scores)
    result["test"] = test
    result["all"] = stats(dev["rows"] + test["rows"])
    if args.external:
        data = json.loads((args.external / "external.json").read_bytes())
        result["external"] = evaluate(data, args.external / "baseline", args.external / "scores")
    result["passed_checks"] = promotion_check(result)
    if args.blocks:
        result["blocks"] = refit_blocks(specs, folder, args.scores)
    args.output.write_text(json.dumps(result, indent=1), encoding="utf8")
    print("Toplam", result["all"][policy])


if __name__ == "__main__":
    main()
