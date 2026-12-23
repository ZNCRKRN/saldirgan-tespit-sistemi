from pathlib import Path
import json, csv, hashlib
from train_pair_fusion import load_split
from app.ml.pair_fusion import parameters, predict
from pair_test import metrics
from app.paired_video import ROOT


def evaluate(folder):
    m = parameters()
    if m is None:
        raise ValueError("backend/models/pair_fusion.json gerekli.")
    if hashlib.sha256((folder / "split.json").read_bytes()).hexdigest() != m["manifest"]:
        raise ValueError("Ayrım listesi model ile uyumsuz.")
    rows = load_split(folder, "test")
    records = []
    for row in rows:
        signals = [predict(w["views"], m) for w in row["windows"]]
        first = next((w["time"] for w, s in zip(row["windows"], signals) if s["alarm"]), None)
        record = {k: row[k] for k in ("id", "label", "a", "b", "either", "both")}
        record.update(learned=first is not None, peak=max(s["score"] for s in signals),
                      first=first, rule_time=next((w["time"] for w in row["windows"]
                                                  if w["state"] == "alarm"), None))
        records.append(record)
    return records


if __name__ == "__main__":
    directory = ROOT / "degerlendirme"
    records = evaluate(directory)
    results = metrics(records)
    print(results)
    with (directory / "karsilastirma.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(records[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(records)
    (directory / "sonuc.json").write_text(json.dumps(
        dict(metrics=results, pairs=records), indent=2), encoding="utf8")
