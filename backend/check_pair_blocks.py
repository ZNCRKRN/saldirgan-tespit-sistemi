"""Additional stress test by file number. Does not overwrite the deployed weights."""
import json

from app.paired_video import ROOT
from train_pair_fusion import load_split, peak, train
from pair_test import metrics


def block(row):
    # AIRTLab contains V01..V115 and N01..N60. Keep consecutive takes together.
    return (int(row["id"][1:])-1) // (23 if row["label"] else 12)


def run(folder):
    rows = load_split(folder, "dev") + load_split(folder, "test")
    if len(rows) != 175:
        raise ValueError("Bu ek denetim 175 AIRTLab sahnesi içindir.")
    rows.sort(key=lambda r: r["id"])
    details = []
    pooled = []
    for fold in range(5):
        fit_rows = [r for r in rows if block(r) != fold]
        other = [r for r in rows if block(r) == fold]
        if len(other) != 35:
            raise ValueError("Her grupta 23 şiddet ve 12 normal sahne olmalı.")
        params = train(fit_rows)
        predictions = []
        for r in other:
            score = peak(r, params)
            predictions.append(dict(id=r["id"], label=r["label"], a=r["a"], b=r["b"],
                                    either=r["either"], both=r["both"], score=score,
                                    learned=score >= params["threshold"]))
        details.append(dict(fold=fold+1, threshold=params["threshold"],
                            metrics=metrics(predictions), predictions=predictions))
        pooled.extend(predictions)
    return dict(metrics=metrics(pooled), blocks=details)


if __name__ == "__main__":
    folder = ROOT / "degerlendirme"
    report = run(folder)
    (folder / "bloklar.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report["metrics"])
    for item in report["blocks"]:
        print(item["fold"], item["threshold"], item["metrics"]["learned"])
