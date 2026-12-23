"""Evaluate paired recordings using the same decision code as the UI."""
import json
from datetime import datetime

import cv2
import torch

from app.config import settings
from app.ml.window_bank import active_scorer
from app.paired_video import ROOT, Replay, catalog


def score(spec):
    scorer = active_scorer(settings.model_dir / "ubi_r3d18.pt")
    replay = Replay(spec)
    windows = []
    try:
        while True:
            pair = replay.read()
            if pair is None:
                break
            t, frames, _ = pair
            result = scorer.update(frames, t)
            if result is not None:
                windows.append(result)
    finally:
        replay.close()
    if not windows:
        raise ValueError("Kayıt en az bir pencere vermedi.")
    return dict(id=spec["id"], group=spec["group"], label=spec["label"],
                split=spec.get("split", "pilot"),
                learned=any(w["fusion"]["alarm"] for w in windows)
                if all(w.get("fusion") for w in windows) else None,
                windows=windows, a=any(w["reasons"][0] for w in windows),
                b=any(w["reasons"][1] for w in windows),
                either=any(w["state"] != "quiet" for w in windows),
                both=any(w["state"] == "alarm" for w in windows))


def metrics(rows):
    report = {}
    rules = ["a", "b", "either", "both"]
    if rows and all(r.get("learned") is not None for r in rows):
        rules.append("learned")
    for rule in rules:
        tp, fn, fp, tn = [sum(r["label"] == y and r[rule] == pred for r in rows)
                          for y, pred in ((1, True), (1, False), (0, True), (0, False))]
        report[rule] = dict(tp=tp, fn=fn, fp=fp, tn=tn)
    return report


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    rows = []
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("pilot", "test"), default="pilot")
    args = parser.parse_args()
    specs = {k: s for k, s in catalog().items() if s.get("split", "pilot") == args.split}
    if not specs:
        raise SystemExit("Kayıt çifti bulunamadı.")
    output = ROOT / datetime.now().strftime("sonuc-%Y%m%d-%H%M%S-%f.json")
    for spec in specs.values():
        if spec.get("label") not in (0, 1) or not spec.get("group"):
            raise ValueError("Değerlendirme için her çiftin grubu ve 0/1 etiketi gerekli.")
        r = score(spec)
        rows.append(r)
        print(r["id"], len(r["windows"]), r["a"], r["b"], r["both"], flush=True)
        summary = {g: metrics([r for r in rows if r["group"] == g])
                   for g in sorted({r["group"] for r in rows})}
        output.write_text(json.dumps(dict(planned=len(specs), split=args.split, summary=summary,
                                          records=rows), indent=1), encoding="utf8")
    print(summary, output)
