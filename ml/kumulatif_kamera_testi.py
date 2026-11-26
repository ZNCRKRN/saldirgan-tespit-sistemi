"""Compare two incremental heads on all indoor validation windows in one pass."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models.video import r3d_18

from ilk_egitim import matches, metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.ml.indoor_video import normalized_batches, starts_for_video


def compare(original, updated, ubi_root, output):
    saved = torch.load(original, map_location="cpu", weights_only=True)
    candidate = torch.load(updated, map_location="cpu", weights_only=True)
    if saved["split_id"] != candidate["split_id"] or saved["threshold"] != candidate["threshold"]:
        raise ValueError("Checkpoint splits and thresholds must match")
    for name, value in saved["model"].items():
        if not name.startswith("fc.") and not torch.equal(value, candidate["model"][name]):
            raise ValueError("A shared feature extractor requires identical backbone parameters")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = r3d_18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 1)
    net.load_state_dict(saved["model"])
    head = nn.Linear(net.fc.in_features, 2)
    states = [saved["model"], candidate["model"]]
    head.load_state_dict({k:torch.cat([s["fc."+k] for s in states]) for k in ("weight", "bias")})
    net.fc = head
    net.to(device).eval()
    threshold = saved["threshold"]
    rows = list(map(json.loads, (Path(__file__).parent/"veri/egitim_ayrimi_v1.jsonl").read_text(encoding="utf8").splitlines()))
    rows = [r for r in rows if r["source"]=="UBI" and r["split"]=="dogrulama" and r["indoor_fixed"]]
    results = {"once":[], "sonra":[]}
    total = 0
    with torch.inference_mode():
        for i, row in enumerate(rows):
            path = ubi_root/row["path"]
            if not matches(path, row["sha"]):
                raise ValueError(str(path))
            cap = cv2.VideoCapture(str(path))
            try:
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                span, starts = starts_for_video(n, cap.get(cv2.CAP_PROP_FPS))
                scores = torch.cat([net(x).sigmoid().cpu() for x in normalized_batches(cap, starts, span, device)]).numpy()
            finally:
                cap.release()
            total += len(starts)
            tags = np.zeros(n, dtype=bool)
            for a, b in row.get("intervals", []):
                tags[a:b] = True
            covered = np.array([tags[np.linspace(s, s+span-1, 16).round().astype(int)].sum() >= 8
                                for s in starts])
            for col, name in enumerate(results):
                alarms = scores[:, col] >= threshold
                results[name].append(dict(id=row["id"], label=row["label"], score=float(scores[:, col].max()),
                                          event_hit=bool((alarms & covered).any()), alarms=int(alarms.sum())))
            if (i+1) % 10 == 0:
                print("Yoğun tarama", i+1, "/", len(rows), flush=True)
    report = {name:dict(video=metrics(videos, threshold), event_hits=sum(r["event_hit"] for r in videos),
                        alarm_windows=sum(r["alarms"] for r in videos)) for name, videos in results.items()}
    output.write_text(json.dumps(dict(windows=total,summary=report,results=results), indent=2), encoding="utf8")
    print(total, report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "updated", "ubi_root", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    compare(args.original, args.updated, args.ubi_root, args.output)
