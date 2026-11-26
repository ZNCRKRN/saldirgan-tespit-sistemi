"""Mine labelled training clips for review while keeping evaluation data isolated."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.video import r3d_18

from ilk_egitim import matches, read_clip


def reviewed_starts(row, n, span):
    if not row.get("intervals"):
        return np.unique(np.rint(np.linspace(0, n-span, min(12, int(np.ceil(n/span))))).astype(int))
    # Positive UBI clips must lie entirely inside an annotated interval.
    starts = sorted({s for a, b in row["intervals"] if b-a >= span
                     for s in (a, (a+b-span)//2, b-span)})
    ids = np.rint(np.linspace(0, len(starts)-1, min(12, len(starts)))).astype(int)
    return [starts[i] for i in ids]


def mine(work, ubi_root, checkpoint, out):
    manifest = Path(__file__).parent / "veri/egitim_ayrimi_v1.jsonl"
    rows = list(map(json.loads, manifest.read_text(encoding="utf8").splitlines()))
    train = [r for r in rows if r["split"]=="egitim" and r["indoor_fixed"]]
    excluded = [r for r in rows if r["split"]!="egitim"]
    for key in ("sha", "group"):
        assert not {r[key] for r in train} & {r[key] for r in excluded}
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = r3d_18(weights=None)
    net.fc = torch.nn.Linear(net.fc.in_features, 1)
    net.load_state_dict(saved["model"])
    net.to(device).eval()
    threshold = saved["threshold"]
    candidates = []
    scanned = windows = 0
    for i, row in enumerate(train):
        path = (ubi_root if row["source"]=="UBI" else work) / row["path"]
        if not matches(path, row["sha"]):
            raise ValueError(str(path))
        cap = cv2.VideoCapture(str(path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if n<1 or not np.isfinite(fps) or fps<=0:
                raise ValueError(str(path))
            span = min(n, max(1, round(fps*1.6)))
            starts = reviewed_starts(row, n, span)
            if not len(starts):
                continue
            scores = []
            with torch.inference_mode():
                for j in range(0, len(starts), 6):
                    x = torch.stack([read_clip(cap, int(s), int(s)+span, False) for s in starts[j:j+6]])
                    scores.extend(net(x.to(device)).sigmoid().flatten().tolist())
        finally:
            cap.release()
        scanned += 1
        windows += len(starts)
        # For weak positive labels require the entire sampled video to be missed.
        # Keep the strongest response for review, including on the missed positives.
        best = int(np.argmax(scores))
        if (scores[best]>=threshold) != bool(row["label"]):
            s = int(starts[best])
            candidates.append(dict(id=row["id"], source=row["source"], label=row["label"],
                                   group=row["group"], sha=row["sha"], start_frame=s,
                                   end_frame_exclusive=s+span, fps=fps, start_s=s/fps, end_s=(s+span)/fps,
                                   score=scores[best], annotation="event" if row.get("intervals") else "video"))
        if (i+1)%100==0:
            print("Training review", i+1, "/", len(train), flush=True)
    report = dict(split="egitim", threshold=threshold, eligible=len(train), scanned=scanned,
                  windows=windows, selected=len(candidates), candidates=candidates)
    out.write_text(json.dumps(report, indent=2), encoding="utf8")
    print("Reviewed", scanned, "videos,", windows, "windows. Candidates:", len(candidates), flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "ubi_root", "checkpoint", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    mine(args.work, args.ubi_root, args.checkpoint, args.output)
