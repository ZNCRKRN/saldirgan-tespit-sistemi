"""Check which original validation alarms persist when temporal motion is removed."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torchvision.models.video import r3d_18

from alarm_dogrulama import indoor_rows, load_candidates
from ilk_egitim import matches, read_clip

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.ml.indoor_video import alarm_intervals


def evaluate(checkpoint, root, score_file, out):
    manifest = Path(__file__).parent / "veri/egitim_ayrimi_v1.jsonl"
    _, val = indoor_rows(manifest)
    candidates = load_candidates(score_file, val)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    threshold = saved["threshold"]
    if threshold != 0.82:
        raise ValueError("Expected the checkpoint used to generate the alarm list.")
    model = r3d_18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(saved["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    results = []
    with torch.inference_mode():
        for row in val:
            starts = candidates[row["id"]]
            windows = []
            if starts:
                path = root / row["path"]
                if not matches(path, row["sha"]):
                    raise ValueError(str(path))
                cap = cv2.VideoCapture(str(path))
                try:
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    span = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), max(1, round(fps * 1.6)))
                    for i in range(0, len(starts), 6):
                        batch = starts[i:i+6]
                        x = torch.stack([read_clip(cap, s, s+span, False) for s in batch]).to(device)
                        dynamic = model(x).sigmoid().flatten().tolist()
                        frozen = model(x[:, :, 8:9].expand_as(x).contiguous()).sigmoid().flatten().tolist()
                        for s, before, after in zip(batch, dynamic, frozen):
                            if before < threshold:
                                raise ValueError(f"Could not reproduce original alarm: {path}:{s}")
                            frames = np.linspace(s, s+span-1, 16).round().astype(int)
                            windows.append(dict(start=s, dynamic=before, frozen=after,
                                                hits=[j for j,(a,b) in enumerate(row.get("intervals", []))
                                                      if ((frames >= a) & (frames < b)).sum() >= 8]))
                finally:
                    cap.release()
            kept = [w for w in windows if w["frozen"] < threshold]
            record = dict(id=row["id"], label=row["label"], windows=windows)
            for mode, alarms in (("original", windows), ("filtered", kept)):
                ranges = alarm_intervals([w["start"] for w in alarms], [w["dynamic"] for w in alarms],
                                         span, fps, threshold) if alarms else []
                record[mode] = dict(alarm_windows=len(alarms), merged=len(ranges),
                                    event_intervals=len({j for w in alarms for j in w["hits"]}))
            results.append(record)
    summary = {}
    for mode in ("original", "filtered"):
        positives = [r[mode] for r in results if r["label"]]
        negatives = [r[mode] for r in results if not r["label"]]
        summary[mode] = dict(tp=sum(bool(v["merged"]) for v in positives),
                             fp=sum(bool(v["merged"]) for v in negatives),
                             normal_ranges=sum(v["merged"] for v in negatives),
                             event_videos=sum(bool(v["event_intervals"]) for v in positives),
                             interval_hits=sum(v["event_intervals"] for v in positives),
                             alarm_windows=sum(r[mode]["alarm_windows"] for r in results))
    out.write_text(json.dumps(dict(threshold=threshold, summary=summary, videos=results), indent=2), encoding="utf8")
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "root", "scores", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    evaluate(args.checkpoint, args.root, args.scores, args.output)
