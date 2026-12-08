"""Compare two incremental heads on all indoor validation windows in one pass."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models.video import r3d_18

from ilk_egitim import matches, metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.ml import indoor_video
from app.ml.indoor_video import alarm_intervals, normalized_batches, starts_for_video


def features_for_camera(cap, starts, span, device, net, cache_file):
    if cache_file and cache_file.is_file():
        try:
            features = np.load(cache_file, allow_pickle=False)
        except (ValueError, EOFError):
            features = None
        if (isinstance(features, np.ndarray) and features.shape == (len(starts), 512)
                and features.dtype == np.float32 and np.isfinite(features).all()):
            return torch.from_numpy(features)
    features = torch.cat([net(x).cpu() for x in normalized_batches(cap, starts, span, device)])
    if cache_file:
        with tempfile.NamedTemporaryFile(dir=cache_file.parent, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            with tmp_path.open("wb") as fp:
                np.save(fp, features.numpy(), allow_pickle=False)
            os.replace(tmp_path, cache_file)
        finally:
            tmp_path.unlink(missing_ok=True)
    return features


def compare(original, updated, ubi_root, output, cache=None):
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
    net.fc = nn.Identity()
    net.to(device).eval()
    if cache:
        key = hashlib.sha256()
        with original.open("rb") as fp:
            for block in iter(lambda: fp.read(1024 * 1024), b""):
                key.update(block)
        key.update(Path(indoor_video.__file__).read_bytes())
        key.update(f"r3d18-pool-v1/{cv2.__version__}/{torch.__version__}/{device}".encode())
        cache = cache / key.hexdigest()
        cache.mkdir(parents=True, exist_ok=True)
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
                fps = cap.get(cv2.CAP_PROP_FPS)
                span, starts = starts_for_video(n, fps)
                cached = cache / (row["sha"] + ".npy") if cache else None
                features = features_for_camera(cap, starts, span, device, net, cached)
                scores = head(features).sigmoid().numpy()
            finally:
                cap.release()
            total += len(starts)
            tags = np.zeros(n, dtype=bool)
            for a, b in row.get("intervals", []):
                tags[a:b] = True
            sampled = np.stack([np.linspace(s, s+span-1, 16).round().astype(int) for s in starts])
            covered = tags[sampled].sum(axis=1) >= 8
            for col, name in enumerate(results):
                alarms = scores[:, col] >= threshold
                event_frames = sampled[alarms]
                hits = sum(bool((((event_frames >= a) & (event_frames < b)).sum(axis=1) >= 8).any())
                           for a, b in row.get("intervals", []))
                ranges = alarm_intervals(starts, scores[:, col].tolist(), span, fps, threshold)
                results[name].append(dict(id=row["id"], label=row["label"], score=float(scores[:, col].max()),
                                          event_hit=bool((alarms & covered).any()), alarms=int(alarms.sum()),
                                          annotated_intervals=len(row.get("intervals", [])), interval_hits=hits,
                                          alarm_ranges=len(ranges)))
            if (i+1) % 10 == 0:
                print("Yoğun tarama", i+1, "/", len(rows), flush=True)
    report = {name:dict(video=metrics(videos, threshold), event_hits=sum(r["event_hit"] for r in videos),
                        alarm_windows=sum(r["alarms"] for r in videos),
                        interval_hits=sum(r["interval_hits"] for r in videos),
                        annotated_intervals=sum(r["annotated_intervals"] for r in videos),
                        normal_alarm_ranges=sum(r["alarm_ranges"] for r in videos if not r["label"]))
              for name, videos in results.items()}
    output.write_text(json.dumps(dict(windows=total,summary=report,results=results), indent=2), encoding="utf8")
    print(total, report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "updated", "ubi_root", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--cache", type=Path, help="Reuse frozen validation features between head comparisons")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    compare(args.original, args.updated, args.ubi_root, args.output, args.cache)
