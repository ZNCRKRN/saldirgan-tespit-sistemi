"""Calibrate alarm boundaries on training videos and score them on UBI validation."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from ilk_egitim import matches

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.ml import indoor_video as video


def collect(rows, root, checkpoint, cache, out):
    net, device, threshold = video.load_model(checkpoint, checkpoint.stat().st_mtime_ns)
    digest = hashlib.sha256(checkpoint.read_bytes())
    digest.update(Path(video.__file__).read_bytes())
    digest.update(f"r3d18-pool-v1/{cv2.__version__}/{torch.__version__}/{device}".encode())
    folder = cache / digest.hexdigest()
    records = []
    with torch.inference_mode():
        for row in rows:
            path = root / row["path"]
            if not matches(path, row["sha"]):
                raise ValueError(f"Video differs from manifest: {path}")
            cap = cv2.VideoCapture(str(path))
            try:
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                truth = row.get("intervals", [])
                annotation = np.loadtxt(root / "annotation" / (path.stem + ".csv"), dtype=int)
                edges = np.flatnonzero(np.diff(annotation, prepend=0, append=0)).reshape(-1, 2)
                if len(annotation) != n or edges.tolist() != truth:
                    raise ValueError(f"Frame annotation mismatch: {path}")
                span, starts = video.starts_for_video(n, fps)
                cached = folder / (row["sha"] + ".npy")
                if cached.is_file():
                    features = torch.from_numpy(np.load(cached, allow_pickle=False))
                    if features.shape != (len(starts), 512):
                        raise ValueError(f"Invalid embedding matrix: {cached}")
                    scores = net.fc(features.to(device)).sigmoid().flatten().tolist()
                else:
                    scores = [p for batch in video.normalized_batches(cap, starts, span, device)
                              for p in net(batch).sigmoid().flatten().tolist()]
                records.append(dict(id=row["id"], split=row["split"], fps=fps, frames=n,
                                    span=span, starts=starts, scores=scores, truth=truth))
            finally:
                cap.release()
            if len(records) % 5 == 0:
                print("Scored", len(records), "/", len(rows), flush=True)
    out.write_text(json.dumps(dict(threshold=threshold, records=records)), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "checkpoint", "cache", "scores", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    manifest = Path(__file__).parent / "veri/egitim_ayrimi_v1.jsonl"
    rows = [r for r in map(json.loads, manifest.read_text(encoding="utf8").splitlines())
            if r["source"] == "UBI" and r["indoor_fixed"]]
    rng = random.Random(2209)
    training = [r for label, count in ((1, 20), (0, 10))
                for r in rng.sample([r for r in rows if r["split"] == "egitim" and r["label"] == label], count)]
    validation = [r for r in rows if r["split"] == "dogrulama"]
    for field in ("sha", "group"):
        assert not {r[field] for r in training} & {r[field] for r in validation}
    collect(training + validation, args.root, args.checkpoint, args.cache, args.scores)
    from zaman_karsilastir import compare
    compare(args.scores, args.output)


if __name__ == "__main__":
    main()
