"""Paired replay at 10 Hz. Diagnostic only, with a separate history per time scale."""
import argparse
import json
from pathlib import Path

import cv2
import torch

from app.config import settings
from app.ml.indoor_live import IndoorLiveScorer
from app.ml.window_bank import SPANS, WindowBank
from app.paired_video import Replay


def scan(spec, scorer):
    replay = Replay(spec)
    bank = WindowBank(scorer)
    windows = {str(s): [] for s in SPANS}
    try:
        while (pair := replay.read()) is not None:
            time, frames, _ = pair
            for span, w in bank.update(frames, time).items():
                windows[str(span)].append(dict(time=time, views=w["views"], state=w["state"]))
    finally:
        replay.close()
    if not all(windows.values()):
        raise ValueError(f"{spec['id']} için video çok kısa.")
    return dict(id=spec["id"], label=spec["label"], windows=windows)


def run(manifest, root, dest):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    dest.mkdir(parents=True, exist_ok=True)
    scorer = IndoorLiveScorer(settings.model_dir / "ubi_r3d18.pt", regional=True)
    for n, row in enumerate(json.loads(manifest.read_bytes()), 1):
        if not row["id"].isalnum():
            raise ValueError("Geçersiz kayıt adı.")
        path = dest / (row["id"] + ".json")
        if path.exists():
            raise FileExistsError(path)
        data = scan(dict(row, files=[root / f for f in row["files"]]), scorer)
        path.write_text(json.dumps(data), encoding="utf8")
        if n <= 4 or n % 10 == 0:
            print(n, row["id"], {k: [w["time"] for w in seq if w["state"] == "alarm"]
                                 for k, seq in data["windows"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("manifest", "root", "dest"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
