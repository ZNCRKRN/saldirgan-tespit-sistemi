"""Local paired recordings. Sources come only from the operator's manifest."""
import json
import math
from pathlib import Path

import cv2

from .config import BASE_DIR

ROOT = BASE_DIR.parent / "video-testleri" / "coklu-kamera"


def catalog():
    entries = {}
    rows = []
    evaluation = ROOT / "degerlendirme"
    for manifest in (ROOT / "pairs.json", evaluation / "kayitlar.json",
                     evaluation / "zaman" / "ornekler.json"):
        if manifest.is_file():
            rows.extend(json.loads(manifest.read_text(encoding="utf-8-sig")))
    for row in rows:
        key = row["id"]
        if not key.isalnum() or key in entries:
            raise ValueError("Çift kimliği geçersiz.")
        files = [(ROOT / f).resolve() for f in row["files"]]
        if (len(set(files)) != 2 or len(files) != 2 or
                any(not p.is_relative_to(ROOT.resolve()) or not p.is_file() for p in files)):
            continue
        offsets = row["offset"]
        if len(offsets) != 2 or not all(type(v) is int and 0 <= v <= 100000 for v in offsets):
            raise ValueError("Başlangıç kareleri geçersiz.")
        entries[key] = dict(row, files=files)
    return entries


class Replay:
    """Read both cameras at 10 common source timestamps/s, stopping at the shorter clip."""
    def __init__(self, spec):
        self.caps = []
        self.fps = []
        self.index = [-1, -1]
        self.offset = spec["offset"]
        self.tick = 0
        try:
            for f in spec["files"]:
                cap = cv2.VideoCapture(str(f))
                self.caps.append(cap)
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not cap.isOpened() or not math.isfinite(fps) or not 10 <= fps <= 240:
                    raise ValueError("İki kayıt da okunabilir ve en az 10 FPS olmalı.")
                self.fps.append(fps)
        except Exception:
            self.close()
            raise

    def read(self):
        t = self.tick / 10
        frames = []
        for i, cap in enumerate(self.caps):
            target = self.offset[i] + round(t * self.fps[i])
            while self.index[i] < target:
                if not cap.grab():
                    return None
                self.index[i] += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError("Kamera kaydının bir karesi çözülemedi.")
            frames.append(frame)
        self.tick += 1
        return t, frames, abs((self.index[0]-self.offset[0])/self.fps[0] -
                              (self.index[1]-self.offset[1])/self.fps[1])

    def close(self):
        for cap in self.caps:
            cap.release()
