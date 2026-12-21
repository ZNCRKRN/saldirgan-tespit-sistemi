"""Shared video decoding and score utilities for offline model comparisons."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
BASE_CUT = 0.82


def read(path):
    return json.loads(path.read_bytes())


def write(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def clips(path, intervals, length):
    """Decode only the requested pixels while preserving exact frame order."""
    indices = [np.rint(np.linspace(start, end-1, length)).astype(int).tolist() for start,end in intervals]
    positions = {i for group in indices for i in group}
    cap = cv2.VideoCapture(str(path))
    cursor = -1
    frames = {}
    try:
        for group in indices:
            frames = {i: frame for i,frame in frames.items() if i >= group[0]}
            while cursor < group[-1]:
                cursor += 1
                if not cap.grab():
                    raise ValueError(f"Could not read frame {cursor}: {path}")
                if cursor in positions:
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise ValueError(f"Could not decode frame {cursor}: {path}")
                    frames[cursor] = frame
            yield [frames[i] for i in group]
    finally:
        cap.release()


def sigmoid(z):
    return float(1 / (1 + np.exp(-np.clip(z, -40, 40))))


def logit(p):
    p = np.clip(p, 1e-6, 1-1e-6)
    return np.log(p / (1-p))


def known_sources(project):
    work = project / "work"
    repo = project / "kumulatif-ogrenme"
    vio_root = work / "veri/vioperu-50"
    old = read(repo / "ml/veri/vioperu_50_test.json")
    vio = [(vio_root/r["path"],r) for r in old["records"]]
    caviar_root = work / "nov24/caviar_holdout"
    caviar = [(caviar_root/(name+".mpg"),dict(path=name+".mpg",label=int(name.startswith("Fight_"))))
              for name in read(caviar_root/"sources.json")]
    manifest = repo / "ml/veri/egitim_ayrimi_v1.jsonl"
    index = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    sources = {}
    for name in ("AIRTLab", "SCFD"):
        sources[name] = [(work/r["path"],dict(r,sha256=r["sha"]))
                         for r in index if r["source"]==name and r["split"]=="dogrulama"]
    return dict(VioPeru=vio,CAVIAR_Grenoble=caviar,**sources)
