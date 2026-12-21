"""Run the deployed application classifier and its decision gates on net-50.

This is a fixed-cohort, exploratory evaluation. It does not choose thresholds.
The four system rows reuse the same decoded windows, model scores, motion values,
and person detections so only the named decision gates vary.
"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from app.config import settings  # noqa: E402
from app.ml.pipeline import DetectionPipeline  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def metrics(records: list[dict], key: str) -> dict:
    c = Counter()
    for r in records:
        predicted = r.get("decisions", {}).get(key, r.get(key))
        c[{(1, True): "tp", (1, False): "fn", (0, True): "fp", (0, False): "tn"}[
            (r["label"], predicted)]] += 1
    tp, tn, fp, fn = (c[x] for x in ("tp", "tn", "fp", "fn"))
    n = tp + tn + fp + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": (tp + tn) / n,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def main() -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    manifest_path = HERE / "net-50-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if len(manifest["records"]) != 50:
        raise ValueError("Expected exactly 50 fixed manifest records")
    if len({r["source_sha256"] for r in manifest["records"]}) != 50:
        raise ValueError("Manifest contains repeated source recordings")

    pipe = DetectionPipeline()
    if pipe.clip is None:
        raise RuntimeError("The application's trained ResNet50-BiLSTM model did not load")
    if not getattr(pipe.person_detector, "provides_keypoints", False):
        raise RuntimeError("The real Keypoint R-CNN detector did not load; do not substitute HOG")
    device = pipe.clip.device.type

    # Warm up both networks outside the measured cohort.
    warm = np.zeros((360, 640, 3), dtype=np.uint8)
    pipe.clip.infer([warm] * pipe.clip.num_frames)
    pipe.person_detector.detect(warm)
    sync()

    rows: list[dict] = []
    stage = {k: [] for k in ("decode_seconds", "classifier_seconds", "person_seconds", "motion_seconds")}
    total_start = time.perf_counter()
    for idx, item in enumerate(manifest["records"], 1):
        path = HERE / item["path"]
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Clip hash mismatch: {item['id']}")
        t0 = time.perf_counter()
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {item['id']}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, round(fps / 4))
        frames = []
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                frames.append(pipe.enhance_frame(frame))
            frame_idx += 1
        cap.release()
        stage["decode_seconds"].append(time.perf_counter() - t0)
        if not frames:
            raise RuntimeError(f"No frames decoded for {item['id']}")

        n = pipe.clip.num_frames
        if len(frames) <= n:
            windows = [frames]
        else:
            count = min(12, max(1, len(frames) // n))
            starts = np.linspace(0, len(frames) - n, count, dtype=int)
            windows = [frames[s:s + n] for s in starts]

        evidence = []
        for w in windows:
            sync(); t = time.perf_counter(); raw = pipe.clip.infer(w); sync()
            stage["classifier_seconds"].append(time.perf_counter() - t)
            mid = w[len(w) // 2]
            sync(); t = time.perf_counter(); persons = pipe.person_detector.detect(mid); sync()
            stage["person_seconds"].append(time.perf_counter() - t)
            sync(); t = time.perf_counter(); motion = pipe._motion_energy(w); sync()
            stage["motion_seconds"].append(time.perf_counter() - t)
            evidence.append({"raw": raw, "motion": motion, "person_count": len(persons)})

        raw_peak = max(x["raw"] for x in evidence)
        decisions = {
            "raw_model_0_50": raw_peak >= 0.50,
        }
        variants = {
            "full_system": (True, True),
            "without_motion_gate": (False, True),
            "without_person_rules": (True, False),
            "without_both_gates": (False, False),
        }
        maxima = {}
        for name, (use_motion, use_person) in variants.items():
            best = 0.0
            alarm = False
            for e in evidence:
                score = e["raw"]
                if use_motion and score < settings.threat_threshold and e["motion"] < settings.motion_floor:
                    score *= (e["motion"] / max(0.1, settings.motion_floor)) ** 2
                if use_person and score >= settings.threat_threshold and e["person_count"] < settings.min_persons_for_alarm:
                    score = min(score, settings.threat_threshold * 0.99)
                best = max(best, score)
                if score >= settings.threat_threshold:
                    alarm = True
            maxima[name] = round(best, 6)
            decisions[name] = alarm
        rows.append({
            "id": item["id"], "source": item["source"], "label": int(item["label"]),
            "sha256": item["sha256"], "raw_peak": round(raw_peak, 6),
            "max_motion": round(max(x["motion"] for x in evidence), 4),
            "min_person_count": min(x["person_count"] for x in evidence),
            "max_person_count": max(x["person_count"] for x in evidence),
            "windows": len(evidence), "system_scores": maxima, "decisions": decisions,
        })
        if idx % 10 == 0:
            print(f"{idx}/50", flush=True)

    sync()
    elapsed = time.perf_counter() - total_start
    keys = ["raw_model_0_50", "full_system", "without_motion_gate", "without_person_rules", "without_both_gates"]
    output = {
        "scope": "Exploratory fixed-cohort evaluation of the application's deployed ResNet50-BiLSTM classifier and Keypoint R-CNN decision gates. No thresholds were selected on this cohort.",
        "manifest_sha256": sha256(manifest_path),
        "records": len(rows),
        "classes": dict(Counter(str(r["label"]) for r in rows)),
        "model": pipe.clip.name,
        "person_detector": pipe.person_detector.name,
        "device": device,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "frames_per_window": pipe.clip.num_frames,
        "input_size": pipe.clip.img_size,
        "sample_rate": "approximately 4 decoded frames per second; same fixed windows for each ablation",
        "thresholds": {"raw_model": 0.50, "system": settings.threat_threshold, "motion_floor": settings.motion_floor, "min_persons": settings.min_persons_for_alarm},
        "metrics": {key: metrics(rows, key) for key in keys},
        "stage_seconds": {k: {"median": statistics.median(v), "p95": float(np.percentile(v, 95)), "mean": statistics.mean(v)} for k, v in stage.items()},
        "total_test_seconds_excluding_warmup": round(elapsed, 3),
        "notes": ["The 50-clip manifest includes staged recordings and some recordings used in earlier benchmarks.", "Clip-level file analysis is not a WebSocket or operator-display latency measurement.", "Ablations hold decoded windows, raw scores, motion measurements, and person detections fixed; only the named decision gate is toggled."],
        "per_clip": rows,
    }
    out = HERE / "uygulama-50-ablasyon-sonuclari.json"
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"metrics": output["metrics"], "stage_seconds": output["stage_seconds"], "total_test_seconds": output["total_test_seconds_excluding_warmup"], "device": device}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
