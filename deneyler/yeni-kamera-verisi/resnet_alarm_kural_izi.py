"""Re-score frames from the measured WebSocket runs to audit legacy alarm rules."""

import json
import os
import sys
import tempfile
from collections import deque
from pathlib import Path

import cv2
import torch

from canli_alarm_zamani import HERE, aggregate, cases, sha, summarize


def trace(case, live, classifier, pipeline, settings):
    count = classifier.num_frames * settings.clip_frame_stride
    buffer = deque(maxlen=count)
    cap = cv2.VideoCapture(str(case["path"]))
    source_index = case["first"] - 1
    before = []
    try:
        if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, case["first"]):
            raise ValueError(f"Cannot seek: {case['path']}")
        for counter, sample in enumerate(live["observations"], 1):
            target = sample["source_frame"]
            while source_index < target:
                if not cap.grab():
                    raise ValueError(f"Missing source frame {target}: {case['path']}")
                source_index += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode source frame {target}: {case['path']}")
            enhanced = pipeline.enhance_frame(frame)
            buffer.append((cv2.resize(enhanced, (classifier.img_size, classifier.img_size)),
                           cv2.resize(enhanced, (64, 64))))
            if len(buffer) < count or (before and counter % settings.clip_stride):
                continue
            color, motion = zip(*list(buffer)[::settings.clip_frame_stride])
            raw = classifier.infer(color)
            energy = pipeline._motion_energy(motion)
            adjusted = raw * min(1.0, energy / settings.motion_floor) ** 2
            before.append(dict(sample, frame_counter=counter, raw=raw, energy=energy, adjusted=adjusted))
    finally:
        cap.release()
    return before


def outcomes(case, live, rows, settings):
    variants = {
        "raw": ("raw", 1),
        "motion": ("adjusted", 1),
        "persistence": ("raw", settings.clip_consecutive),
        "motion_and_persistence": ("adjusted", settings.clip_consecutive),
    }
    full = {"actual": live}
    thresholds = {}
    for key, (field, count) in variants.items():
        recent = deque(maxlen=count)
        decision = False
        stamps = []
        updates = iter(rows)
        update = next(updates, None)
        for counter, sample in enumerate(live["observations"], 1):
            if update is not None and update["frame_counter"] == counter:
                recent.append(update[field])
                decision = len(recent) == count and min(recent) >= settings.threat_threshold
                update = next(updates, None)
            stamps.append(dict(sample, alert=decision))
        thresholds[key] = [sample["alert"] for sample in stamps]
        full[key] = summarize(case, stamps)
    differences = {
        "production_alert_frames_missing_from_motion_and_persistence": sum(
            sample["alert"] and not expected
            for sample, expected in zip(live["observations"], thresholds["motion_and_persistence"], strict=True)
        ),
        "frames_passing_motion_and_persistence_without_emitted_alert": sum(
            expected and not sample["alert"]
            for sample, expected in zip(live["observations"], thresholds["motion_and_persistence"], strict=True)
        ),
    }
    return full, differences


def main():
    project = HERE.parents[1]
    model = project / "backend/models/best_model.pth"
    input_path = HERE / "canli-alarm-zamani-sonuclari.json"
    original = json.loads(input_path.read_bytes())
    if not original["complete"] or sha(model) != original["weights_sha256"]:
        raise ValueError("The WebSocket record or trained weights differ.")
    sys.path.insert(0, str(project / "backend"))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(prefix="resnet-kural-") as temporary:
        for key in ("STORAGE_DIR", "UPLOAD_DIR", "SNAPSHOT_DIR"):
            os.environ[key] = str(Path(temporary) / key)
        from app.config import settings
        from app.ml.pipeline import DetectionPipeline
        from app.ml.violence_classifier import ViolenceClipClassifier

        clip = ViolenceClipClassifier(model)
        for field in ("threat_threshold", "clip_frame_stride", "clip_stride", "clip_consecutive"):
            if getattr(settings, field) != original[field]:
                raise ValueError(f"Changed settings: {field}")
        if not settings.motion_gate or not settings.low_light_enhance:
            raise ValueError("Expected the settings used for the live test.")
        by_variant = {}
        recordings = []
        for case, live in zip(cases(), original["runs"], strict=True):
            if case["path"].name != live["source"] or sha(case["path"]) != live["source_sha256"]:
                raise ValueError(f"Changed source: {case['path']}")
            rows = trace(case, live, clip, DetectionPipeline, settings)
            full, differences = outcomes(case, live, rows, settings)
            for key, row in full.items():
                by_variant.setdefault(key, []).append(row)
            recordings.append({
                "source": live["source"], "labelled_event": live["event_replay_seconds"],
                "trace": rows, "comparison": differences,
                "routes": {key: {k: v for k, v in row.items() if k != "observations"}
                           for key, row in full.items()},
            })
            print(live["source"], len(rows), differences, flush=True)
        result = {
            "method": "Reconstruct legacy model scores on the exact source frames consumed by the 1x WebSocket run. All rule variants reuse measured frame receipt times; their own timings are not measured.",
            "input_sha256": sha(input_path),
            "checkpoint_sha256": original["weights_sha256"],
            "summary": {key: aggregate(rows) for key, rows in by_variant.items()},
            "records": recordings,
        }
        (HERE / "resnet-alarm-kural-izi.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
