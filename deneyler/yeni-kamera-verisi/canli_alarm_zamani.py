"""Replay annotated videos once through the actual local WebSocket camera route."""

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import torch

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def cases():
    for item in read("ucf-kamera-envanteri.json")["records"]:
        if item["exact_overlap"] or item["visual_overlap_candidates"]:
            raise ValueError(f"Overlapping test source: {item['path']}")
        (start, end), = item["truth"]
        fps = item["fps"]
        yield {
            "path": HERE / "ucf-fighting" / item["path"],
            "sha256": item["sha256"],
            "fps": fps,
            "first": max(0, start - round(15 * fps)),
            "stop": min(item["frames"], end + round(10 * fps)),
            "truth": (start, end),
        }

    for item in read("meva-zor-normal-manifest.json")["downloaded"]:
        path = HERE / "meva-zor-normal" / item["path"]
        cap = cv2.VideoCapture(str(path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
        finally:
            cap.release()
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid FPS: {path}")
        event = min(item["events"], key=lambda tag: tag["start_frame"])
        first = max(0, event["start_frame"] - round(15 * fps))
        yield {
            "path": path,
            "sha256": item["sha256"],
            "fps": fps,
            "first": first,
            "stop": first + round(30 * fps),
            "truth": None,
        }


class PacedCapture:
    """Emulate a camera with a one-frame buffer at the source's native FPS."""

    def __init__(self, case):
        self.case = case
        self.cap = cv2.VideoCapture(str(case["path"]))
        self.start = None
        self.index = case["first"] - 1
        self.sent_frames = []
        if not self.cap.isOpened() or not self.cap.set(cv2.CAP_PROP_POS_FRAMES, case["first"]):
            self.cap.release()
            raise ValueError(f"Cannot seek to first frame: {case['path']}")
        if abs(self.cap.get(cv2.CAP_PROP_FPS) - case["fps"]) > 0.001:
            self.cap.release()
            raise ValueError(f"Unexpected FPS: {case['path']}")

    def isOpened(self):
        return self.cap.isOpened()

    def read(self):
        first, stop, fps = (self.case[key] for key in ("first", "stop", "fps"))
        if self.index == stop - 1:
            # The route usually loops files. Leave the capture idle after the
            # final frame until the client closes this one-pass measurement.
            return False, None
        if self.start is None:
            self.start = time.perf_counter()
        due = self.start + (self.index + 1 - first) / fps
        remaining = due - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        current = first + int((time.perf_counter() - self.start) * fps)
        target = min(stop - 1, max(self.index + 1, current))
        while self.index < target:
            if not self.cap.grab():
                raise ValueError(f"Unexpected EOF at frame {self.index + 1}")
            self.index += 1
        ok, frame = self.cap.retrieve()
        if not ok:
            raise ValueError(f"Cannot decode frame {self.index}")
        self.sent_frames.append(self.index)
        return True, frame

    def set(self, prop, value):
        # The benchmark stops on the last emitted frame.
        return False

    def release(self):
        self.cap.release()


def summarize(case, observations):
    fps, first, stop = (case[key] for key in ("fps", "first", "stop"))
    truth = case["truth"]
    event = [(idx - first) / fps for idx in truth] if truth else None
    duration = (stop - first) / fps
    active = False
    onsets = []
    for row in observations:
        if row["alert"] and not active:
            onsets.append(row["received_s"])
        active = row["alert"]
    before, timely, after = [], [], []
    active_at_start = False
    if event:
        start, end = event
        before = [stamp for stamp in onsets if stamp < start]
        timely = [stamp for stamp in onsets if start <= stamp < end]
        after = [stamp for stamp in onsets if stamp >= end]
        active_at_start = next(
            (row["alert"] for row in reversed(observations) if row["received_s"] < start),
            False,
        )
    return {
        "source": case["path"].name,
        "source_sha256": case["sha256"],
        "fps": fps,
        "replay_source_frames": [first, stop],
        "replay_seconds": duration,
        "event_replay_seconds": event,
        "event_source_frames": truth,
        "frames_processed": len(observations),
        "capture_to_receive_median_seconds": statistics.median(
            row["received_s"] - (row["source_frame"] - first) / fps for row in observations
        ),
        "alarm_onsets_seconds": onsets,
        "emitted_alert_messages": sum(row["alert"] for row in observations),
        "alarm_active_at_event_start": active_at_start,
        "early_alarm_onsets": len(before),
        "timely_alarm_onsets": len(timely),
        "post_event_alarm_onsets": len(after),
        "timely_delay_seconds": timely[0] - event[0] if timely else None,
        "within_2s": bool(timely and timely[0] - event[0] <= 2),
        "within_5s": bool(timely and timely[0] - event[0] <= 5),
        "observations": observations,
    }


def run(client, case, stream, session_maker, camera_model):
    with session_maker() as db:
        camera = camera_model(
            name=case["path"].name, location="benchmark", source=str(case["path"]), zone=""
        )
        db.add(camera)
        db.commit()
        camera_id = camera.id
    captured = PacedCapture(case)
    observations = []
    try:
        with patch.object(stream, "_open_capture", return_value=captured):
            with client.websocket_connect(f"/ws/stream/{camera_id}") as ws:
                while True:
                    message = ws.receive_json()
                    received = time.perf_counter()
                    if "error" in message:
                        raise RuntimeError(message["error"])
                    # The route sends one message per successful capture, in order.
                    index = captured.sent_frames[len(observations)]
                    observations.append({
                        "source_frame": index,
                        "received_s": received - captured.start,
                        "alert": message["alert"] is not None,
                    })
                    if index == case["stop"] - 1:
                        break
    finally:
        captured.release()
    return summarize(case, observations)


def aggregate(rows):
    positives = [row for row in rows if row["event_replay_seconds"]]
    normals = [row for row in rows if not row["event_replay_seconds"]]
    delays = [row["timely_delay_seconds"] for row in positives if row["timely_delay_seconds"] is not None]
    return {
        "events": len(positives),
        "events_with_timely_alarm": len(delays),
        "events_with_alarm_within_2s": sum(row["within_2s"] for row in positives),
        "events_with_alarm_within_5s": sum(row["within_5s"] for row in positives),
        "timely_alarm_median_delay_seconds": statistics.median(delays) if delays else None,
        "positive_clips_with_early_alarm": sum(bool(row["early_alarm_onsets"]) for row in positives),
        "positive_clips_with_post_event_alarm": sum(bool(row["post_event_alarm_onsets"]) for row in positives),
        "normals": len(normals),
        "normal_seconds": sum(row["replay_seconds"] for row in normals),
        "normals_with_false_alarm": sum(bool(row["alarm_onsets_seconds"]) for row in normals),
        "normal_false_alarm_onsets": sum(len(row["alarm_onsets_seconds"]) for row in normals),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    parser.add_argument("--output", type=Path, default=HERE / "canli-alarm-zamani-sonuclari.json")
    parser.add_argument("--smoke", action="store_true", help="Run the shortest labeled replay only.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    sources = list(cases())
    if args.smoke:
        sources = sources[1:2]
    for case in sources:
        if sha(case["path"]) != case["sha256"]:
            raise ValueError(f"Source hash changed: {case['path']}")
    rows = []
    with tempfile.TemporaryDirectory(prefix="canli-alarm-") as temp:
        root = Path(temp)
        os.environ.update({
            "DATABASE_URL": "sqlite:///" + (root / "test.sqlite").as_posix(),
            "STORAGE_DIR": str(root / "storage"),
            "UPLOAD_DIR": str(root / "uploads"),
            "SNAPSHOT_DIR": str(root / "snapshots"),
            "SAVE_SNAPSHOTS": "false",
        })
        sys.path.insert(0, str(args.repo.resolve() / "backend"))
        from fastapi.testclient import TestClient
        from app.config import settings
        from app.database import SessionLocal, engine
        from app.main import app
        from app.ml.pipeline import get_pipeline
        from app.models import Camera
        from app.routers import stream

        try:
            with TestClient(app) as client:
                pipe = get_pipeline()
                if pipe.clip is None or not pipe.person_detector.provides_keypoints:
                    raise RuntimeError("Real classifier or pose estimator unavailable.")
                result = {
                    "method": "Single-camera 1x replay, newest native source frame, actual local WebSocket alert receipt. An alarm starts on a transition from no alert to alert. Timely if a new alarm begins during the annotated event.",
                    "scope": "In-process client, snapshots disabled, no physical camera or browser.",
                    "model": pipe.clip.name,
                    "weights_sha256": sha(settings.model_dir / "best_model.pth"),
                    "target_fps": settings.target_fps,
                    "snapshot_saved": settings.save_snapshots,
                    "clip_model_frames": pipe.clip.num_frames,
                    "clip_frame_stride": settings.clip_frame_stride,
                    "clip_stride": settings.clip_stride,
                    "clip_consecutive": settings.clip_consecutive,
                    "threat_threshold": settings.threat_threshold,
                    "runs": rows,
                }
                for case in sources:
                    row = run(client, case, stream, SessionLocal, Camera)
                    rows.append(row)
                    print(case["path"].name, row["frames_processed"], row["alarm_onsets_seconds"], flush=True)
                    result["summary"] = aggregate(rows)
                    result["complete"] = len(rows) == len(sources)
                    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        finally:
            engine.dispose()
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
