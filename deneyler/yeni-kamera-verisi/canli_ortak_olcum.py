"""Replay labelled recordings through both live modes at the original speed.

Pair each recording across modes. Normal exposure and event intervals come from
the manifest. Snapshots and the user database are kept out of benchmarking.
"""
import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import torch

from canli_alarm_zamani import PacedCapture, sha


def replay(client, route, session, camera, case, mode):
    with session() as db:
        row = camera(name=case["id"], source="benchmark-recording")
        db.add(row)
        db.commit()
        camera_id = row.id

    capture = PacedCapture(case)
    onsets, processed = [], 0
    active, scored = False, False
    try:
        with patch.object(route, "_open_capture", return_value=capture):
            url = f"/ws/stream/{camera_id}?mode={mode}"
            with client.websocket_connect(url) as ws:
                while True:
                    message = ws.receive_json()
                    if "error" in message:
                        raise RuntimeError(message["error"])
                    received = time.perf_counter() - capture.start
                    if message["mode"] != mode:
                        raise RuntimeError(f"Expected {mode}, got {message['mode']}")
                    frame = message["result"]
                    emitted = message["alert"] is not None
                    alarm = frame["has_attacker"] if mode == "indoor" else emitted
                    if mode == "indoor" and emitted != (alarm and not active):
                        raise RuntimeError("R3D-18 alarm state and emitted warning disagree")
                    if alarm and not active:
                        onsets.append(received)
                    active = alarm
                    scored |= not frame["warming"]
                    frame_index = capture.sent_frames[processed]
                    processed += 1
                    if frame_index == case["stop"] - 1:
                        break
    finally:
        capture.release()
    if not scored:
        raise RuntimeError(f"Model never gave a score on {case['id']}")
    delays = []
    for start, stop in case["events_s"]:
        earliest = next((point - start for point in onsets if start <= point < stop), None)
        delays.append(earliest)
    return dict(id=case["id"], label=case["label"], sha256=case["sha256"], mode=mode,
                exposure_s=(case["stop"] - case["first"])/case["fps"],
                alarm_onsets_s=onsets, event_delays_s=delays, processed_frames=processed,
                processed_fps=(processed-1)/received)


def summary(rows):
    normal = [row for row in rows if not row["label"]]
    seconds = sum(row["exposure_s"] for row in normal)
    alarms = sum(len(row["alarm_onsets_s"]) for row in normal)
    delays = [value for row in rows for value in row["event_delays_s"]]
    hits = sorted(value for value in delays if value is not None)
    enough_for_quantile = len(hits) >= 20
    return dict(normal_seconds=seconds, normal_alarms=alarms,
                normal_alarms_per_hour=3600 * alarms/seconds if seconds else None,
                events=len(delays), detected_during_event=len(hits),
                median_first_alarm_delay_s=statistics.median(hits) if hits else None,
                p95_first_alarm_delay_s=statistics.quantiles(hits, n=20, method="inclusive")[-1]
                if enough_for_quantile else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("video_root", type=Path)
    parser.add_argument("--app-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    cases = []
    for row in manifest["records"]:
        path = args.video_root / row["relative_path"]
        if sha(path) != row["sha256"]:
            raise ValueError(f"Unexpected source contents: {path}")
        first, stop = row["source_span_frames"]
        cases.append(dict(path=path, id=row["id"], label=row["label"], sha256=row["sha256"],
                          fps=row["fps"], first=first, stop=stop, events_s=row["event_times_s"]))
    if not cases:
        raise ValueError("No recordings in manifest")

    with tempfile.TemporaryDirectory(prefix="shared-live-bench-") as workspace:
        temp = Path(workspace)
        os.environ.update(
            DATABASE_URL="sqlite:///" + (temp / "test.sqlite").as_posix(),
            STORAGE_DIR=str(temp / "storage"), UPLOAD_DIR=str(temp / "uploads"),
            SNAPSHOT_DIR=str(temp / "snapshots"), MODEL_DIR=str(args.model_dir.resolve()),
            SAVE_SNAPSHOTS="false",
        )
        sys.path.insert(0, str(args.app_root.resolve() / "backend"))
        from fastapi.testclient import TestClient
        from app.database import SessionLocal, engine
        from app.main import app
        from app.models import Camera
        from app.routers import stream
        from app.ml.pipeline import get_pipeline

        rows = {"standard": [], "indoor": []}
        outcome = dict(
            method="Actual WebSocket, 1x replay, event-start-to-first-alarm measured only during each annotated event.",
            manifest_sha256=sha(args.manifest), rows=rows,
            model_sha256={name: sha(args.model_dir / name) for name in ("best_model.pth", "ubi_r3d18.pt")},
        )
        try:
            with TestClient(app) as client:
                pipe = get_pipeline()
                if pipe.clip is None or not pipe.person_detector.provides_keypoints:
                    raise RuntimeError("The real standard pipeline must be available")
                for i, case in enumerate(cases):
                    order = ("standard", "indoor") if i % 2 == 0 else ("indoor", "standard")
                    results = [replay(client, stream, SessionLocal, Camera, case, mode) for mode in order]
                    for row in results:
                        rows[row["mode"]].append(row)
                    outcome["summary"] = {mode: summary(records) for mode, records in rows.items()}
                    pending = args.output.with_suffix(".tmp")
                    pending.write_text(json.dumps(outcome, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                    pending.replace(args.output)
                    print(case["id"], outcome["summary"], flush=True)
        finally:
            engine.dispose()


if __name__ == "__main__":
    main()
