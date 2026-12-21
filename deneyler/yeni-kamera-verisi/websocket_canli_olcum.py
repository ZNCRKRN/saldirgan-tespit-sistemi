"""Measure emitted frames through the application's real local WebSocket route.

Uses a temporary SQLite database and the fixed-cohort clips as camera sources.
This is a local one-camera-at-a-time integration measurement, not a browser,
physical-camera, or multi-camera field benchmark.
"""
from __future__ import annotations

import json
import os
import statistics
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEMP = tempfile.TemporaryDirectory(prefix="ws-olcum-")
TMP = Path(TEMP.name)
os.environ["DATABASE_URL"] = "sqlite:///" + (TMP / "test.sqlite").as_posix()
os.environ["STORAGE_DIR"] = str(TMP / "storage")
os.environ["UPLOAD_DIR"] = str(TMP / "uploads")
os.environ["SNAPSHOT_DIR"] = str(TMP / "snapshots")
os.environ["SAVE_SNAPSHOTS"] = "false"

import torch  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

sys_path = str(ROOT / "backend")
import sys  # noqa: E402
sys.path.insert(0, sys_path)

from app.database import SessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Camera  # noqa: E402


def summarize(client: TestClient, path: Path, label: str, count: int = 96) -> dict:
    db = SessionLocal()
    camera = Camera(name=f"Benchmark {label}", location="local test", source=str(path), zone="")
    db.add(camera)
    db.commit()
    camera_id = camera.id
    db.close()
    stamps = []
    first_alarm = None
    persons = []
    scores = []
    errors = []
    start = time.perf_counter()
    with client.websocket_connect(f"/ws/stream/{camera_id}") as ws:
        for _ in range(count):
            msg = ws.receive_json()
            stamps.append(time.perf_counter())
            if "error" in msg:
                errors.append(msg["error"])
                continue
            result = msg["result"]
            persons.append(result.get("person_count", 0))
            scores.append(result.get("scene_threat", 0.0))
            if msg.get("alert") and first_alarm is None:
                first_alarm = stamps[-1] - start
    elapsed = time.perf_counter() - start
    intervals = [b - a for a, b in zip(stamps, stamps[1:])]
    warmed = intervals[48:] if len(intervals) > 60 else intervals
    return {
        "source": path.name,
        "label": label,
        "messages": len(stamps),
        "elapsed_seconds": round(elapsed, 3),
        "observed_fps": round(len(stamps) / elapsed, 3),
        "message_interval_median_ms": round(statistics.median(intervals) * 1000, 2) if intervals else None,
        "message_interval_p95_ms": round(sorted(intervals)[int(0.95 * (len(intervals) - 1))] * 1000, 2) if intervals else None,
        "after_warmup_median_ms": round(statistics.median(warmed) * 1000, 2) if warmed else None,
        "first_alert_seconds_from_connect": round(first_alarm, 3) if first_alarm is not None else None,
        "mean_reported_person_count": round(statistics.mean(persons), 2) if persons else None,
        "mean_scene_score": round(statistics.mean(scores), 4) if scores else None,
        "errors": errors,
    }


def main() -> None:
    torch.set_num_threads(2)
    records = json.loads((HERE / "net-50-manifest.json").read_text(encoding="utf-8"))["records"]
    by_id = {x["id"]: x for x in records}
    runs = []
    with TestClient(app) as client:
        for ident in ("K02", "N01"):
            item = by_id[ident]
            runs.append(summarize(client, HERE / item["path"], "violence" if item["label"] else "normal"))
    engine.dispose()
    out = {
        "scope": "Local in-process TestClient WebSocket benchmark; one stream at a time; prerecorded 50-clip cohort as source; snapshots disabled; no browser, physical camera, or network hop.",
        "device": "CUDA" if torch.cuda.is_available() else "CPU",
        "target_fps": 12,
        "runs": runs,
    }
    (HERE / "websocket-canli-olcum-sonuclari.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    TEMP.cleanup()


if __name__ == "__main__":
    main()
