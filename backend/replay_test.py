"""Run a labelled playlist through the actual rehearsal WebSocket on loopback."""
import argparse
import csv
import hashlib
import json
import math
import os
import socket
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import cv2
import uvicorn
from websockets.sync.client import connect

from app.replay_metrics import measure, summarize
from app.replay_report import render


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def playlist(path):
    seen, ids, items = set(), set(), []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter=";"):
            name = row["file"]
            if "/" in name or "\\" in name or ":" in name:
                raise ValueError("Videolar listeyle aynı klasörde bulunmalı")
            video = (path.parent / name).resolve(strict=True)
            if video.parent != path.parent.resolve() or video.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
                raise ValueError("Geçersiz video yolu")
            checksum = digest(video)
            if row.get("sha256") and row["sha256"] != checksum:
                raise ValueError("Video içeriği değişti: " + name)
            if not row["id"] or row["id"] in ids or checksum in seen:
                raise ValueError("Eksik kimlik veya tekrarlı kayıt: " + name)
            ids.add(row["id"])
            seen.add(checksum)
            label = int(row["label"])
            prev = int(row.get("previous") or 0)
            if label not in (0, 1) or prev not in (0, 1):
                raise ValueError("label ve previous alanları 0 veya 1 olmalı")
            cap = cv2.VideoCapture(str(video))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if not math.isfinite(fps) or fps <= 0 or frames < 2:
                    raise ValueError("Video okunamadı: " + name)
            finally:
                cap.release()
            duration = frames / fps
            start = float(row["start_s"]) if row.get("start_s") else None
            end = float(row["end_s"]) if row.get("end_s") else None
            if start is not None or end is not None:
                if not label or start is None or end is None or not 0 <= start < end <= duration + 1e-6:
                    raise ValueError("Olay sınırları geçersiz: " + name)
            items.append(dict(id=row["id"], file=name, sha256=checksum, label=label,
                              category=row["category"], group=row.get("group") or row["id"],
                              previous=prev, start_s=start, end_s=end, duration_s=duration,
                              source_frames=frames, source_fps=fps))
    if not items:
        raise ValueError("Liste boş")
    return items


@contextmanager
def local_backend(tmp, folder, items):
    # This CLI runs in a dedicated process. Set paths before importing settings.
    os.environ.update(DATABASE_URL="sqlite:///" + (tmp / "replay.db").as_posix(),
                      STORAGE_DIR=str(tmp), UPLOAD_DIR=str(tmp / "uploads"),
                      SNAPSHOT_DIR=str(tmp / "snapshots"), SAVE_SNAPSHOTS="false")
    from app.database import SessionLocal, engine, Base
    from app.main import app
    from app.models import Camera
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        for i, item in enumerate(items, 1):
            db.add(Camera(id=i, name=item["id"], source=str(folder / item["file"])))
        db.commit()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 120
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("Yerel test sunucusu açılamadı")
                time.sleep(.1)
            yield f"ws://127.0.0.1:{port}/ws/live-test/"
        finally:
            server.should_exit = True
            thread.join(10)
            engine.dispose()


def replay(url, row, regional=False):
    from websockets.exceptions import ConnectionClosedOK

    samples = []
    if regional:
        url += "?regional=true"
    with connect(url, max_size=12 << 20, close_timeout=3) as ws:
        while True:
            try:
                raw = ws.recv(timeout=60 if not samples else 12)
            except ConnectionClosedOK:
                break
            now = time.monotonic()
            msg = json.loads(raw)
            if msg.get("error"):
                raise ValueError(msg["error"])
            meta, result = msg["test"], msg["result"]
            if meta["source_kind"] != "replay" or msg["mode"] != "indoor" or msg["alert"] is not None:
                raise ValueError("Beklenmeyen kaynak veya akış")
            if meta.get("regional", False) != regional:
                raise ValueError("Bölgesel test ayarı sunucuyla eşleşmedi")
            if not samples:
                origin = now
            elif meta["source_time_s"] <= samples[-1]["time"]:
                raise ValueError("Kaynak zamanı sıralı değil")
            samples.append(dict(time=meta["source_time_s"], received=now-origin,
                                frame=meta["source_frame"], warming=result["warming"],
                                score=result["scene_threat"], alarm=result["has_attacker"],
                                host=meta["host"]))
            if regional:
                samples[-1].update(views=meta["views"], full_alarm=meta["full_alarm"])
    scores = measure(samples, row["duration_s"], row["start_s"], row["end_s"])
    outcome = ("TP" if scores["alarm"] else "FN") if row["label"] else ("FP" if scores["alarm"] else "TN")
    if regional:
        scores["full_alarm"] = any(s["full_alarm"] for s in samples)
        scores["full_peak"] = max(s["views"].get("full", 0) for s in samples)
    return dict(row, regional=regional, **scores, outcome=outcome, samples=samples, threshold=msg["threshold"],
                target_fps=meta["target_fps"], windows=meta["consecutive_windows"])


def report(records, total, metadata):
    fresh = [r for r in records if not r["previous"]]
    control = [r for r in records if r["previous"]]
    return dict(version=1, protocol=metadata, planned=total, processed=len(records),
                primary=summarize(fresh), control=summarize(control),
                categories={c: summarize([r for r in fresh if r["category"] == c])
                            for c in sorted({r["category"] for r in fresh})}, records=records)


def save(folder, data):
    pending = folder / "sonuc.tmp"
    pending.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf8")
    pending.replace(folder / "sonuc.json")
    (folder / "rapor.html").write_text(render(data), encoding="utf8")
    fields = "id file category group previous label outcome duration_s frames fps peak start_s end_s delay_s early event_overlap max_gap_s regional full_alarm full_peak error".split()
    with (folder / "sonuc.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fields, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        for row in data["records"]:
            writer.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v
                             for k, v in row.items() if k in fields})


def run(path, regional=False):
    path = path.resolve(strict=True)
    items = playlist(path)
    folder = path.parent / datetime.now().strftime("test-%Y%m%d-%H%M%S-%f")
    folder.mkdir()
    records = []
    print(f"{len(items)} video | {sum(r['duration_s'] for r in items):.1f} saniye | {folder}", flush=True)
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(prefix="r3d-replay-") as tmp:
        with local_backend(Path(tmp), path.parent, items) as base:
            from app.config import settings
            metadata = dict(model="R3D-18", regional=regional, weights_sha256=digest(settings.model_dir / "ubi_r3d18.pt"),
                            playlist_sha256=digest(path), speed=1, timing="source_time_seconds",
                            rule="any alarm per clip; first new alarm within labelled event for latency")
            for i, row in enumerate(items, 1):
                try:
                    result = replay(base + str(i), row, regional)
                except Exception as exc:
                    result = dict(row, outcome="INVALID", error=str(exc) or type(exc).__name__)
                records.append(result)
                save(folder, report(records, len(items), metadata))
                print(f"{i}/{len(items)} {row['id']} {result['outcome']} {result.get('fps', '—')} FPS "
                      f"{result.get('error', '')}", flush=True)
    data = report(records, len(items), metadata)
    print("Rapor:", folder / "rapor.html")
    print("Ana test", data["primary"])
    print("Kontrol", data["control"])
    if any(r.get("error") for r in records):
        raise SystemExit("Eksik ölçümler var. INVALID satırlarını kontrol edin.")
    return folder / "rapor.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("liste", type=Path)
    parser.add_argument("--open", action="store_true", help="İşlem bitince raporu tarayıcıda göster")
    parser.add_argument("--regional", action="store_true", help="Tam görüntü ve üç bölgeden en az ikisini doğrula")
    args = parser.parse_args()
    result = run(args.liste, args.regional)
    if args.open:
        import webbrowser
        webbrowser.open(result.as_uri())
