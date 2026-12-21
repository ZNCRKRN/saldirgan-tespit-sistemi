"""Isolated two-camera rehearsal. No snapshots or incident writes."""
import asyncio
from collections import deque
import logging
import threading
import time
from urllib.parse import urlparse

import cv2
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..config import settings
from ..database import SessionLocal
from ..models import Camera
from ..paired_video import Replay, catalog
from .stream import _encode_jpeg, _open_capture, INDOOR_WEIGHTS

router = APIRouter(tags=["multiview"])


def live_sources(a, b):
    with SessionLocal() as db:
        cams = [db.get(Camera, k) for k in (a, b)]
        if a == b or any(not c or not c.is_active for c in cams):
            raise ValueError("İki farklı etkin kamera seçin.")
        sources = [c.source.strip() for c in cams]
        zones = [(c.zone or "").strip().casefold() for c in cams]
        if not zones[0] or zones[0] != zones[1]:
            raise ValueError("İki kameraya aynı bölge adını verin.")
        if any(not (s.isdecimal() or urlparse(s).scheme in ("rtsp", "rtsps", "http", "https"))
               for s in sources):
            raise ValueError("Canlı test için iki fiziksel kamera veya ağ akışı seçin.")
        if len({str(int(s)) if s.isdecimal() else s for s in sources}) != 2:
            raise ValueError("İki farklı görüntü kaynağı gerekli.")
        return sources


class LivePair:
    """Read continuously, so slow inference cannot build an unbounded frame queue."""
    def __init__(self, sources):
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.latest = [None, None]
        self.used = [0, 0]
        self.start = None
        # Keep sampling during inference. Never let slow clients accumulate video.
        self.pending = deque(maxlen=4)
        self.ready = threading.Condition()
        self.threads = [threading.Thread(target=self._reader, args=(i, s), daemon=True)
                        for i, s in enumerate(sources)]
        self.threads.append(threading.Thread(target=self._sample, daemon=True))
        for th in self.threads:
            th.start()

    def _reader(self, i, source):
        cap = None
        try:
            cap = (_open_capture(source) if source.isdecimal() else
                   cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
                       cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000]))
            while cap.isOpened() and not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                with self.lock:
                    self.latest[i] = (time.monotonic(), frame)
        except Exception:
            logging.warning("Çoklu kamera %d okunamadı.", i+1)
        finally:
            self.stop.set()
            if cap is not None:
                cap.release()

    def _sample(self):
        due = time.monotonic()
        while not self.stop.is_set():
            if self.stop.wait(max(0., due - time.monotonic())):
                break
            with self.lock:
                pair = self.latest.copy()
            if all(p and p[0] > u for p, u in zip(pair, self.used)):
                times = [p[0] for p in pair]
                gap = abs(times[0] - times[1])
                if gap <= .20 and time.monotonic()-min(times) <= .40:
                    self.used = times
                    self.start = self.start or max(times)
                    sample = (max(times)-self.start, [p[1] for p in pair], gap)
                    with self.ready:
                        self.pending.append((min(times), sample))
                        self.ready.notify()
                    # Do not burst if the stream stalled.
                    due = max(due + .1, time.monotonic() + .08)
                    continue
            self.stop.wait(.005)
        with self.ready:
            self.ready.notify_all()

    def read(self):
        deadline = time.monotonic() + (10 if self.start is None else 2)
        with self.ready:
            while not self.stop.is_set():
                while self.pending:
                    oldest, sample = self.pending.popleft()
                    if time.monotonic() - oldest <= .40:
                        return sample
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.ready.wait(remaining)
        raise ValueError("Kameralardan güncel bir çift alınamadı. Kaynakları ve gecikmeyi kontrol edin.")

    def close(self):
        self.stop.set()
        for th in self.threads:
            th.join(.5)


def preview(frame):
    h, w = frame.shape[:2]
    if w > 640:
        frame = cv2.resize(frame, (640, max(1, round(h*640/w))), interpolation=cv2.INTER_AREA)
    return _encode_jpeg(frame)


@router.get("/api/multiview")
def recordings():
    return [dict(id=k, title=v["title"], split=v.get("split", "pilot")) for k, v in catalog().items()]


@router.websocket("/ws/multiview")
async def multiview(ws: WebSocket, clip: str = "", a: int = 0, b: int = 0):
    await ws.accept()
    reader = None
    try:
        if clip:
            spec = catalog().get(clip)
            if not spec:
                raise ValueError("Kayıt çifti bulunamadı.")
        else:
            sources = await asyncio.to_thread(live_sources, a, b)
        from ..ml.window_bank import active_scorer
        path = settings.model_dir / INDOOR_WEIGHTS
        if not path.is_file():
            raise ValueError("R3D-18 ağırlığı bulunamadı.")
        model = await asyncio.to_thread(active_scorer, path)
        if clip:
            reader = await asyncio.to_thread(Replay, spec)
        else:
            reader = LivePair(sources)
        started = time.monotonic()
        current = None
        while True:
            pair = await asyncio.to_thread(reader.read)
            if pair is None:
                if current is None:
                    raise ValueError("Kayıt ortak karar penceresi için çok kısa.")
                await ws.send_json({"done": True})
                break
            t, frames, skew = pair
            result = await asyncio.to_thread(model.update, frames, t)
            if result is not None:
                current = result
            if model.last_decision is None:
                current = None
            images = await asyncio.to_thread(lambda: [preview(f) for f in frames])
            await ws.send_json(dict(time=round(t, 3), images=images, decision=current,
                                    skewMs=round(skew*1000), elapsed=round(time.monotonic()-started, 3)))
            # Replay preserves every sample even on slower machines.
            if clip:
                await asyncio.sleep(max(0, started + t + .1 - time.monotonic()))
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await ws.send_json({"error": str(exc) if type(exc) is ValueError
                                else "Çift kamera analizi durdu. Kaynakları ve modeli kontrol edin."})
        except (RuntimeError, OSError, WebSocketDisconnect):
            pass
    finally:
        if reader is not None:
            await asyncio.to_thread(reader.close)
        try:
            await ws.close()
        except (RuntimeError, OSError, WebSocketDisconnect):
            pass
