"""Isolated two-camera rehearsal. No snapshots or incident writes."""
import asyncio
from collections import deque
import threading
import time
from urllib.parse import urlparse

import cv2
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..config import settings
from ..database import SessionLocal
from ..models import Camera
from ..live_capture import LatestCamera
from ..motion_clock import MotionClock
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


def align_frames(history, used, now, delay):
    """Positive delay means camera 2 arrives later. No shared capture clock assumed."""
    if not all(history):
        return None
    slow = 1 if delay >= 0 else 0
    fast = 1 - slow
    t, frame = history[slow][-1]
    if t <= used[slow] or now - t > .4:
        return None
    target = t - abs(delay)
    candidates = [item for item in history[fast] if item[0] > used[fast]]
    if not candidates:
        return None
    other, image = min(candidates, key=lambda p: abs(p[0] - target))
    if abs(other - target) > .20 or now - other > .40 + abs(delay):
        return None
    # Without enough history, wait rather than using a frame from the future.
    if delay and (other > target + .065 or t < other):
        return None
    pair = [(other, image), (t, frame)]
    if slow == 0:
        pair.reverse()
    return pair


class LivePair:
    """Pair at 10 Hz while the model processes the preceding sample."""

    def __init__(self, sources, delay_ms=0, auto=False):
        if not -500 <= delay_ms <= 500:
            raise ValueError("Gecikme −500 ile 500 ms arasında olmalı.")
        self.manual = delay_ms / 1000
        self.auto = auto and not delay_ms
        self.correction = delay_ms
        self.locked = False
        self.stop = threading.Event()
        self.used = [-1., -1.]
        self.start = None
        self.pending = deque(maxlen=4)
        self.ready = threading.Condition()
        self.cameras = [LatestCamera(s, _open_capture, history=True) for s in sources]
        self.epoch = None
        self.last_arrival_gap = 0.
        self.threads = [c.thread for c in self.cameras]
        sampler = threading.Thread(target=self._sample, daemon=True)
        self.threads.append(sampler)
        sampler.start()

    def _sample(self):
        due = time.monotonic()
        epoch = None
        clock = MotionClock()
        while not self.stop.wait(max(0., due - time.monotonic())):
            versions, history = zip(*(c.snapshot() for c in self.cameras))
            if versions != epoch:
                with self.ready:
                    self.pending.clear()
                epoch = versions
                self.used = [-1., -1.]
                clock = MotionClock()
            if self.auto:
                clock.observe(history, time.monotonic())
            delay = self.manual if clock.locked_ms is None else clock.locked_ms / 1000
            pair = align_frames(history, self.used, time.monotonic(), delay)
            if pair is None:
                self.stop.wait(.005)
                continue
            times, images = zip(*pair)
            self.used = times
            self.start = self.start if self.start is not None else max(times)
            gap = times[1] - times[0]
            sample = (max(times) - self.start, list(images), abs(gap - delay))
            with self.ready:
                self.pending.append((max(times), sample, versions, gap, round(delay * 1000),
                                     clock.locked_ms is not None))
                self.ready.notify()
            due = max(due + .1, time.monotonic() + .08)

    def read(self):
        deadline = time.monotonic() + 1.
        with self.ready:
            while not self.stop.is_set():
                while self.pending:
                    latest, sample, epoch, gap, correction, locked = self.pending.popleft()
                    if epoch != tuple(c.generation for c in self.cameras):
                        continue
                    if time.monotonic() - latest <= .40:
                        self.correction = correction
                        self.locked = locked
                        self.epoch = epoch
                        self.last_arrival_gap = gap
                        return sample
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self.ready.wait(remaining)
        raise ValueError("Akış kapandı.")

    def close(self):
        self.stop.set()
        with self.ready:
            self.ready.notify_all()
        for camera in self.cameras:
            camera.close()
        self.threads[-1].join(.5)


def preview(frame):
    h, w = frame.shape[:2]
    if w > 640:
        frame = cv2.resize(frame, (640, max(1, round(h*640/w))), interpolation=cv2.INTER_AREA)
    return _encode_jpeg(frame)


@router.get("/api/multiview")
def recordings():
    return [dict(id=k, title=v["title"], split=v.get("split", "pilot")) for k, v in catalog().items()]


@router.websocket("/ws/multiview")
async def multiview(ws: WebSocket, clip: str = "", a: int = 0, b: int = 0,
                    delay_ms: int = 0, auto: bool = False):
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
            reader = LivePair(sources, delay_ms, auto)
        epoch = None
        started = time.monotonic()
        current = None
        while True:
            pair = await asyncio.to_thread(reader.read)
            if pair is None and not clip:
                await ws.send_json({"retrying": True})
                current = None
                continue
            if pair is None:
                if current is None:
                    raise ValueError("Kayıt ortak karar penceresi için çok kısa.")
                await ws.send_json({"done": True})
                break
            if not clip and epoch != (reader.epoch, reader.correction):
                if epoch is not None:
                    current = None
                    model = await asyncio.to_thread(active_scorer, path)
                    await ws.send_json({"retrying": True})
                epoch = (reader.epoch, reader.correction)
            t, frames, skew = pair
            result = await asyncio.to_thread(model.update, frames, t)
            if result is not None:
                current = result
            if model.last_decision is None:
                current = None
            images = await asyncio.to_thread(lambda: [preview(f) for f in frames])
            await ws.send_json(dict(time=round(t, 3), images=images, decision=current,
                                    arrivalMs=None if clip else round(reader.last_arrival_gap*1000),
                                    offsetMs=0 if clip else reader.correction,
                                    motionLock=False if clip else reader.locked,
                                    reconnects=0 if clip else sum(reader.epoch),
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
            if not clip:
                reader.stop.set()
                for camera in reader.cameras:
                    camera.stop.set()
            await asyncio.to_thread(reader.close)
        try:
            await ws.close()
        except (RuntimeError, OSError, WebSocketDisconnect):
            pass
