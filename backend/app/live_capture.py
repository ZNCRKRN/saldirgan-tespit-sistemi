"""One decoder per live source. Local file playback never enters this module."""
from collections import deque
from statistics import median
import threading
import time
from urllib.parse import urlparse

import cv2


def is_live(source):
    return source.isdecimal() or urlparse(source).scheme in ("rtsp", "rtsps", "http", "https")


class CameraGrid:
    """Select unique frames on a 10 Hz media clock before inference or rendering."""

    def __init__(self, fps):
        self.probing = not 1 <= fps <= 240
        self.fps = 30. if self.probing else fps
        self.intervals = deque(maxlen=90)
        self.last = self.anchor = None
        self.index = self.slot = 0
        self.due = 0.

    def sample(self, now):
        if self.last is None:
            self.anchor = now
        elif now - self.last > .5:
            # Preserve the interruption so the scorer discards its previous window.
            self.slot += round((now - self.last) * 10)
            self.anchor, self.index, self.due = now, 0, 0.
            self.intervals.clear()
        else:
            self.intervals.append(now - self.last)
        self.last = now
        elapsed = now - self.anchor
        # Unknown HTTP clocks can run at 10 Hz. Do not discard most of
        # the first window while waiting for the longer rate estimate.
        if self.probing and self.index and elapsed > 0:
            # A single stalled decode must not turn a 30 Hz source into a
            # slow camera. Require several consistent intervals before locking.
            if elapsed / self.index >= .075 and elapsed >= self.slot / 10 - .025:
                self.due = float(self.index)
            if elapsed >= .35 and self.index >= 4:
                self.probing = False
                typical = median(self.intervals)
                if typical >= .070 and sum(t >= .065 for t in self.intervals) >= .75 * self.index:
                    self.fps = 10 if .08 <= typical <= .12 else round(1 / typical)
                    self.due = float(self.index)
        if elapsed >= 1.5:
            # A backlog produces short bursts followed by long pauses.
            # Only revise the media clock if typical spacing agrees with
            # the rate measured across the entire observation interval.
            measured = self.index / elapsed
            typical = median(self.intervals)
            if (1 <= measured <= 240 and abs(measured - self.fps) > .10 * self.fps
                    and abs(typical * measured - 1) < .15):
                self.fps = round(measured)
            self.intervals.clear()
            self.due -= self.index
            self.anchor, self.index = now, 0
        current = self.index
        self.index += 1
        if current < round(self.due):
            return None
        # A slow camera contributes each real frame once; no synthetic duplicates.
        stamp = self.slot / 10
        self.slot += 1
        self.due += self.fps / 10
        while round(self.due) <= current:
            self.due += self.fps / 10
            self.slot += 1
        return stamp


def camera_fps(cap, source):
    # Multipart HTTP streams often have no timebase. FFmpeg then reports a
    # default frame rate. Bootstrap at 30 Hz and measure the actual delivery.
    if urlparse(source).scheme in ("http", "https"):
        return 0.
    return cap.get(cv2.CAP_PROP_FPS)


class LatestCamera:
    """Drain camera buffers independently of inference and reconnect in the owner thread."""

    def __init__(self, source, opener, history=False, *, regular=False):
        if regular and history:
            raise ValueError("Pair history and single-camera sampling cannot be combined.")
        self.regular = regular
        self.pending = deque(maxlen=6)
        self.stop = threading.Event()
        self.ready = threading.Condition()
        self.frames = deque(maxlen=24 if history else 1)
        self.history = history
        self.used = -1.
        self.generation = 0
        self.thread = threading.Thread(target=self._run, args=(source, opener), daemon=True)
        self.thread.start()

    def _run(self, source, opener):
        delay = .5
        while not self.stop.is_set():
            cap = None
            connected = False
            try:
                cap = opener(source)
                grid = CameraGrid(camera_fps(cap, source)) if self.regular else None
                while not self.stop.is_set() and cap.isOpened():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    connected = True
                    now = time.monotonic()
                    delay = .5
                    if grid is not None:
                        timestamp = grid.sample(now)
                        if timestamp is None:
                            continue
                        with self.ready:
                            limit = max(1, 96 * 1024 * 1024 // frame.nbytes)
                            while len(self.pending) >= limit:
                                self.pending.popleft()
                            self.pending.append((now, timestamp, frame))
                            self.ready.notify_all()
                        continue
                    with self.ready:
                        if self.history:
                            while self.frames and now - self.frames[0][0] > .65:
                                self.frames.popleft()
                            # Limit history to about 30 Hz on high-rate sources.
                            if self.frames and now - self.frames[-1][0] < .022:
                                continue
                            limit = max(2, 128 * 1024 * 1024 // frame.nbytes)
                            while len(self.frames) >= limit:
                                self.frames.popleft()
                        self.frames.append((now, frame))
                        self.ready.notify_all()
            except (OSError, RuntimeError, ValueError, cv2.error):
                pass  # Do not log camera URLs or embedded credentials.
            finally:
                with self.ready:
                    self.frames.clear()
                    self.pending.clear()
                    if connected:
                        self.generation += 1
                    self.ready.notify_all()
                if cap is not None:
                    cap.release()
            if self.stop.wait(delay):
                break
            delay = min(delay * 2, 4.)

    def snapshot(self):
        with self.ready:
            return self.generation, tuple(self.frames)

    def read(self, timeout=1.):
        deadline = time.monotonic() + timeout
        with self.ready:
            while not self.stop.is_set():
                now = time.monotonic()
                while self.pending:
                    arrived, stamp, image = self.pending.popleft()
                    if now - arrived <= .4:
                        return self.generation, stamp, image
                if self.frames:
                    t, frame = self.frames[-1]
                    if t > self.used and now - t <= .4:
                        self.used = t
                        return self.generation, t, frame
                if now >= deadline:
                    break
                self.ready.wait(deadline - now)
        return None

    def close(self):
        self.stop.set()
        with self.ready:
            self.ready.notify_all()
        self.thread.join(.5)
