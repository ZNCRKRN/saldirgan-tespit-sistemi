"""One decoder per live source. Local file playback never enters this module."""
from collections import deque
import threading
import time
from urllib.parse import urlparse

import cv2


def is_live(source):
    return source.isdecimal() or urlparse(source).scheme in ("rtsp", "rtsps", "http", "https")


class LatestCamera:
    """Drain camera buffers independently of inference and reconnect in the owner thread."""

    def __init__(self, source, opener, history=False):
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
                while not self.stop.is_set() and cap.isOpened():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    connected = True
                    now = time.monotonic()
                    delay = .5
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
