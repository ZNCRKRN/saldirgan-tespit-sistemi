"""Estimate relative delay from shared motion, without assuming a hardware clock."""
from collections import deque

import cv2
import numpy as np


def estimate_delay(a, b):
    """At 10 Hz, positive offset means B follows A. Abstain on weak/ambiguous motion."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) != len(b) or len(a) < 45:
        return None
    scores = {}
    for shift in range(-5, 6):
        x = a[max(0, -shift):len(a) - max(0, shift)]
        y = b[max(0, shift):len(b) - max(0, -shift)]
        if min(x.std(), y.std()) < .6:
            return None
        x = x - x.mean()
        y = y - y.mean()
        scores[shift] = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
    best = max(scores, key=scores.get)
    alt = max(v for k, v in scores.items() if abs(k - best) > 1)
    if scores[best] < .88 or scores[best] - alt < .10:
        return None
    return best * 100


class MotionClock:
    """Check raw arrivals before applying any correction. Lock once per connection."""

    def __init__(self):
        self.previous = None
        self.history = deque(maxlen=65)
        self.candidate = None
        self.last_check = 0.
        self.locked_ms = None

        self.next_sample = None

    def observe(self, history, now):
        if self.locked_ms is not None or not all(history):
            return
        # Resample on a fixed time grid, independent of inference/scheduler jitter.
        # Only use frames already received by both readers.
        until = min(items[-1][0] for items in history)
        if now - until > .12:
            return
        if self.next_sample is None or until - self.next_sample > .5:
            self.history.clear()
            self.candidate = self.previous = None
            self.next_sample = until
        while self.next_sample <= until and self.locked_ms is None:
            target = self.next_sample
            self.next_sample += .1
            pair = [min(items, key=lambda item: abs(item[0] - target)) for items in history]
            if any(abs(t - target) > .055 for t, _ in pair):
                self.history.clear()
                self.candidate = self.previous = None
                continue
            self._observe_pair(pair, target)

    def _observe_pair(self, pair, now):
        thumbs = [cv2.cvtColor(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2GRAY) for _, frame in pair]
        if self.previous is not None:
            self.history.append([float(cv2.absdiff(x, y).mean())
                                 for x, y in zip(self.previous, thumbs)])
        self.previous = thumbs
        if len(self.history) >= 45 and now - self.last_check >= 1.:
            self.last_check = now
            result = estimate_delay(*zip(*self.history))
            if result is not None and self.candidate == result:
                self.locked_ms = result
            self.candidate = result
