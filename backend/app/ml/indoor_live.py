"""Causal R3D-18 scene scores from time-stamped frames."""
from collections import deque
import math
from threading import Lock
from weakref import WeakKeyDictionary

import numpy as np
import torch

from . import indoor_video
from .types import FrameResult


_warm_lock = Lock()
_warmed = WeakKeyDictionary()

# Tolerate floating point roundoff at exact frame boundaries.
_CLOCK_EPS = 1e-7
VIEW_NAMES = ("full", "left", "center", "right")


def prepare_views(frame, regional):
    """Keep the full view and optionally three overlapping, full-height strips."""
    views = [indoor_video.frame_rgb(frame)]
    if regional:
        width = frame.shape[1]
        if width < 5:
            raise ValueError("Bölgesel analiz için görüntü çok dar.")
        for fraction in (0, 0.2, 0.4):
            left = round(width * fraction)
            right = round(width * (fraction + 0.6))
            views.append(indoor_video.frame_rgb(frame[:, left:right]))
    return np.stack(views)


class IndoorLiveScorer:
    def __init__(self, model_path, consecutive_windows=1, *, regional=False):
        self.regional = regional
        self.view_scores = {}
        self.full_streak = 0
        self.consecutive_windows = consecutive_windows
        self.above_threshold_streak = 0
        self.net, self.device, self.threshold = indoor_video.load_model(
            model_path, model_path.stat().st_mtime_ns
        )
        self.mean = torch.tensor([0.43216, 0.394666, 0.37645], device=self.device).view(1, 3, 1, 1, 1)
        self.std = torch.tensor([0.22803, 0.22145, 0.216989], device=self.device).view(1, 3, 1, 1, 1)
        self.samples = deque()
        self.next_end = None
        self.frame_count = 0
        self.score = None

    def warm_up(self):
        """Initialize CUDA kernels before capture, without advancing the live scorer."""
        if torch.device(self.device).type != "cuda":
            return
        views = len(VIEW_NAMES) if self.regional else 1
        with _warm_lock:
            sizes = _warmed.setdefault(self.net, set())
            if views not in sizes:
                self.score_views(np.zeros((16, views, 112, 112, 3), dtype=np.uint8))
                sizes.add(views)

    @torch.inference_mode()
    def update(self, frame, timestamp):
        self.frame_count += 1
        if self.samples and not 0 < timestamp - self.samples[-1][0] <= 0.5:
            self.samples.clear()
            self.score = None
            self.view_scores = {}
            self.full_streak = 0
            self.next_end = None
            self.above_threshold_streak = 0

        self.samples.append((timestamp, prepare_views(frame, self.regional)))
        if self.next_end is None:
            self.anchor = timestamp
            self.window_index = 2
            self.next_end = self.anchor + 1.6
        start = timestamp - 1.6
        while len(self.samples) > 1 and self.samples[1][0] <= start:
            self.samples.popleft()
        remaining = self.next_end - timestamp
        if remaining > _CLOCK_EPS or len(self.samples) < 8:
            return self.result()

        elapsed_windows = math.floor((_CLOCK_EPS - remaining) / 0.8) + 1
        self.window_index += elapsed_windows
        self.next_end = self.anchor + self.window_index * 0.8
        if elapsed_windows > 1:
            self.above_threshold_streak = 0
            self.full_streak = 0
        times, frames = zip(*self.samples)
        targets = np.linspace(start, timestamp, 16)
        indices = np.abs(targets[:, None] - np.asarray(times)).argmin(axis=1)
        clip = np.stack([frames[i] for i in indices])
        self.view_scores = self.score_views(clip)
        scores = list(self.view_scores.values())
        self.full_streak = self.full_streak + 1 if scores[0] >= self.threshold else 0
        # Second highest implements agreement by at least two views in one window.
        self.score = sorted(scores)[-2] if self.regional else scores[0]
        if self.score >= self.threshold:
            self.above_threshold_streak += 1
        else:
            self.above_threshold_streak = 0
        return self.result()

    @torch.inference_mode()
    def score_views(self, clip):
        # One batched inference with identical frame times for all views.
        x = torch.from_numpy(clip).to(self.device).permute(1, 4, 0, 2, 3).contiguous().float() / 255
        scores = self.net((x - self.mean) / self.std).sigmoid().flatten().tolist()
        names = VIEW_NAMES if self.regional else VIEW_NAMES[:1]
        return dict(zip(names, scores, strict=True))

    def result(self):
        score = self.score if self.score is not None else 0.0
        return FrameResult(
            frame_index=self.frame_count,
            max_threat=score,
            scene_threat=score,
            has_attacker=self.above_threshold_streak >= self.consecutive_windows,
            model_name="R3D-18",
            warming=self.score is None,
        )
