"""Causal R3D-18 scene scores from time-stamped frames."""
from collections import deque
import math

import numpy as np
import torch

from . import indoor_video
from .types import FrameResult


class IndoorLiveScorer:
    def __init__(self, model_path, consecutive_windows=1):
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

    @torch.inference_mode()
    def update(self, frame, timestamp):
        self.frame_count += 1
        if self.samples and not 0 < timestamp - self.samples[-1][0] <= 0.5:
            self.samples.clear()
            self.score = None
            self.next_end = None
            self.above_threshold_streak = 0

        self.samples.append((timestamp, indoor_video.frame_rgb(frame)))
        if self.next_end is None:
            self.next_end = timestamp + 1.6
        start = timestamp - 1.6
        while len(self.samples) > 1 and self.samples[1][0] <= start:
            self.samples.popleft()
        if timestamp < self.next_end or len(self.samples) < 8:
            return self.result()

        elapsed_windows = math.floor((timestamp - self.next_end) / 0.8) + 1
        self.next_end += elapsed_windows * 0.8
        if elapsed_windows > 1:
            self.above_threshold_streak = 0
        times, frames = zip(*self.samples)
        targets = np.linspace(start, timestamp, 16)
        indices = np.abs(targets[:, None] - np.asarray(times)).argmin(axis=1)
        clip = np.stack([frames[i] for i in indices])
        x = torch.from_numpy(clip).to(self.device).permute(3, 0, 1, 2).unsqueeze(0).contiguous().float() / 255
        self.score = self.net((x - self.mean) / self.std).sigmoid().item()
        if self.score >= self.threshold:
            self.above_threshold_streak += 1
        else:
            self.above_threshold_streak = 0
        return self.result()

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
