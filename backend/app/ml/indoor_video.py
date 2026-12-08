"""Offline R3D-18 inference on the same time grid as the UBI validation run."""
from collections import deque
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from .olay_zamani import estimate


_scan_lock = Lock()


class VideoReadError(ValueError):
    pass


def starts_for_video(n, fps):
    if n < 1 or not np.isfinite(fps) or fps <= 0:
        raise VideoReadError("Video süresi veya kare hızı okunamadı.")
    span = min(n, max(1, round(fps * 1.6)))
    last = n - span
    base = np.linspace(0, last, min(12, int(np.ceil(n / span)))).round().astype(int)
    starts = set(base.tolist()) | {last} | set(range(0, last+1, span))
    starts.update(range(0, last+1, max(1, round(fps * 0.8))))
    return span, sorted(starts)


def frame_rgb(bgr):
    h, w = bgr.shape[:2]
    scale = 112 / max(h, w)
    width, height = max(1, round(w*scale)), max(1, round(h*scale))
    frame = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    canvas = np.full((112, 112, 3), (110, 101, 97), dtype=np.uint8)
    x, y = (112-width)//2, (112-height)//2
    canvas[y:y+height, x:x+width] = frame[:, :, ::-1]
    return canvas


def clip_batches(cap, starts, span, batch_size=6):
    # Decode sequentially. Overlapping windows share already resized RGB frames.
    buffer = deque(maxlen=span)
    current = -1
    clips = []
    for start in starts:
        end = start + span - 1
        while current < end:
            ok, frame = cap.read()
            if not ok:
                raise VideoReadError("Video beklenen süreden önce kesildi.")
            buffer.append(frame_rgb(frame))
            current += 1
        indices = np.rint(np.linspace(start, end, 16)).astype(int) - start
        clips.append(np.stack([buffer[i] for i in indices]))
        if len(clips) == batch_size:
            yield np.stack(clips)
            clips = []
    if clips:
        yield np.stack(clips)


def normalized_batches(cap, starts, span, device):
    import torch

    mean = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)
    for batch in clip_batches(cap, starts, span):
        x = torch.from_numpy(batch).to(device).permute(0, 4, 1, 2, 3).contiguous().float() / 255
        yield (x - mean) / std


@lru_cache(maxsize=1)
def load_model(path, modified):
    import torch
    from torchvision.models.video import r3d_18

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    threshold = float(ckpt["threshold"])
    if not 0 < threshold < 1:
        raise ValueError("Geçersiz model eşiği")
    net = r3d_18(weights=None)
    net.fc = torch.nn.Linear(net.fc.in_features, 1)
    net.load_state_dict(ckpt["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return net.to(device).eval(), device, threshold


def alarm_intervals(starts, scores, span, fps, threshold):
    intervals = []
    for start, score in zip(starts, scores):
        if score < threshold:
            continue
        end = start + span
        if intervals and start <= intervals[-1]["end"]:
            current = intervals[-1]
            current["end"] = max(current["end"], end)
            current["peak_score"] = max(current["peak_score"], score)
        else:
            intervals.append(dict(start=start, end=end, peak_score=score))
    return [dict(start_s=round(r["start"]/fps, 3), end_s=round(r["end"]/fps, 3),
                 peak_score=round(r["peak_score"], 4)) for r in intervals]


def analyze(path: Path, model_path: Path):
    import torch

    with _scan_lock, torch.inference_mode():
        net, device, threshold = load_model(model_path, model_path.stat().st_mtime_ns)
        scores = []
        # MPEG containers may report a duration-derived frame estimate. Establish
        # the decodable length before placing the final and evenly spaced windows.
        probe = cv2.VideoCapture(str(path))
        try:
            fps = probe.get(cv2.CAP_PROP_FPS)
            frame_count = 0
            while probe.grab():
                frame_count += 1
        finally:
            probe.release()
        span, starts = starts_for_video(frame_count, fps)
        cap = cv2.VideoCapture(str(path))
        try:
            for x in normalized_batches(cap, starts, span, device):
                scores.extend(net(x).sigmoid().flatten().tolist())
        finally:
            cap.release()
    alarms = alarm_intervals(starts, scores, span, fps, threshold)
    first_start = next((s for s, score in zip(starts, scores) if score >= threshold), None)
    first_window = None if first_start is None else dict(
        start_s=round(first_start / fps, 3), end_s=round((first_start + span) / fps, 3))
    # Selected on 30 training recordings for the project's 0.82 R3D-18 checkpoint.
    estimates = []
    if alarms and threshold == 0.82:
        for a, b, peak, _ in estimate(starts, scores, span, frame_count, threshold, 0.35, 0):
            estimates.append(dict(start_frame=a, end_frame_exclusive=b, start_s=round(a/fps, 3),
                                  end_s=round(b/fps, 3), peak_s=round(peak/fps, 3),
                                  reaches_video_end=(b == frame_count)))
    return dict(model="R3D-18", threshold=threshold, unit="pencere",
                processed_frames=len(scores), attacker_frames=sum(s >= threshold for s in scores),
                max_threat_score=round(max(scores), 4), intervals=alarms, estimated_events=estimates,
                first_alert_window=first_window,
                verdict="Şiddet şüphesi tespit edildi" if alarms else "Alarm eşiği aşılmadı")
