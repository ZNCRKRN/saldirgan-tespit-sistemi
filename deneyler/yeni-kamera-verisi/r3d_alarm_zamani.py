"""Time causal R3D-18 windows on the same clips as the WebSocket benchmark."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from canli_alarm_zamani import HERE, aggregate, cases, sha, summarize

CHECKPOINT = "45fd0386888fb0385dc3973539a51171921558915678918a8238fe3b6fcfd40f"


def run(case, indoor_video, score_window, threshold):
    fps, first, stop = (case[key] for key in ("fps", "first", "stop"))
    span = max(1, round(fps * 1.6))
    starts = range(0, stop - first - span + 1, max(1, round(fps * 0.8)))
    cap = cv2.VideoCapture(str(case["path"]))
    observations = []
    ready = 0.0
    try:
        if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError(f"Cannot seek: {case['path']}")
        clips = indoor_video.clip_batches(cap, starts, span, batch_size=1)
        for start, clip in zip(starts, clips, strict=True):
            left = time.perf_counter()
            score = score_window(clip)
            compute = time.perf_counter() - left
            # A window decision can only start after all its frames arrive
            # and the previous window's inference has completed.
            window_end = (start + span) / fps
            ready = max(ready, window_end) + compute
            observations.append({
                "source_frame": first + start + span - 1,
                "received_s": ready,
                "inference_s": compute,
                "score": score,
                "alert": score >= threshold,
            })
    finally:
        cap.release()
    row = summarize(case, observations)
    # This is a model completion estimate, not capture-to-WebSocket receipt.
    row["windows_processed"] = row.pop("frames_processed")
    row["above_threshold_windows"] = row.pop("emitted_alert_messages")
    del row["capture_to_receive_median_seconds"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Worktree containing the R3D-18 upload classifier.")
    args = parser.parse_args()
    backend = args.repo.resolve() / "backend"
    weights = backend / "models/ubi_r3d18.pt"
    if sha(weights) != CHECKPOINT:
        raise ValueError("R3D-18 weight hash changed.")
    sys.path.insert(0, str(backend))
    from app.ml import indoor_video

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net, device, threshold = indoor_video.load_model(weights, weights.stat().st_mtime_ns)
    if threshold != 0.82:
        raise ValueError("R3D-18 threshold changed.")
    mean = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)

    def score_window(clip):
        # Same layout and normalization as upload mode. item() waits for CUDA.
        x = torch.from_numpy(clip).to(device).permute(0, 4, 1, 2, 3).contiguous().float() / 255
        return net((x - mean) / std).sigmoid().item()

    rows = []
    with torch.inference_mode():
        score_window(np.zeros((1, 16, 112, 112, 3), dtype=np.uint8))
        for case in cases():
            if sha(case["path"]) != case["sha256"]:
                raise ValueError(f"Source hash changed: {case['path']}")
            row = run(case, indoor_video, score_window, threshold)
            rows.append(row)
            print(case["path"].name, row["windows_processed"], row["alarm_onsets_seconds"], flush=True)
    result = {
        "method": "Causal model-only replay. Fixed 1.6 s windows every 0.8 s; no future frames. Each decision time is estimated from window end and individually timed, warmed inference. Timely if a new threshold crossing occurs during the annotated event.",
        "scope": "Experimental R3D-18 replay, not the application's live WebSocket. Excludes decoding, resizing, recording, person filtering, and delivery time.",
        "model": "R3D-18",
        "device": str(device),
        "weights_sha256": CHECKPOINT,
        "threshold": threshold,
        "summary": aggregate(rows),
        "runs": rows,
    }
    (HERE / "r3d-alarm-zamani-sonuclari.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
