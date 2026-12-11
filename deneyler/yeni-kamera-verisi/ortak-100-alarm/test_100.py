"""Accelerated, causal source-clock replay of both deployed live alarm decisions."""
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import cv2
import torch

ROOT = Path(__file__).resolve().parent
REPO, ARCHIVE, APP = map(Path, sys.argv[1:4])
MODELS = REPO / "backend/models"
os.environ["MODEL_DIR"] = str(MODELS)
sys.path.insert(0, str(APP / "backend"))
from app.config import settings
from app.ml.indoor_live import IndoorLiveScorer
from app.ml.pipeline import get_pipeline

MANIFEST = ROOT / "alarm-100-manifest.json"
OUTPUT = ROOT / "alarm-100-olcum.json"
EXPECTED = {
    "best_model.pth": "a843a321740be002f48945e8880dcc1fa0852dd8a1da43d08d941c4bd124742c",
    "ubi_r3d18.pt": "45fd0386888fb0385dc3973539a51171921558915678918a8238fe3b6fcfd40f",
}
SOURCES = {
    "ubi_archive": ARCHIVE / "work/veri/ubi-fights",
    "project_ucf": REPO / "deneyler/yeni-kamera-verisi/ucf-fighting",
}

def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def frames(row):
    path = SOURCES[row["root"]] / row["path"]
    assert sha(path) == row["sha256"], path
    cap = cv2.VideoCapture(str(path))
    try:
        assert cap.isOpened(), path
        first, stop = row["frames"]
        assert abs(cap.get(cv2.CAP_PROP_FPS) - row["fps"]) < .001
        assert cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        i, current = 0, first - 1
        while True:
            stamp = i / settings.target_fps
            wanted = first + int(stamp * row["fps"] + 1e-8)
            if wanted >= stop:
                return
            while current < wanted:
                assert cap.grab(), (path, current)
                current += 1
            ok, frame = cap.retrieve()
            assert ok, (path, wanted)
            yield i, stamp, frame
            i += 1
    finally:
        cap.release()

def result(onsets, intervals, ready, exposure):
    delays = [next((t-a for t in onsets if a <= t < b), None) for a,b in intervals]
    return dict(onsets=onsets, event_delays_s=delays, first_score_s=ready,
                available_events=sum(b > ready for _, b in intervals), duration_s=exposure)

def run_case(row, pipeline, include_indoor=True, full_standard=False):
    stream = "paired-benchmark"
    pipeline.reset_stream(stream)
    stride = settings.detect_stride
    threshold = settings.threat_threshold
    indoor = IndoorLiveScorer(MODELS / "ubi_r3d18.pt") if include_indoor else None
    alarms = {"standard": [], "indoor": []}
    active = {key: False for key in alarms}
    ready = {key: None for key in alarms}
    detection_index = -1
    current_detections = None
    last_frame_for_detection = None
    for i, stamp, bgr in frames(row):
        adjusted = pipeline.enhance_frame(bgr)
        score = pipeline.score_scene(adjusted, stream)
        if ready["standard"] is None and score is not None:
            ready["standard"] = stamp
        if full_standard:
            observed = pipeline.process(adjusted, scene_score=score, warming=score is None, stream_id=stream)
            standard_alarm = observed.has_attacker
        else:
            # Before the scene score reaches the threshold, the application
            # cannot emit a standard alarm. Remember the frame the unchanged
            # detector cadence would use and evaluate it only when relevant.
            if i % stride == 0:
                last_frame_for_detection = adjusted
            standard_alarm = False
            if score is not None and score >= threshold:
                latter = i - i % stride
                if detection_index != latter:
                    assert last_frame_for_detection is not None
                    current_detections = pipeline.person_detector.detect(last_frame_for_detection)
                    detection_index = latter
                observed = pipeline.process(adjusted, persons=current_detections,
                                            scene_score=score, stream_id=stream)
                standard_alarm = observed.has_attacker
        decisions = {"standard": standard_alarm}
        if indoor is not None:
            observed = indoor.update(bgr, stamp)
            if ready["indoor"] is None and not observed.warming:
                ready["indoor"] = stamp
            decisions["indoor"] = observed.has_attacker
        for mode, alarm in decisions.items():
            if alarm and not active[mode]:
                alarms[mode].append(stamp)
            active[mode] = alarm
    assert all(ready[key] is not None for key in decisions), row["id"]
    exposure = (row["frames"][1] - row["frames"][0]) / row["fps"]
    return {key: result(alarms[key], row["events"], ready[key], exposure) for key in decisions}

def summary(rows, mode):
    normals = [row for row in rows if not row["label"]]
    positives = [row for row in rows if row["label"]]
    normal_alarms = sum(len(row[mode]["onsets"]) for row in normals)
    duration = sum(row[mode]["duration_s"] for row in normals)
    normal_alarm_clips = sum(bool(row[mode]["onsets"]) for row in normals)
    positive_timed = sum(any(d is not None for d in row[mode]["event_delays_s"]) for row in positives)
    positive_any = sum(bool(row[mode]["onsets"]) for row in positives)
    delays = [d for row in positives for d in row[mode]["event_delays_s"]]
    hits = [d for d in delays if d is not None]
    return dict(
        total=len(rows), positive_clips=len(positives), normal_clips=len(normals),
        positive_clips_alarm_in_event=positive_timed, positive_clips_alarm_anywhere=positive_any,
        normal_clips_with_alarm=normal_alarm_clips, normal_alarm_onsets=normal_alarms,
        labelled_events=len(delays), events_with_alarm_in_event=len(hits),
        events_remaining_after_first_score=sum(row[mode]["available_events"] for row in positives),
        normal_seconds=duration, normal_alarm_onsets_per_hour=3600*normal_alarms/duration if duration else None,
        median_first_alarm_delay_s=statistics.median(hits) if hits else None,
    )

def write(data):
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(OUTPUT)

def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    assert settings.target_fps == 12 and settings.threat_threshold == .8
    assert settings.detect_stride == 2 and settings.clip_consecutive == 4 and settings.clip_frame_stride == 3
    weights = {name: sha(MODELS / name) for name in EXPECTED}
    assert weights == EXPECTED
    pipe = get_pipeline()
    assert pipe.clip is not None and pipe.person_detector.provides_keypoints
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rows, regression = [], []
    data = dict(
        commit=manifest["application_commit"], weights=weights, target_fps=settings.target_fps,
        method="Both live model code paths on the same 12 FPS causal source timeline; processing is unpaced and there is no encoding, network or physical camera delay. The standard path uses the same score_scene and person gate with lazy computations; parity checked against per-frame processing.",
        selection_manifest_sha256=sha(MANIFEST),
        regression=regression, rows=rows,
    )
    order = sorted(manifest["records"], key=lambda row: (not row["label"], row["sha256"]))
    checked_states = set()
    for i, row in enumerate(order, 1):
        start = time.perf_counter()
        modes = run_case(row, pipe)
        state = bool(modes["standard"]["onsets"])
        if state not in checked_states:
            baseline = run_case(row, pipe, include_indoor=False, full_standard=True)["standard"]
            assert baseline == modes["standard"], (row["id"], baseline, modes["standard"])
            checked_states.add(state)
            regression.append(dict(id=row["id"], alarm=state, matches_full_live_decision=True))
        rows.append(dict(id=row["id"], sha256=row["sha256"], source=row["source"], setting=row["setting"],
                         label=row["label"], events=row["events"], **modes))
        data["summary"] = {mode: summary(rows, mode) for mode in modes}
        if i % 10 == 0 or i == 1 or i == len(order):
            print(i, "/",len(order), "last_seconds", round(time.perf_counter()-start,2),
                  {mode:(s["positive_clips_alarm_in_event"],s["normal_clips_with_alarm"])
                   for mode,s in data["summary"].items()},flush=True)
        write(data)
    assert len(rows) == 100 and len(regression) >= 1

if __name__ == "__main__":
    main()
