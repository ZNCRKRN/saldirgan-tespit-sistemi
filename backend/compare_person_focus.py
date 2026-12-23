"""Offline matching of alarms on the exact frame indices and times from live tests."""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
import torch

from app.ml.indoor_live import IndoorLiveScorer, prepare_views
from app.ml.indoor_video import frame_rgb
from app.ml.person_detector import KeypointRCNNDetector
from offline_person_focus import choose_pair, motion_map
from app.paired_video import catalog
from app.routers.stream import INDOOR_WEIGHTS


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def matched_frames(source, row, rwf, tmp):
    """Recreate the local MJPEG stream using the original encoder settings."""
    trace = row["live"]["trace"]
    keep = {t[0] for t in trace}
    if len(keep) != len(trace) or not keep or min(keep) < 0 or max(keep) >= row["frames"]:
        raise ValueError("Invalid frame trace")
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened() or abs(cap.get(5) - row['fps']) > .01:
            raise ValueError("Source frame rate mismatch")
        with tmp.open('wb') as stream:
            for index in range(row["frames"]):
                if not cap.grab():
                    raise ValueError("Incomplete video")
                if index in keep:
                    ok, image = cap.retrieve()
                    if not ok:
                        raise ValueError("Decode failed")
                    if not rwf:
                        image = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
                    ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    if not ok:
                        raise ValueError("JPEG encoding failed")
                    stream.write(encoded.tobytes())
            if cap.grab():
                raise ValueError("Wrong number of source frames")
    finally:
        cap.release()
    cap = cv2.VideoCapture(str(tmp), cv2.CAP_FFMPEG)
    try:
        for index, timestamp, *_ in trace:
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Incomplete MJPEG replay")
            yield index, timestamp, frame
    finally:
        cap.release()


def source_frames(source):
    """Independent 10 Hz clips, decoded at their native timing without re-encoding."""
    cap = cv2.VideoCapture(str(source))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or abs(fps - 10) > .01 or count < 17:
            raise ValueError("Expected a decodable 10 Hz test clip")
        for i in range(count):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Truncated test clip")
            yield i, i / fps, frame
    finally:
        cap.release()


def millis():
    return time.perf_counter() * 1000


class Trial(IndoorLiveScorer):
    """Use the app's window scheduler and intercept its exact 16 input frames."""

    def __init__(self, path, detector):
        super().__init__(path)
        self.detector = detector
        self.static = IndoorLiveScorer(path, regional=True)
        self.raw = deque(maxlen=64)
        self.people = {}
        self.rows = []

    def push(self, index, timestamp, frame):
        self.raw.append((index, timestamp, frame))
        return self.update(frame, timestamp)

    def score_views(self, clip):
        t0 = millis()
        full = super().score_views(clip)['full']
        full_ms = millis() - t0
        times = np.asarray([t for t, _ in self.samples])
        targets = np.linspace(times[-1] - 1.6, times[-1], 16)
        indices = np.abs(targets[:, None] - times).argmin(axis=1)
        active = list(self.raw)[-len(times):]
        if [v[1] for v in active] != times.tolist():
            raise RuntimeError("Raw frame alignment failed")
        picks = [active[i] for i in indices]
        frames = [p[2] for p in picks]
        height, width = frames[0].shape[:2]
        t0 = millis()
        anchors = [active[int(np.abs(times - target).argmin())]
                   for target in (times[-1] - 1.2, times[-1] - .4)]
        detections = []
        new_frames = 0
        for index, _, image in anchors:
            if index not in self.people:
                self.people[index] = self.detector.detect(image)
                new_frames += 1
            detections.append(self.people[index])
        detect_ms = millis() - t0
        box = choose_pair(*detections, motion_map(frames), width, height)
        focus = None
        if box is not None:
            l, t, r, b = box
            focus_clip = np.stack([frame_rgb(f[t:b, l:r]) for f in frames])[:, None]
            focus = super().score_views(focus_clip)['full']
        extra_ms = millis() - t0
        # Same four views and second-highest agreement rule as the regional test.
        t0 = millis()
        strips = np.stack([prepare_views(f, True) for f in frames])
        if not np.array_equal(strips[:, :1], clip):
            raise RuntimeError("View sampling mismatch")
        fixed = sorted(self.static.score_views(strips).values())[-2]
        static_ms = millis() - t0
        self.rows.append(dict(time=float(times[-1]), full=full, fixed=fixed, focus=focus,
                              box=box, size=[width, height], anchors=[v[0] for v in anchors],
                              detections=[len(d) for d in detections], new_frames=new_frames,
                              full_ms=full_ms, extra_ms=extra_ms, detect_ms=detect_ms,
                              static_ms=static_ms))
        return {"full": full}


def decisions(windows, threshold):
    full = any(v['full'] >= threshold for v in windows)
    fixed = any(v['fixed'] >= threshold for v in windows)

    def high(v):
        return v['focus'] is not None and v['focus'] >= threshold

    repeated = any(high(a) and high(b) and 0 < b['time'] - a['time'] <= 1.01
                   for a, b in zip(windows, windows[1:]))
    confirmed = any(high(v) and v['fixed'] >= threshold for v in windows)
    return dict(full=full, fixed=fixed, dynamic=full or any(map(high, windows)),
                repeated=full or repeated, confirmed=full or confirmed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', type=Path, help='Folder with airStable, rwfFinal and rwf50 JSON')
    parser.add_argument('sources', type=Path, help='RWF base folder from rwf50.json')
    parser.add_argument('output', type=Path)
    parser.add_argument('--native', action='store_true',
                        help='Read fresh50.json and use original 10 Hz frames instead of live logs')
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a new output file to avoid mixing runs.")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    path = Path(__file__).parent / 'models' / INDOOR_WEIGHTS
    detector = KeypointRCNNDetector(score_thr=.7, max_side=640)
    detector.model.transform.min_size = (360,)
    detector.model.transform.max_size = 640
    # Warm up with synthetic input only, never count a synthetic decision.
    detector.detect(np.zeros((360, 640, 3), dtype=np.uint8))
    for regional in (False, True):
        IndoorLiveScorer(path, regional=regional).warm_up()
    if args.native:
        rwf = {r['id']: r for r in read(args.logs/'fresh50.json')}
        tasks = [(True, row) for row in rwf.values()]
    else:
        rwf = {r['id']: r for r in read(args.logs/'rwf50.json')}
        air = catalog()
        tasks = [(True, row) for row in read(args.logs/'rwfFinal.json')]
        tasks.extend((False, row) for row in read(args.logs/'airStable.json'))
    results = []
    print(detector.name, len(tasks), 'clips', flush=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        for is_rwf, row in tasks:
            key = row['id']
            if any(r['id'] == key for r in results):
                raise ValueError("Duplicate video ID")
            if is_rwf:
                source = (args.sources / rwf[key]['path']).resolve()
                if not source.is_relative_to(args.sources.resolve()):
                    raise ValueError("Unexpected video path")
                if hashlib.sha256(source.read_bytes()).hexdigest() != rwf[key]['sha256']:
                    raise ValueError("RWF checksum mismatch")
            else:
                source = air[key]['files'][0]
            trial = Trial(path, detector)
            if not args.native and (row['live']['threshold'] != trial.threshold
                                    or row['live']['windows'] != 1):
                raise ValueError("Incompatible alarm configuration")
            scores = []
            replay = (source_frames(source) if args.native else
                      matched_frames(source, row, is_rwf, Path(tmp)/'stream.mjpg'))
            for index, timestamp, frame in replay:
                scores.append(trial.push(index, timestamp, frame).scene_threat)
            verdict = decisions(trial.rows, trial.threshold)
            original = error = None
            if not args.native:
                original = row['live']['first'] is not None
                error = max(abs(p[2]-s) for p,s in zip(row['live']['trace'], scores, strict=True))
            dataset = 'native' if args.native else ('RWF' if is_rwf else 'AIR')
            results.append(dict(id=key, dataset=dataset, label=row['label'],
                                original=original, score_delta=error, decisions=verdict,
                                windows=trial.rows))
            out = args.output.with_suffix('.tmp')
            out.write_text(json.dumps(results), encoding='utf8')
            out.replace(args.output)
            print(len(results), key, len(trial.rows), round(error or 0, 6), verdict, flush=True)


if __name__ == '__main__':
    main()
