"""Compare fixed causal R3D-18 alarm rules on the same source timelines."""

import argparse
import json
import os
import statistics
import sys
import tempfile
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import torch

from canli_alarm_zamani import HERE, cases, sha
from r3d_alarm_zamani import CHECKPOINT


THRESHOLD = 0.82
RULES = {
    "base": (2, False, 1),
    "denser": (1, False, 1),
    "motion": (2, True, 1),
    "persistent": (2, False, 4),
    "denser_motion": (1, True, 1),
    "denser_persistent": (1, False, 2),
    "denser_motion_persistent": (1, True, 2),
}


def source_cases(suite):
    if suite == "pilot":
        for case in cases():
            fps, first, stop = (case[key] for key in ("fps", "first", "stop"))
            truth = case["truth"]
            yield dict(case, id=case["path"].stem, environment="pilot", label=int(truth is not None),
                       duration=(stop - first) / fps,
                       events=[[(n - first) / fps for n in truth]] if truth else [])
        return
    root = HERE.parent / "ortam-testi"
    paths = [
        root / "ortam-manifest.json",
        root / "ek-ortamlar/otobus_ici-manifest.json",
        root / "ek-ortamlar/yeme_icme_servis-manifest.json",
    ]
    seen = set()
    for path in paths:
        for row in json.loads(path.read_bytes())["records"]:
            if row["id"] in seen:
                raise ValueError(f"Duplicate benchmark clip: {row['id']}")
            seen.add(row["id"])
            clip = path.parent / row["path"]
            yield dict(id=row["id"], environment=row["environment"], path=clip, sha256=row["sha256"],
                       label=row["label"], fps=row["fps"], first=0, stop=row["decoded_frames"],
                       duration=row["duration_s"], events=row["events_s"])
    if len(seen) != 300:
        raise ValueError(f"Expected the frozen 300-clip cohort, got {len(seen)}.")


def windows(case, frame_rgb, motion_energy):
    fps, first, stop = (case[key] for key in ("fps", "first", "stop"))
    span = max(1, round(1.6 * fps))
    steps = {cadence: max(1, round(0.4 * cadence * fps)) for cadence in (1, 2)}
    cap = cv2.VideoCapture(str(case["path"]), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if not cap.isOpened():
        raise ValueError(f"Cannot open {case['path']}")
    try:
        if first and not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError(f"Cannot seek {case['path']}")
        if abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 0.015:
            raise ValueError(f"Unexpected FPS on {case['path']}")
        colors, small = deque(maxlen=span), deque(maxlen=span)
        ticks = np.linspace(0, span - 1, 16).round().astype(int)
        for index in range(stop - first):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot read frame {first + index} on {case['path']}")
            colors.append(frame_rgb(frame))
            small.append(cv2.resize(frame, (64, 64)))
            if len(colors) < span:
                continue
            cadences = [c for c, step in steps.items() if (index + 1 - span) % step == 0]
            if cadences:
                yield (
                    (index + 1) / fps, cadences, np.stack([colors[i] for i in ticks]),
                    motion_energy([small[i] for i in ticks]),
                )
    finally:
        cap.release()


def score(case, video, pipeline, score_batch):
    rows = []
    clips = []
    for stamp, cadences, clip, energy in windows(case, video.frame_rgb, pipeline._motion_energy):
        rows.append({"time_s": stamp, "cadences": cadences, "motion": energy})
        clips.append(clip)
        if len(clips) == 12:
            for row, probability in zip(rows[-len(clips):], score_batch(clips), strict=True):
                row["score"] = probability
            clips.clear()
    if clips:
        for row, probability in zip(rows[-len(clips):], score_batch(clips), strict=True):
            row["score"] = probability
    if not rows:
        raise ValueError(f"No complete 1.6-second window in {case['path']}")
    return rows


def alarms(rows, duration, rule, require_people=False):
    step, use_motion, consecutive = rule
    on, streak = None, 0
    intervals = []
    for row in rows:
        if step not in row["cadences"]:
            continue
        value = row["score"]
        if use_motion:
            value *= min(1.0, row["motion"] / 6.0) ** 2
        streak = streak + 1 if value >= THRESHOLD else 0
        active = streak >= consecutive and (not require_people or row["people"] >= 2)
        if active and on is None:
            on = row["time_s"]
        if not active and on is not None:
            intervals.append([on, row["time_s"]])
            on = None
    if on is not None:
        intervals.append([on, duration])
    return intervals


def measure(case, rows, rule, require_people=False):
    intervals = alarms(rows, case["duration"], rule, require_people)
    return {
        "alarm_intervals_s": intervals,
        "event_delays_s": [
            next((left - start for left, _ in intervals if start <= left < end), None)
            for start, end in case["events"]
        ],
        "early": sum(left < case["events"][0][0] for left, _ in intervals) if case["events"] else 0,
        "alarm_seconds": sum(max(0.0, right - left) for left, right in intervals),
    }


def summary(cases, variant):
    labelled = [row for row in cases if row["label"]]
    normal = [row for row in cases if not row["label"]]
    pos = [row["rules"][variant] for row in labelled]
    neg = [row["rules"][variant] for row in normal]
    delays = [delay for row in pos for delay in row["event_delays_s"] if delay is not None]
    return {
        "positives": len(pos),
        "positive_clips_with_alarm": sum(bool(row["alarm_intervals_s"]) for row in pos),
        "labelled_events": sum(len(row["event_delays_s"]) for row in pos),
        "events_with_timely_alarm": len(delays),
        "events_within_2s": sum(delay <= 2 for delay in delays),
        "events_within_5s": sum(delay <= 5 for delay in delays),
        "timely_median_delay_s": statistics.median(delays) if delays else None,
        "pre_event_alarm_onsets": sum(row["early"] for row in pos),
        "normal_clips": len(neg),
        "normals_with_alarm": sum(bool(row["alarm_intervals_s"]) for row in neg),
        "normal_alarm_onsets": sum(len(row["alarm_intervals_s"]) for row in neg),
        "normal_alarm_seconds": sum(row["alarm_seconds"] for row in neg),
        "normal_camera_seconds": sum(row["duration"] for row in normal),
    }


def annotate_people(case, rows, detector):
    cap = cv2.VideoCapture(str(case["path"]))
    first = case["first"]
    index = first - 1
    try:
        if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError(f"Cannot seek: {case['path']}")
        for row in rows:
            if row["score"] < THRESHOLD:
                continue
            target = first + round(row["time_s"] * case["fps"]) - 1
            while index < target:
                if not cap.grab():
                    raise ValueError(f"Cannot seek to frame {target}: {case['path']}")
                index += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode frame {target}: {case['path']}")
            row["people"] = len(detector.detect(frame))
    finally:
        cap.release()


def test_person_gate(suite):
    from app.ml.person_detector import KeypointRCNNDetector

    original = json.loads((HERE / f"r3d-alarm-filtre-{suite}.json").read_bytes())
    if original["model_sha256"] != CHECKPOINT:
        raise ValueError("Model score cache differs.")
    detector = KeypointRCNNDetector()
    variants = {f"{name}_people": RULES[name] for name in ("base", "denser", "denser_persistent")}
    results = original["records"]
    excluded = {row["id"] for row in original.get("excluded_short_clips", [])}
    valid_cases = (case for case in source_cases(suite) if case["id"] not in excluded)
    for case, result in zip(valid_cases, results, strict=True):
        if result["id"] != case["id"] or result["sha256"] != case["sha256"] or sha(case["path"]) != case["sha256"]:
            raise ValueError(f"Source or score cache differs: {case['path']}")
        rows = result["windows"]
        for row in rows:
            if "cadences" not in row:
                # The pilot's 30 FPS run predates the separate grid tags.
                if abs(case["fps"] - 30) > 0.001:
                    raise ValueError(f"Missing decision grid: {case['path']}")
                step = round((row["time_s"] - 1.6) / 0.4)
                row["cadences"] = [1, 2] if step % 2 == 0 else [1]
        annotate_people(case, rows, detector)
        for name, rule in variants.items():
            result["rules"][name] = measure(case, rows, rule, require_people=True)
        if suite == "pilot":
            print("Person gate", case["id"], flush=True)
    tested = {
        "method": "Same fixed R3D-18 scores. The legacy Keypoint R-CNN must detect at least two people in the last frame of a qualifying window. The filter is applied after score persistence. The test uses window-end timestamps before detector and alert transmission time.",
        "model_sha256": CHECKPOINT,
        "person_detector": detector.name,
        "suite": suite,
        "summary": {name: summary(results, name) for name in variants},
        "records": results,
    }
    (HERE / f"r3d-alarm-kisi-{suite}.json").write_text(json.dumps(tested, indent=2), encoding="utf-8")
    print(json.dumps(tested["summary"], indent=2), flush=True)


def test_ubi_persistence(path):
    source = json.loads(path.read_bytes())
    if source["threshold"] != THRESHOLD:
        raise ValueError("Unexpected score threshold in the UBI archive.")
    rules = {name: RULES[name] for name in ("base", "persistent")}
    results = []
    for row in source["records"]:
        if row["split"] != "dogrulama":
            continue
        fps, span = row["fps"], row["span"]
        lookup = dict(zip(row["starts"], row["scores"], strict=True))
        grid = range(0, row["frames"] - span + 1, max(1, round(0.8 * fps)))
        scores = [{"time_s": (start + span) / fps, "cadences": [2], "score": lookup[start]}
                  for start in grid]
        result = {
            "id": row["id"],
            "label": int(bool(row["truth"])),
            "events": [[start / fps, end / fps] for start, end in row["truth"]],
            "duration": row["frames"] / fps,
        }
        result["rules"] = {name: measure(result, scores, rule) for name, rule in rules.items()}
        results.append(result)
    if len(results) != 59 or sum(len(row["events"]) for row in results) != 28:
        raise ValueError("Expected 59 UBI development recordings with 28 annotated events.")
    tested = {
        "method": "Replay the archived UBI development scores on a fixed 0.8 s grid. "
                  "Apply the unchanged 0.82 threshold, with or without four consecutive confirmations.",
        "source_sha256": sha(path),
        "summary": {name: summary(results, name) for name in rules},
        "records": results,
    }
    (HERE / "r3d-alarm-filtre-ubi.json").write_text(json.dumps(tested, indent=2), encoding="utf-8")
    print(json.dumps(tested["summary"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("suite", choices=("pilot", "ortam", "ubi"))
    parser.add_argument("--person", action="store_true", help="Apply the old two-person gate to cached scores.")
    args = parser.parse_args()
    if args.suite == "ubi":
        if args.person:
            parser.error("The UBI score archive supports only the persistence comparison.")
        test_ubi_persistence(args.repo.parent / "work/ubi_alarm_deneyi/zaman_skorlari.json")
        return
    backend = args.repo.resolve() / "backend"
    checkpoint = backend / "models/ubi_r3d18.pt"
    if sha(checkpoint) != CHECKPOINT:
        raise ValueError("Unexpected R3D-18 weights.")
    sys.path.insert(0, str(backend))
    with tempfile.TemporaryDirectory(prefix="r3d-filtre-") as temporary:
        for key in ("STORAGE_DIR", "UPLOAD_DIR", "SNAPSHOT_DIR"):
            os.environ[key] = str(Path(temporary) / key)
        from app.ml import indoor_video
        from app.ml.pipeline import DetectionPipeline

        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        if args.person:
            test_person_gate(args.suite)
            return
        net, device, threshold = indoor_video.load_model(checkpoint, checkpoint.stat().st_mtime_ns)
        if threshold != THRESHOLD:
            raise ValueError("Unexpected checkpoint threshold.")
        mean = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
        std = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)

        def score_batch(clips):
            x = torch.from_numpy(np.stack(clips)).to(device).permute(0, 4, 1, 2, 3).contiguous().float() / 255
            return net((x - mean) / std).sigmoid().flatten().tolist()

        results = []
        excluded = []
        by_environment = defaultdict(list)
        with torch.inference_mode():
            for index, case in enumerate(source_cases(args.suite), 1):
                if sha(case["path"]) != case["sha256"]:
                    raise ValueError(f"Changed source: {case['path']}")
                if case["stop"] - case["first"] < round(1.6 * case["fps"]):
                    excluded.append({key: case[key] for key in ("id", "duration", "label", "environment")})
                    continue
                rows = score(case, indoor_video, DetectionPipeline, score_batch)
                result = {k: v for k, v in case.items() if k != "path"}
                result["windows"] = rows
                result["rules"] = {name: measure(case, rows, rule) for name, rule in RULES.items()}
                results.append(result)
                by_environment[case["environment"]].append(result)
                if index % 15 == 0 or args.suite == "pilot":
                    print(args.suite, index, case["id"], flush=True)
        report = {
            "method": "Causal 1.6 s model windows on source-frame grids near 0.4 s and 0.8 s. Alarm time is the end of a decision window, with no inference, camera or transport delay added. Durations persist until the next decision or video end.",
            "comparison": "Fixed 0.82 score threshold. Port the legacy regional motion gate and persistence separately. No thresholds fitted on either set.",
            "suite": args.suite,
            "model_sha256": CHECKPOINT,
            "rules": {name: dict(grid_step=rule[0], motion=rule[1], consecutive=rule[2])
                      for name, rule in RULES.items()},
            "summary": {name: summary(results, name) for name in RULES},
            "excluded_short_clips": excluded,
            "environments": {name: {r: summary(rows, r) for r in RULES}
                             for name, rows in by_environment.items()},
            "records": results,
        }
        output = HERE / f"r3d-alarm-filtre-{args.suite}.json"
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
