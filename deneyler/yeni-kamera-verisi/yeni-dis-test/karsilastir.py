"""Replay fixed external videos through the untouched live decision paths."""

import argparse
import csv
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tarfile import open as open_archive
import tempfile

import cv2
import torch

from kaynak import HERE, REPO, digest, write_json


REFERENCE = "4dbea2c"
WEIGHTS = REPO / "backend/models"
RULES = ("standard", "one", "strict_two", "flex_two")
TOLERANCE = 0.02


def load_reference(folder):
    tar = subprocess.check_output(["git", "archive", REFERENCE, "backend/app"], cwd=REPO)
    with open_archive(fileobj=BytesIO(tar)) as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            target = folder / member.name
            if not target.resolve().is_relative_to(folder.resolve()):
                raise ValueError(f"Invalid git archive entry: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)
    os.environ["MODEL_DIR"] = str(WEIGHTS)
    original = sys.argv
    try:
        sys.argv = [original[0], str(REPO), str(REPO), str(folder)]
        sys.path.insert(0, str(REPO / "deneyler/yeni-kamera-verisi/ortak-100-alarm"))
        import test_100
    finally:
        sys.argv = original
    test_100.SOURCES["fresh"] = HERE
    test_100.SOURCES["rwf"] = REPO / "deneyler/ortam-testi"
    return test_100


def intervals(scores, duration, cutoff, rule):
    alarms = []
    start = None
    for index, (stamp, score) in enumerate(scores):
        recent = index >= 1 and scores[index - 1][1] >= cutoff
        bridge = (rule == "flex_two" and index >= 2
                  and cutoff - TOLERANCE <= scores[index - 1][1] < cutoff
                  and scores[index - 2][1] >= cutoff)
        if start is None and score >= cutoff and (rule == "one" or recent or bridge):
            start = stamp
        elif start is not None and score < cutoff:
            alarms.append([start, stamp])
            start = None
    if start is not None:
        alarms.append([start, duration])
    return alarms


def score_record(base, row, pipe):
    scorer = base.IndoorLiveScorer(WEIGHTS / "ubi_r3d18.pt")
    duration = (row["frames"][1] - row["frames"][0]) / row["fps"]
    scores, standard = [], []
    previous, std_start, det_index, ready_standard = None, None, -1, None
    cutoff = scorer.threshold
    if abs(cutoff - .82) > 1e-6:
        raise ValueError("Expected the frozen R3D-18 cutoff.")
    stream = "fresh-paired-replay"
    if pipe:
        pipe.reset_stream(stream)
    stride = base.settings.detect_stride
    for i, stamp, frame in base.frames(row):
        result = scorer.update(frame, stamp)
        new_score = scorer.next_end != previous and not result.warming
        if new_score:
            scores.append([stamp, result.scene_threat])
        previous = scorer.next_end
        if not pipe:
            continue
        adjusted = pipe.enhance_frame(frame)
        score = pipe.score_scene(adjusted, stream)
        if ready_standard is None and score is not None:
            ready_standard = stamp
        if i % stride == 0:
            last_detection_frame = adjusted
        active = False
        if score is not None and score >= base.settings.threat_threshold:
            current_index = i - i % stride
            if current_index != det_index:
                persons = pipe.person_detector.detect(last_detection_frame)
                det_index = current_index
            active = pipe.process(adjusted, persons=persons, scene_score=score, warming=False, stream_id=stream).has_attacker
        if active and std_start is None:
            std_start = stamp
        elif not active and std_start is not None:
            standard.append([std_start, stamp])
            std_start = None
    if std_start is not None:
        standard.append([std_start, duration])
    alarms = {key: intervals(scores, duration, cutoff, key) for key in RULES if key != "standard"}
    if pipe:
        alarms["standard"] = standard
    return dict(row, duration_s=duration, r3d_scores=scores,
                standard_ready_s=ready_standard, alarms=alarms)


def compare_tuned(base, row, checkpoint, reference):
    model = base.IndoorLiveScorer(checkpoint)
    if abs(model.threshold - .82) > 1e-6:
        raise ValueError("The refined checkpoint changed the frozen cutoff.")
    previous, scores = None, []
    for _, stamp, frame in base.frames(row):
        result = model.update(frame, stamp)
        if model.next_end != previous and not result.warming:
            scores.append([stamp, result.scene_threat])
        previous = model.next_end
    if [time for time, _ in scores] != [time for time, _ in reference["r3d_scores"]]:
        raise ValueError(f"The refined scorer changed the source time grid: {row['id']}")
    alarms = dict(reference["alarms"])
    for key in ("one", "flex_two"):
        alarms[f"tuned_{key}"] = intervals(scores, reference["duration_s"], model.threshold, key)
    return dict(reference, tuned_scores=scores, alarms=alarms)


def first_overlap(event, alarms):
    a, b = event
    return next((max(a, on) - a for on, off in alarms if max(a, on) < min(b, off)), None)


def summarize(rows, key):
    positive = [r for r in rows if r["label"]]
    normal = [r for r in rows if not r["label"]]
    tp = sum(bool(row["alarms"][key]) for row in positive)
    fp = sum(bool(row["alarms"][key]) for row in normal)
    events = [(row, event) for row in positive for event in row["events"]]
    delays = [first_overlap(event, row["alarms"][key]) for row, event in events]
    paired = [delay - ref for (row, event), delay in zip(events, delays, strict=True)
              if delay is not None and (ref := first_overlap(event, row["alarms"]["one"])) is not None]
    found = [delay for delay in delays if delay is not None]
    normal_seconds = sum(r["duration_s"] for r in normal)
    normal_alarm_count = sum(len(row["alarms"][key]) for row in normal)
    return dict(positive=len(positive), normal=len(normal), tp=tp, fn=len(positive)-tp,
                fp=fp, tn=len(normal)-fp, accuracy=(tp+len(normal)-fp)/len(rows),
                events=len(events), events_overlapped=len(found), normal_seconds=normal_seconds,
                normal_alarm_onsets=normal_alarm_count,
                normal_alarm_onsets_per_hour=normal_alarm_count*3600/normal_seconds if normal_seconds else None,
                median_delay_s=median(found) if found else None,
                paired_events_vs_one=len(paired), paired_median_delay_delta_s=median(paired) if paired else None,
                lost_event_videos_vs_one=sorted({row["id"] for (row, event), delay in zip(events, delays, strict=True)
                                                  if delay is None and first_overlap(event, row["alarms"]["one"]) is not None}),
                videos_without_score=sum(row["standard_ready_s"] is None for row in rows) if key == "standard" else None)


def write_table(path, records, keys):
    columns = ["video", "source_file", "cohort", "publisher_label", "tested_start_s", "tested_duration_s", "labelled_event_source_s"]
    columns += [f"{key}_{metric}" for key in keys for metric in ("alarms_source_s", "missed_events")]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(columns)
        for row in records:
            offset = row["frames"][0] / row["fps"]
            source_root = HERE if row["root"] == "fresh" else REPO / "deneyler/ortam-testi"

            def times(pairs):
                return " | ".join(f"{a + offset:.2f}-{b + offset:.2f}" for a, b in pairs)

            values = [row["id"], (source_root / row["path"]).relative_to(REPO).as_posix(), row["cohort"], "Kavga" if row["label"] else "Normal", round(offset, 2),
                      round(row["duration_s"], 2), times(row["events"])]
            for key in keys:
                alarm = row["alarms"][key]
                values.extend([times(alarm), sum(first_overlap(event, alarm) is None for event in row["events"])])
            writer.writerow(values)


def self_check():
    scores = [[i, v] for i, v in enumerate((.84, .811, .979, .97, .30, .85, .60, .91, .7))]
    assert intervals(scores, 9, .82, "one") == [[0, 1], [2, 4], [5, 6], [7, 8]]
    assert intervals(scores, 9, .82, "strict_two") == [[3, 4]]
    assert intervals(scores, 9, .82, "flex_two") == [[2, 4]]
    assert intervals([[0, .99]], 1, .82, "flex_two") == []
    assert first_overlap([2, 3], [[1, 2], [3, 4]]) is None
    assert first_overlap([2, 3], [[1, 2.5]]) == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuned", type=Path)
    parser.add_argument("--r3d-only", action="store_true")
    args = parser.parse_args()
    self_check()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    manifest_path = HERE / "test-manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    title = "hedefli-egitim" if args.tuned else "esnek-pencere"
    if args.r3d_only:
        title += "-r3d"
    destination = HERE / f"{title}-sonuclari.json"
    keys = [rule for rule in RULES if rule != "standard" or not args.r3d_only]
    if args.tuned:
        keys += ["tuned_one", "tuned_flex_two"]
    with tempfile.TemporaryDirectory(prefix="r3d-reference-") as folder:
        base = load_reference(Path(folder))
        expected = {"ubi_r3d18.pt": base.EXPECTED["ubi_r3d18.pt"]}
        if not args.r3d_only:
            expected["best_model.pth"] = base.EXPECTED["best_model.pth"]
        weights = {name: digest(WEIGHTS / name) for name in expected}
        if weights != expected:
            raise ValueError("The deployed benchmark checkpoints have changed.")
        assert base.settings.target_fps == 12 and base.settings.threat_threshold == .8
        assert base.settings.detect_stride == 2 and base.settings.clip_consecutive == 4 and base.settings.clip_frame_stride == 3
        if args.tuned:
            weights[args.tuned.name] = digest(args.tuned)
        protocol = dict(reference_code=REFERENCE, weights=weights, manifest_sha256=digest(manifest_path),
                        inference_window_s=1.6, step_s=.8, bridge_tolerance=TOLERANCE)
        comparison = None
        if args.tuned:
            frozen_path = HERE / ("esnek-pencere-r3d-sonuclari.json" if args.r3d_only else "esnek-pencere-sonuclari.json")
            frozen = json.loads(frozen_path.read_bytes())
            reference_protocol = dict(protocol, weights=expected)
            if not frozen["complete"] or frozen["protocol"] != reference_protocol:
                raise ValueError("The original comparison must finish on the same frozen manifest first.")
            comparison = {row["sha256"]: row for row in frozen["records"]}
        pipe = None if args.r3d_only or args.tuned else base.get_pipeline()
        if pipe:
            assert pipe.clip is not None and pipe.person_detector.provides_keypoints
        records = []
        if destination.exists():
            prior = json.loads(destination.read_bytes())
            if prior["protocol"] != protocol:
                raise ValueError("Existing results belong to a different experiment.")
            records = prior["records"]
        total = len(manifest["records"])
        for row in manifest["records"][len(records):]:
            observed = (compare_tuned(base, row, args.tuned, comparison[row["sha256"]]) if comparison is not None
                        else score_record(base, row, pipe))
            records.append(observed)
            done = len(records)
            data = dict(protocol=protocol, total=total, complete=done == total, records=records,
                        summary={key: summarize(records, key) for key in keys},
                        cohorts={name: {key: summarize([row for row in records if row["cohort"] == name], key)
                                        for key in keys} for name in dict.fromkeys(row["cohort"] for row in records)})
            write_json(destination, data)
            if done == 1 or done % 10 == 0 or done == total:
                print(f"{done}/{total} {row['id']}", flush=True)
    write_table(HERE / f"{title}-video-tablosu.csv", records, keys)


if __name__ == "__main__":
    main()
