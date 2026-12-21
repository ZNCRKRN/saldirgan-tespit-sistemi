"""Check whether causal person tracks expose usable evidence around fight onsets."""

import argparse
from collections import deque
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from r3d_baslangic_egitimi import HERE, read, sha
from r3d_baslangic_son_blok import open_video, source_external, write_json


REFERENCE = HERE / "r3d-baslangic-hedefli-egitimi-sonuclari.json"
SINGLE_MOTION_REPORT = HERE / "kisi-hareketi-pilot-sonuclari.json"
SAMPLE_HZ = 4
CONTEXT_S = 1.6
POINT_CONFIDENCE = 0.8
SEQUENCE_S = 1.25
SEQUENCE_FIELDS = ("reciprocal_arms", "reciprocal_arms_with_body_change")


@dataclass
class Person:
    box: np.ndarray
    points: np.ndarray
    track: int = -1

    @property
    def center(self):
        return (self.box[:2] + self.box[2:]) / 2

    @property
    def height(self):
        return self.box[3] - self.box[1]

    def torso(self):
        points = self.points[[5, 6, 11, 12]]
        known = points[points[:, 2] >= POINT_CONFIDENCE, :2]
        return known.mean(0) if len(known) >= 2 else None


def people_in(frame, detector):
    found = sorted(detector.detect(frame), key=lambda person: -person.score)[:8]
    return [
        Person(np.array((b.x, b.y, b.x + b.w, b.y + b.h)),
               np.asarray([(k.x, k.y, k.confidence) for k in p.keypoints]))
        for p in found if (b := p.bbox).h >= 16 and b.w >= 8 and len(p.keypoints) == 17
    ]


def associate(previous, current, next_id):
    distances = np.full((len(previous), len(current)), 10.0)
    for i, before in enumerate(previous):
        for j, after in enumerate(current):
            height = (before.height + after.height) / 2
            distance = np.linalg.norm(before.center - after.center) / height
            scale = min(before.height, after.height) / max(before.height, after.height)
            if scale >= 0.55 and distance <= 0.65:
                distances[i, j] = distance + 0.25 * (1 - scale)
    for i, j in zip(*linear_sum_assignment(distances), strict=True):
        if distances[i, j] < 10:
            current[j].track = previous[i].track
    for person in current:
        if person.track < 0:
            person.track = next_id
            next_id += 1
    return next_id


def arm_evidence(before, after, other_before, other_after, dt):
    old_torso, new_torso = other_before.torso(), other_after.torso()
    if old_torso is None or new_torso is None:
        return None
    old_points, new_points = before.points[9:11], after.points[9:11]
    valid = (old_points[:, 2] >= POINT_CONFIDENCE) & (new_points[:, 2] >= POINT_CONFIDENCE)
    if not valid.any():
        return None
    height = (other_before.height + other_after.height) / 2
    old_distance = np.linalg.norm(old_points[valid, :2] - old_torso, axis=1) / height
    new_distance = np.linalg.norm(new_points[valid, :2] - new_torso, axis=1) / height
    proximity = np.clip(1.0 - new_distance / 0.65, 0, 1)
    closing_speed = np.maximum(0, old_distance - new_distance) / dt
    return float((proximity * closing_speed).max())


def sequence_evidence(history):
    """Measure reciprocal approaches and closing/reopening of a tracked pair."""
    directions = [[sample[direction] for sample in history if sample[direction] is not None]
                  for direction in (2, 3)]
    if min(map(len, directions)) < 2:
        return None
    reciprocal = min(max(directions[0]), max(directions[1]))
    distances = [sample[1] for sample in history]
    distances = np.median(np.lib.stride_tricks.sliding_window_view(distances, 3), axis=1)
    changes = np.diff(distances)
    closing = float(np.maximum(0, -changes).sum())
    reopening = float(np.maximum(0, changes).sum())
    body_change = min(closing, reopening)
    combined = float(reciprocal * (0.5 + 0.5 * min(body_change / 0.25, 1.0)))
    return dict(reciprocal_arms=reciprocal, reciprocal_arms_with_body_change=combined,
                closing=closing, reopening=reopening, start_s=history[0][0], end_s=history[-1][0])


def inspect_segment(cap, first, start, end, fps, detector, sequences=False):
    target = first + int(np.ceil(start * fps - 1e-8))
    stop = first + int(np.ceil(end * fps - 1e-8))
    begin = max(first, target - round(CONTEXT_S * fps))
    step = max(1, round(fps / SAMPLE_HZ))
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, begin):
        raise ValueError(f"Could not seek to frame {begin}")
    prior, streaks, next_id = [], {}, 0
    sample_count = pair_count = pose_count = two_people = 0
    best = None
    track_history, sequence_best, sequence_samples = {}, {}, 0
    history_length = max(5, round(SEQUENCE_S * fps / step) + 1)
    for index in range(begin, stop):
        if not cap.grab():
            raise ValueError(f"Could not read frame {index} before {stop}")
        if (index - begin) % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            raise ValueError(f"Could not decode frame {index}")
        current = people_in(frame, detector)
        next_id = associate(prior, current, next_id)
        before = {p.track: p for p in prior}
        active, arm_scores, histories, sequence_scores = {}, [], {}, []
        for a, b in combinations(current, 2):
            height = (a.height + b.height) / 2
            distance = np.linalg.norm(a.center - b.center) / height
            if distance > 1.2:
                continue
            left, right = sorted((a, b), key=lambda person: person.track)
            pair = (left.track, right.track)
            active[pair] = streaks.get(pair, 0) + 1
            motions = (None, None)
            if active[pair] >= 3 or (sequences and active[pair] >= 2):
                motions = tuple(arm_evidence(before[p.track], p, before[q.track], q, step / fps)
                                for p, q in ((left, right), (right, left)))
                if active[pair] >= 3:
                    arm_scores.extend(value for value in motions if value is not None)
            if sequences:
                history = track_history.get(pair, deque(maxlen=history_length))
                history.append(((index - first) / fps, distance, *motions))
                histories[pair] = history
                if len(history) == history_length and index >= target:
                    metrics = sequence_evidence(history)
                    if metrics is not None:
                        sequence_scores.append(metrics)
        if index >= target:
            sample_count += 1
            two_people += len(current) >= 2
            pair_count += max(active.values(), default=0) >= 3
            pose_count += bool(arm_scores)
            if arm_scores:
                best = max(arm_scores) if best is None else max(best, *arm_scores)
            if sequence_scores:
                sequence_samples += 1
                for field in SEQUENCE_FIELDS:
                    top = max(sequence_scores, key=lambda metrics: metrics[field])
                    if field not in sequence_best or top[field] > sequence_best[field][field]:
                        sequence_best[field] = top
        prior, streaks = current, active
        track_history = histories
    result = dict(samples=sample_count, two_people_samples=two_people, persistent_pair_samples=pair_count,
                  usable_pose_samples=pose_count, peak_arm_approach=best)
    if sequences:
        result.update(sequence_samples=sequence_samples, strongest_sequence=sequence_best)
    return result


def normal_segment(row, times, scores, width=5.0):
    duration = row["duration"]
    peak = times[int(np.argmax(scores))]
    start = max(0.0, min(peak - width / 2, duration - width))
    return start, min(start + width, duration)


def pilot_inventory(project, baseline, archive, catalog):
    recorded = {r["id"]: r for r in read(archive)["records"] if r["split"] == "dogrulama"}
    ubi_root = project / "work/veri/ubi-fights"
    normal = []
    for row in baseline["ubi"]["records"]:
        source, saved = catalog[row["id"]], recorded[row["id"]]
        if source["sha"] != row["sha"] or saved["truth"] != source["intervals"]:
            raise ValueError(f"Benchmark identity differs: {row['id']}")
        fps = saved["fps"]
        item = dict(row, suite="ubi", path=ubi_root / source["path"], fps=fps, first=0)
        if row["label"]:
            yield dict(item, segments=[(a, min(b, a + 5)) for a, b in row["events"]])
            continue
        step = max(1, round(0.8 * fps))
        scores = [v for start, v in zip(saved["starts"], saved["scores"], strict=True) if start % step == 0]
        normal.append((max(scores), item, [normal_segment(item, row["times"], scores)]))
    for _, item, segments in sorted(normal, reverse=True, key=lambda entry: entry[0])[:12]:
        yield dict(item, segments=segments)
    for row, benchmark in zip(source_external(), baseline["external"]["records"], strict=True):
        if any(row[k] != benchmark[k] for k in ("id", "sha", "events", "times")):
            raise ValueError(f"External benchmark identity differs: {row['id']}")
        fps = row["span"] / 1.6
        segments = [(a, min(b, a + 5)) for a, b in row["events"]] or [
            normal_segment(row, row["times"], row["baseline"])
        ]
        yield dict(benchmark, path=row["path"], first=row["first"], fps=fps,
                   suite="external", segments=segments)


def stats(rows):
    peaks = [r["peak_arm_approach"] for r in rows if r["peak_arm_approach"] is not None]
    return dict(segments=len(rows), two_people=sum(r["two_people_samples"] > 0 for r in rows),
                persistent_pair=sum(r["persistent_pair_samples"] > 0 for r in rows), usable_pose=len(peaks),
                median_peak_arm_approach=float(np.median(peaks)) if peaks else None)


def pairwise_rank(positives, normals, get_score):
    pos, neg = ([get_score(r) for r in rows if get_score(r) is not None] for rows in (positives, normals))
    if not pos or not neg:
        return None
    diffs = np.subtract.outer(pos, neg)
    return float(np.mean((diffs > 0) + 0.5 * (diffs == 0)))


def sequence_summary(records, missed, normals):
    prior = read(SINGLE_MOTION_REPORT)["records"]
    keys = ("id", "sha", "suite", "label", "start_s", "end_s", "base_delay_s", "samples")
    if any(any(old[k] != new[k] for k in keys) for old, new in zip(prior, records, strict=True)):
        raise ValueError("The single-motion and sequence pilot samples differ.")
    max_single_delta = max((abs(old["peak_arm_approach"] - new["peak_arm_approach"])
                            for old, new in zip(prior, records, strict=True)
                            if old["peak_arm_approach"] is not None and new["peak_arm_approach"] is not None), default=0)
    if max_single_delta > 0.02 or any((old["peak_arm_approach"] is None) != (new["peak_arm_approach"] is None)
                                       for old, new in zip(prior, records, strict=True)):
        raise ValueError("The previous single-motion results did not reproduce.")
    paired_missed, paired_normal = ([r for r in rows if r["sequence_samples"] and r["peak_arm_approach"] is not None]
                                  for rows in (missed, normals))
    matched = {"missed_events": len(paired_missed), "normal_segments": len(paired_normal),
               "single_arm_approach_rank": pairwise_rank(paired_missed, paired_normal,
                                                        lambda r: r["peak_arm_approach"])}
    for field in SEQUENCE_FIELDS:
        matched[field + "_rank"] = pairwise_rank(paired_missed, paired_normal,
                                                  lambda r: r["strongest_sequence"][field][field])
    return dict(sequences_available={"missed_events": sum(bool(r["sequence_samples"]) for r in missed),
                                    "normal_segments": sum(bool(r["sequence_samples"]) for r in normals)},
                matched_sample_comparison=matched, single_motion_report_sha256=sha(SINGLE_MOTION_REPORT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--sequences", action="store_true", help="Compare continuous pair motion on the same clips.")
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo / "backend"))
    from app.ml.person_detector import KeypointRCNNDetector

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError("This multi-frame pose pilot needs the local CUDA device.")
    detector = KeypointRCNNDetector(score_thr=0.65, max_side=480)
    split_path = repo / "ml/veri/egitim_ayrimi_v1.jsonl"
    catalog = {r["id"]: r for r in map(json.loads, split_path.read_bytes().splitlines()) if r["source"] == "UBI"}
    archive = repo.parent / "work/ubi_alarm_deneyi/zaman_skorlari.json"
    benchmark = read(REFERENCE)
    inventory = list(pilot_inventory(repo.parent, benchmark, archive, catalog))
    records = []
    started = time.perf_counter()
    for idx, item in enumerate(inventory, 1):
        if sha(item["path"]) != item["sha"]:
            raise ValueError(f"Recording hash changed: {item['id']}")
        cap = open_video(item["path"])
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps <= 0 or abs(fps - item["fps"]) > 0.35:
                raise ValueError(f"Recording time base changed: {item['id']}")
            for i, (start, end) in enumerate(item["segments"]):
                measured = inspect_segment(cap, item["first"], start, end, fps, detector, args.sequences)
                delay = item["rules"]["base"]["event_delays_s"][i] if item["label"] else None
                records.append(dict(id=item["id"], sha=item["sha"], suite=item["suite"], label=item["label"],
                                    start_s=start, end_s=end, base_delay_s=delay, **measured))
        finally:
            cap.release()
        print(f"{idx}/{len(inventory)} recordings processed ({len(records)} segments)", flush=True)

    positives = [r for r in records if r["label"]]
    normals = [r for r in records if not r["label"]]
    missed = [r for r in positives if r["base_delay_s"] is None or r["base_delay_s"] > 5]
    summary = {"all_events": stats(positives), "missed_in_first_5s": stats(missed), "hard_normal": stats(normals),
               "pose_available_pairwise_rank": pairwise_rank(missed, normals, lambda r: r["peak_arm_approach"])}
    output = SINGLE_MOTION_REPORT
    if args.sequences:
        summary["pair_sequences"] = sequence_summary(records, missed, normals)
        summary["pair_sequences"]["history_target_s"] = SEQUENCE_S
        output = HERE / "kisi-hareket-dizisi-sonuclari.json"
    write_json(output, {
        "scope": "Feasibility screen on reviewed development and external pilot recordings. Positive segments use "
                 "labelled onsets. Normal segments use R3D-18 peak windows. These sampled results are not end-to-end alarm rates.",
        "benchmark_sha256": sha(REFERENCE), "detector": detector.name, "sample_hz": SAMPLE_HZ,
        "elapsed_s": time.perf_counter() - started, "summary": summary, "records": records,
    })
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
