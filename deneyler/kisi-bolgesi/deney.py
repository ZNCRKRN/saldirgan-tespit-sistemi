"""Test a second R3D-18 view cropped around a close person pair."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import torch


HERE = Path(__file__).resolve().parent
FLOOR = 0.50
THRESHOLD = 0.82
BASE_SHA = "45fd0386888fb0385dc3973539a51171921558915678918a8238fe3b6fcfd40f"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def pair_crop(detections, shape):
    pairs = []
    for first, second in itertools.combinations(detections, 2):
        a, b = first.bbox, second.bbox
        if min(a.h, b.h) < max(a.h, b.h) * 0.60:
            continue
        height = (a.h + b.h) / 2
        if height <= 0:
            continue
        distance = math.hypot(a.x + a.w / 2 - b.x - b.w / 2,
                              a.y + a.h / 2 - b.y - b.h / 2) / height
        if distance <= 0.95:
            pairs.append((distance, -(first.score + second.score), a, b))
    if not pairs:
        return None
    _, _, a, b = min(pairs, key=lambda pair: pair[:2])
    h, w = shape[:2]
    x0, y0 = min(a.x, b.x), min(a.y, b.y)
    x1, y1 = max(a.x + a.w, b.x + b.w), max(a.y + a.h, b.y + b.h)
    wide, tall = x1 - x0, y1 - y0
    pad_x, pad_y = round(wide * 0.35), round(tall * 0.35)
    x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    x1, y1 = min(w, x1 + pad_x), min(h, y1 + pad_y)
    area = (x1 - x0) * (y1 - y0)
    if min(x1 - x0, y1 - y0) < 16 or area > 0.65 * h * w:
        return None
    return x0, y0, x1, y1


def sparse_clips(path, starts, span):
    offsets = np.rint(np.linspace(0, span - 1, 16)).astype(int).tolist()
    requested = {start + offset for start in starts for offset in offsets}
    capture = cv2.VideoCapture(str(path))
    current = -1
    frames = {}
    try:
        for start in starts:
            frames = {index: frame for index, frame in frames.items() if index >= start}
            while current < start + span - 1:
                if not capture.grab():
                    raise ValueError(f"Could not read frame {current + 1}: {path}")
                current += 1
                if current in requested:
                    ok, frame = capture.retrieve()
                    if not ok:
                        raise ValueError(f"Could not decode frame {current}: {path}")
                    frames[current] = frame
            yield [frames[start + offset] for offset in offsets]
    finally:
        capture.release()


@torch.inference_mode()
def rescore(row, path, net, detector, device, frame_rgb):
    chosen = [i for i, score in enumerate(row["scores"]) if score >= FLOOR]
    crops = [None] * len(chosen)
    cutouts, full = [], []
    deltas = []
    mean = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)

    def logits(clips):
        x = torch.from_numpy(np.stack(clips)).to(device).permute(0, 4, 1, 2, 3).contiguous().float() / 255
        return net((x - mean) / std).flatten()

    for j, clip in enumerate(sparse_clips(path, [row["starts"][i] for i in chosen], row["span"])):
        image = clip[8]
        bounds = pair_crop(detector.detect(image), image.shape)
        full.append(np.stack([frame_rgb(frame) for frame in clip]))
        if bounds is not None:
            x0, y0, x1, y1 = bounds
            cutouts.append((len(full) - 1, j, np.stack([frame_rgb(frame[y0:y1, x0:x1]) for frame in clip])))
        if len(full) == 6 or j == len(chosen) - 1:
            before = logits(full)
            archived = row["scores"]
            indices = chosen[j + 1 - len(full):j + 1]
            deltas.extend(abs(old - current) for old,current in
                          zip((archived[i] for i in indices), before.sigmoid().tolist(), strict=True))
            if cutouts:
                local = logits([clip_array for _, _, clip_array in cutouts])
                for (batch_index, clip_index, _), crop_logit in zip(cutouts, local, strict=True):
                    crops[clip_index] = dict(cropped=crop_logit.sigmoid().item(),
                                             combined=((before[batch_index] + crop_logit) / 2).sigmoid().item())
            full.clear()
            cutouts.clear()
    max_delta = max(deltas, default=0)
    if max_delta > 0.001:
        raise ValueError(f"Reproduced scores differ by {max_delta}: {path}")
    scores = row["scores"].copy()
    for i, crop in zip(chosen, crops, strict=True):
        if crop is not None:
            scores[i] = crop["combined"]
    return dict(id=row["id"], scores=scores, rescored=len(chosen), localized=sum(c is not None for c in crops),
                max_delta=max_delta, details=[dict(start=row["starts"][i], full=row["scores"][i], **crop)
                                               for i,crop in zip(chosen,crops,strict=True) if crop is not None])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_workspace", type=Path)
    args = parser.parse_args()
    work = args.source_workspace / "work"
    repo = args.source_workspace / "kumulatif-ogrenme"
    sys.path.insert(0, str(repo / "ml"))
    from esit_yanlis_alarm import measure, select_threshold
    from ortak_alarm_deneyi import group_metrics, source_grid
    from zaman_olcumu import video
    from app.ml.person_detector import KeypointRCNNDetector

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    checkpoint = repo / "backend/models/ubi_r3d18.pt"
    if digest(checkpoint) != BASE_SHA:
        raise ValueError("Unexpected base model.")
    net, device, threshold = video.load_model(checkpoint, checkpoint.stat().st_mtime_ns)
    if threshold != THRESHOLD:
        raise ValueError("Unexpected production cutoff.")
    detector = KeypointRCNNDetector(score_thr=0.65, max_side=480)
    manifest_path = repo / "ml/veri/egitim_ayrimi_v1.jsonl"
    manifest = {r["id"]: r for r in map(json.loads, manifest_path.read_text(encoding="utf-8").splitlines())}
    archive = read(work / "ubi_alarm_deneyi/zaman_skorlari.json")
    dev = [r for r in archive["records"] if r["split"] == "dogrulama"]
    expected = {r["id"] for r in manifest.values()
                if r["source"] == "UBI" and r["split"] == "dogrulama" and r["indoor_fixed"]}
    if len(dev) != 59 or {r["id"] for r in dev} != expected:
        raise ValueError("Wrong UBI evaluation cohort.")
    cache = HERE / ("skorlar-" + digest(Path(__file__))[:12])
    cache.mkdir(exist_ok=True)

    def cached(row, path):
        item = manifest[row["id"]]
        if digest(path) != item["sha"]:
            raise ValueError(f"Unexpected recording: {path}")
        out = cache / (item["sha"] + ".json")
        if out.is_file():
            return read(out)
        result = rescore(row, path, net, detector, device, video.frame_rgb)
        write(out, result)
        return result

    results = []
    for i,row in enumerate(dev, 1):
        results.append(cached(row, work / "veri/ubi-fights" / manifest[row["id"]]["path"]))
        if i % 5 == 0 or i == len(dev):
            print(f"UBI recordings scored: {i}/{len(dev)}", flush=True)
    changed = [dict(row, scores=new["scores"]) for row,new in zip(dev,results,strict=True)]
    original = measure(dev, THRESHOLD)
    if (original["intervals_with_completed_alarm"], original["normal_alarm_seconds"]) != (8, 41.6):
        raise ValueError("Archived operating point did not reproduce.")
    primary = measure(changed, THRESHOLD)
    matched_threshold, _ = select_threshold(changed, original["false_alarm_seconds_per_hour"])
    # Screening uses 0.50, so an operating point below that value is unsupported.
    matched = measure(changed, max(FLOOR, matched_threshold))
    print("UBI", json.dumps(dict(baseline=original, local=primary, matched=matched)), flush=True)
    sources = {}
    for source in ("AIRTLab", "SCFD"):
        rows, rescored = [], []
        for item in manifest.values():
            if item["split"] != "dogrulama" or item["source"] != source:
                continue
            path = work / item["path"]
            grid = source_grid(path)
            capture = cv2.VideoCapture(str(path))
            try:
                with torch.inference_mode():
                    scores = [
                        score for batch in video.normalized_batches(capture, grid["starts"], grid["span"], device)
                        for score in net(batch).sigmoid().flatten().tolist()
                    ]
            finally:
                capture.release()
            row = dict(item, **grid, scores=scores)
            rows.append(row)
            rescored.append(dict(row, scores=cached(row, path)["scores"]))
        sources[source] = {name: group_metrics(values, THRESHOLD)
                           for name,values in (("baseline",rows),("local",rescored))}
        print(source, sources[source], flush=True)

    counts = Counter()
    for row, result in zip(dev, results, strict=True):
        tag = "positive" if row["truth"] else "normal"
        counts[tag + "_candidates"] += result["rescored"]
        counts[tag + "_with_local_view"] += result["localized"]
    gates = dict(more_events=primary["intervals_with_completed_alarm"] > original["intervals_with_completed_alarm"],
                 false_alarm_preserved=primary["normal_alarm_seconds"] <= original["normal_alarm_seconds"],
                 positive_videos_preserved=primary["positive_videos_with_alarm"] >= original["positive_videos_with_alarm"],
                 other_sources_preserved=all(v["local"]["tp"] >= v["baseline"]["tp"]
                                             and v["local"]["fp"] <= v["baseline"]["fp"] for v in sources.values()))
    write(HERE / "sonuclar.json", dict(
        scope="Development only. Fixed score rule; no tuning on UBI or VioPeru.",
        method="Score clips above full-frame probability 0.50 in a fixed crop around the nearest qualifying person pair. "
               "Average global and crop logits; use global score when the pair is unavailable.",
        checkpoint=BASE_SHA, manifest=digest(manifest_path), primary_threshold=THRESHOLD,
        ubi=dict(baseline=original, baseline_070=measure(dev,0.70), local=primary,
                 matched_alarm_budget_diagnostic=matched, windows=sum(len(r["starts"]) for r in dev),
                 **counts),
        other_development_sources=sources, gates=gates,
        action="independent_confirmation" if all(gates.values()) else "retain_original",
    ))


if __name__ == "__main__":
    main()
