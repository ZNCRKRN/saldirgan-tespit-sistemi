"""Screen score-independent spatial views on the existing R3D-18 alarm benchmark."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from r3d_baslangic_egitimi import BASE_CUT, CHECKPOINT, HERE, read, sha
from r3d_baslangic_son_blok import clip_batches, open_video, write_json


REFERENCE = HERE / "r3d-baslangic-hedefli-egitimi-sonuclari.json"
REGIONS = {"upper_left": (0.0, 0.0), "upper_right": (0.35, 0.0),
           "lower_left": (0.0, 0.35), "lower_right": (0.35, 0.35), "center": (0.175, 0.175)}
CROP_FRACTION = 0.65
LEGACY_CROP_GATE = 0.50


def views(frame, resize):
    height, width = frame.shape[:2]
    h, w = max(1, round(height * CROP_FRACTION)), max(1, round(width * CROP_FRACTION))
    regions = []
    for x, y in REGIONS.values():
        left = min(round(x * width), width - w)
        top = min(round(y * height), height - h)
        regions.append(resize(frame[top:top + h, left:left + w]))
    return np.stack([resize(frame), *regions])


def ubi_samples(project, archive, manifest, benchmark):
    histories = {r["id"]: r for r in read(archive)["records"] if r["split"] == "dogrulama"}
    negatives = []
    for row in benchmark:
        identity = row["id"]
        catalog, archived = manifest[identity], histories[identity]
        fps, span = archived["fps"], archived["span"]
        if (row["sha"] != catalog["sha"] or archived["truth"] != catalog["intervals"]
                or [[a / fps, b / fps] for a, b in archived["truth"]] != row["events"]):
            raise ValueError(f"UBI benchmark identity changed: {identity}")
        cadence = max(1, round(0.8 * fps))
        grid = [(start, (start + span) / fps, score)
                for start, score in zip(archived["starts"], archived["scores"], strict=True) if start % cadence == 0]
        if [t for _, t, _ in grid] != row["times"]:
            raise ValueError(f"UBI benchmark grid changed: {identity}")
        source = dict(id=identity, path=project / "work/veri/ubi-fights" / catalog["path"], sha=row["sha"],
                      label=row["label"], span=span)
        if row["label"]:
            delays = row["rules"]["base"]["event_delays_s"]
            for (start, end), delay in zip(row["events"], delays, strict=True):
                windows = [g for g in grid if start <= g[1] < end and g[1] <= start + 5]
                if ((delay is None or delay > 5) and windows
                        and max(p for _, _, p in windows) < LEGACY_CROP_GATE):
                    yield dict(source, range_s=[start, min(end, start + 5)], windows=windows)
            continue
        peak = max(grid, key=lambda g: g[2])
        start = max(0.0, min(peak[1] - 2.5, row["duration"] - 5.0))
        end = min(start + 5.0, row["duration"])
        windows = [g for g in grid if start <= g[1] <= end]
        negatives.append((peak[2], dict(source, range_s=[start, end], windows=windows)))
    for _, sample in sorted(negatives, key=lambda entry: -entry[0])[:14]:
        yield sample


@torch.inference_mode()
def score_samples(samples, model, device, video):
    mean = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)
    by_source = defaultdict(list)
    for sample in samples:
        by_source[sample["id"]].append(sample)
    for items in by_source.values():
        first = items[0]
        if sha(first["path"]) != first["sha"]:
            raise ValueError(f"Video hash differs: {first['id']}")
        cap = open_video(first["path"])
        try:
            for item in items:
                origin = item["windows"][0][0]
                starts = [s - origin for s, _, _ in item["windows"]]
                scores = []
                if origin == 0 and not cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                    raise ValueError(f"Cannot rewind recording: {item['id']}")
                for batch in clip_batches(cap, starts, item["span"], origin, lambda f: views(f, video.frame_rgb)):
                    count, frames, variants = batch.shape[:3]
                    clips = batch.transpose(0, 2, 5, 1, 3, 4).reshape(count * variants, 3, frames, 112, 112)
                    for chunk in np.array_split(clips, max(1, (len(clips) + 11) // 12)):
                        x = torch.from_numpy(chunk.copy()).to(device).float() / 255
                        scores.extend(model((x - mean) / std).sigmoid().flatten().cpu().tolist())
                scores = np.asarray(scores).reshape(len(starts), len(REGIONS) + 1)
                expected = [p for _, _, p in item["windows"]]
                if not np.isfinite(scores).all() or not np.allclose(scores[:, 0], expected, rtol=0, atol=0.001):
                    raise ValueError(f"Full-frame scores did not reproduce: {item['id']} {item['range_s']}")
                frame_scores = [{"time_s": t, "full": p, "regions": dict(zip(REGIONS, cropped, strict=True))}
                                for (_, t, p), cropped in zip(item["windows"], scores[:, 1:], strict=True)]
                yield {k: v for k, v in item.items() if k not in ("path", "windows", "span")} | {
                    "full_peak": max(expected), "region_peak": float(scores[:, 1:].max()), "scores": frame_scores,
                }
        finally:
            cap.release()


def summary(rows):
    return dict(segments=len(rows), distinct_videos=len({r["id"] for r in rows}),
                full_at_threshold=sum(r["full_peak"] >= BASE_CUT for r in rows),
                region_at_threshold=sum(r["region_peak"] >= BASE_CUT for r in rows),
                new_at_threshold=sum(r["region_peak"] >= BASE_CUT > r["full_peak"] for r in rows),
                median_full_peak=float(np.median([r["full_peak"] for r in rows])),
                median_region_peak=float(np.median([r["region_peak"] for r in rows])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    repo = parser.parse_args().repo.resolve()
    sys.path.insert(0, str(repo / "backend"))
    from app.ml import indoor_video as video

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    checkpoint = repo / "backend/models/ubi_r3d18.pt"
    if sha(checkpoint) != CHECKPOINT:
        raise ValueError("The R3D-18 checkpoint changed.")
    model, device, cutoff = video.load_model(checkpoint, checkpoint.stat().st_mtime_ns)
    if cutoff != BASE_CUT:
        raise ValueError("The baseline threshold changed.")
    catalog = {r["id"]: r for r in map(json.loads, (repo / "ml/veri/egitim_ayrimi_v1.jsonl").read_bytes().splitlines())
               if r["source"] == "UBI"}
    archived = repo.parent / "work/ubi_alarm_deneyi/zaman_skorlari.json"
    reference = read(REFERENCE)
    samples = list(ubi_samples(repo.parent, archived, catalog, reference["ubi"]["records"]))
    if (sum(s["label"] for s in samples), sum(not s["label"] for s in samples)) != (14, 14):
        raise ValueError("The expected 14 missed events and 14 high-score negatives were not found.")
    rows = list(score_samples(samples, model, device, video))
    pos, neg = ([r for r in rows if r["label"] == label] for label in (1, 0))
    result = {"missed_events": summary(pos), "high_score_normals": summary(neg)}
    write_json(HERE / "bagimsiz-bolge-pilot-sonuclari.json", {
        "scope": "UBI development screening. Positive events missed by R3D-18, with all early full-frame scores "
                 "below the previous crop gate. Negative clips selected by their highest unchanged R3D-18 scores. "
                 "No threshold fitted. Segment screening does not measure continuous alarm load.",
        "checkpoint_sha256": CHECKPOINT, "benchmark_sha256": sha(REFERENCE),
        "threshold": cutoff, "previous_crop_gate": LEGACY_CROP_GATE,
        "regions": REGIONS, "crop_fraction": CROP_FRACTION, "summary": result, "records": rows,
    })
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
