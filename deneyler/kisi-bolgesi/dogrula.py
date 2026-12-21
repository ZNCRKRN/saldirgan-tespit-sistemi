"""Check the threshold locked on UBI on recordings from other sources."""

import argparse
from collections import Counter
from pathlib import Path
import sys
import time

import cv2
import torch

from deney import BASE_SHA, HERE, THRESHOLD, digest, read, rescore, write


LOCKED_THRESHOLD = 0.83


def metrics(rows, key, threshold, alarm_intervals):
    matrix = Counter({"tp": 0, "fp": 0, "tn": 0, "fn": 0})
    false_seconds = 0.0
    total_normal_seconds = 0.0
    for row in rows:
        alarms = alarm_intervals(row["starts"], row[key], row["span"], row["fps"], threshold)
        if row["label"]:
            matrix["tp" if alarms else "fn"] += 1
        else:
            matrix["fp" if alarms else "tn"] += 1
            total_normal_seconds += row["frames"] / row["fps"]
            false_seconds += sum(a["end_s"] - a["start_s"] for a in alarms)
    return dict(**matrix, accuracy=(matrix["tp"] + matrix["tn"]) / len(rows),
                false_alarm_seconds=round(false_seconds, 3),
                normal_duration_seconds=round(total_normal_seconds, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_workspace", type=Path)
    args = parser.parse_args()
    work = args.source_workspace / "work"
    repo = args.source_workspace / "kumulatif-ogrenme"
    sys.path.insert(0, str(repo / "ml"))
    from esit_yanlis_alarm import measure
    from ortak_alarm_deneyi import source_grid
    from zaman_olcumu import video
    from app.ml.person_detector import KeypointRCNNDetector

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    checkpoint = repo / "backend/models/ubi_r3d18.pt"
    if digest(checkpoint) != BASE_SHA:
        raise ValueError("Unexpected base model.")
    net, device, base_cut = video.load_model(checkpoint, checkpoint.stat().st_mtime_ns)
    if base_cut != THRESHOLD:
        raise ValueError(f"Unexpected baseline cutoff: {base_cut}")
    detector = KeypointRCNNDetector(score_thr=0.65, max_side=480)

    root = work / "veri/vioperu-50"
    clips = read(root / "manifest.json")["records"]
    prior = read(repo / "ml/veri/vioperu_50_test.json")
    archived = {r["path"]: r for r in prior["records"]}
    if prior["checkpoint_sha"] != BASE_SHA or {r["path"] for r in clips} != archived.keys():
        raise ValueError("Unexpected VioPeru cohort.")
    if Counter(r["label"] for r in clips) != {1: 25, 0: 25}:
        raise ValueError("Unexpected label counts.")
    grenoble = work / "nov24/caviar_holdout"
    caviar = [dict(path=name + ".mpg", label=int(name.startswith("Fight_")))
              for name in read(grenoble / "sources.json")]
    if Counter(r["label"] for r in caviar) != {1: 4, 0: 4}:
        raise ValueError("Unexpected Grenoble cohort.")

    cohorts = {}
    for name, directory, items in (("VioPeru", root, clips), ("CAVIAR_Grenoble", grenoble, caviar)):
        rows = []
        for i, item in enumerate(items, 1):
            path = directory / item["path"]
            sha = digest(path)
            if "sha256" in item and item["sha256"] != sha:
                raise ValueError(f"Archive content changed: {path}")
            grid = source_grid(path)
            start = time.monotonic()
            cap = cv2.VideoCapture(str(path))
            try:
                with torch.inference_mode():
                    scores = [score
                              for batch in video.normalized_batches(cap, grid["starts"], grid["span"], device)
                              for score in net(batch).sigmoid().flatten().tolist()]
            finally:
                cap.release()
            full_seconds = time.monotonic() - start
            if name == "VioPeru":
                old = archived[item["path"]]
                if abs(max(scores) - old["score"]) > 0.001 or (max(scores) >= base_cut) != old["alarm"]:
                    raise ValueError(f"Previous application score did not reproduce: {path}")
            row = dict(id=item["path"], label=item["label"], sha256=sha, **grid, scores=scores)
            start = time.monotonic()
            local = rescore(row, path, net, detector, device, video.frame_rgb)
            rows.append(dict(row, local=local["scores"], local_windows=local["localized"],
                             base_inference_seconds=full_seconds, extra_inference_seconds=time.monotonic()-start))
            if i % 10 == 0 or i == len(items):
                print(name, f"{i}/{len(items)}", flush=True)
        base = metrics(rows, "scores", base_cut, video.alarm_intervals)
        new = metrics(rows, "local", LOCKED_THRESHOLD, video.alarm_intervals)
        cohorts[name] = dict(
            base=base, candidate=new, records=rows,
            comparable_positive_hits=new["tp"] >= base["tp"],
            false_alarm_budget_preserved=new["false_alarm_seconds"] <= base["false_alarm_seconds"],
            false_positive_video_count_preserved=new["fp"] <= base["fp"],
            approximate_extra_inference_seconds=round(sum(r["extra_inference_seconds"] for r in rows),3),
            approximate_baseline_inference_seconds=round(sum(r["base_inference_seconds"] for r in rows),3),
        )
        print(name, base, new, flush=True)

    dev_cache = HERE / ("skorlar-" + digest(HERE / "deney.py")[:12])
    local_by_id = {r["id"]: r for r in (read(p) for p in dev_cache.glob("*.json"))}
    originals = [r for r in read(work / "ubi_alarm_deneyi/zaman_skorlari.json")["records"]
                 if r["split"] == "dogrulama"]
    ubi = measure([dict(r, scores=local_by_id[r["id"]]["scores"]) for r in originals], LOCKED_THRESHOLD)
    print("UBI locked operating point", ubi, flush=True)
    write(HERE / "sabit-esik-dogrulama.json", dict(
        checkpoint=BASE_SHA, candidate_threshold=LOCKED_THRESHOLD, baseline_threshold=base_cut,
        threshold_origin="Round the UBI development matched-alarm cutoff upward to two decimals.",
        scope="Video-level confirmation. VioPeru was not used to choose the rule or threshold; "
              "Grenoble is a previously known camera challenge. Neither supplies timing confirmation here.",
        ubi_development=ubi, evaluations=cohorts
    ))


if __name__ == "__main__":
    main()
