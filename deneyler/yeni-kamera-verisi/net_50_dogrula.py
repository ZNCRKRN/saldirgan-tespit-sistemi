"""Compare the established upload detector and fixed candidate on 50 clear indoor clips."""

import argparse
from collections import Counter
from pathlib import Path
import statistics
import sys
import time

import cv2
import torch

from veri_katkisi import Backbones, HERE, apply_head, confirmation_scores, digest, mvit, read, write


def summarize(records, method):
    confusion = Counter({"tp": 0, "tn": 0, "fp": 0, "fn": 0})
    delays = []
    for row in records:
        result = row[method]
        if row["label"]:
            confusion["tp" if result["alarm"] else "fn"] += 1
            if result["delay_seconds"] is not None:
                delays.append(result["delay_seconds"])
        else:
            confusion["fp" if result["alarm"] else "tn"] += 1
    normals = [row for row in records if row["label"] == 0]
    return dict(**confusion, accuracy=(confusion["tp"] + confusion["tn"]) / len(records),
                timed_positive_hits=len(delays), positive_videos=confusion["tp"] + confusion["fn"],
                median_timed_delay_seconds=statistics.median(delays) if delays else None,
                normal_alarm_seconds=round(sum(r[method]["alarm_seconds"] for r in normals), 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    repo = args.project / "kumulatif-ogrenme"
    sys.path.insert(0, str(repo / "ml"))
    from ortak_alarm_deneyi import source_grid
    from zaman_olcumu import video

    manifest_path = HERE / "net-50-manifest.json"
    manifest = read(manifest_path)["records"]
    identities = {r["source_sha256"] for r in manifest}
    if Counter(r["label"] for r in manifest) != {0: 25, 1: 25} or len(identities) != 50:
        raise ValueError("The benchmark must contain 25 positive and 25 normal unique source videos.")
    prior = read(HERE / "veri-katkisi-sonuclari.json")
    cut = prior["arms"]["A_original_only"]["threshold"]
    head = read(HERE / "veri-katkisi-adaylari.json")["heads"]["A_original_only"]
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    backbones = Backbones(repo, video)

    def decisions(grid, scores, cutoff, truth):
        alarms = video.alarm_intervals(grid["starts"], scores, grid["span"], grid["fps"], cutoff)
        ends = [start + grid["span"] for start, score in zip(grid["starts"], scores, strict=True)
                if score >= cutoff]
        delays = [(end - truth[0]) / grid["fps"] for end in ends if truth and truth[0] <= end <= truth[1]]
        return dict(alarm=bool(alarms), peak=max(scores), delay_seconds=min(delays, default=None),
                    first_output_seconds=ends[0] / grid["fps"] if ends else None,
                    alarm_seconds=sum(a["end_s"] - a["start_s"] for a in alarms), intervals=alarms)

    start = time.monotonic()
    results = []
    for i, item in enumerate(manifest, 1):
        path = HERE / item["path"]
        if digest(path) != item["sha256"]:
            raise ValueError(f"Benchmark clip changed: {path}")
        grid = source_grid(path)
        truth = item["event_frames"]
        if bool(truth) != bool(item["label"]) or truth and not 0 <= truth[0] < truth[1] <= grid["frames"]:
            raise ValueError(f"Invalid event label for {path}")
        raw = backbones.base_scores(grid, path, item["sha256"])
        if i in (1, 26):
            deployed = video.analyze(path, repo / "backend/models/ubi_r3d18.pt")
            if (deployed["first_alert_window"] is not None) != (max(raw) >= mvit.BASE_CUT):
                raise ValueError(f"Established upload inference differs: {path}")
        prepared = backbones.prepare(dict(grid, scores=raw), path, item["sha256"])
        fused = confirmation_scores(apply_head(prepared, head))["scores"]
        results.append(dict(
            id=item["id"], source=item["source"], label=item["label"], event_frames=truth,
            duration_seconds=grid["frames"] / grid["fps"],
            r3d18=decisions(grid, raw, mvit.BASE_CUT, truth),
            mvit_confirmed=decisions(grid, fused, cut, truth),
        ))
        if i % 10 == 0:
            print(f"{i}/50", flush=True)
    summary = {method: summarize(results, method) for method in ("r3d18", "mvit_confirmed")}
    by_source = {source: {method: summarize([r for r in results if r["source"] == source], method)
                         for method in summary} for source in sorted({r["source"] for r in results})}
    write(HERE / "net-50-sonuclari.json", dict(
        scope="Visually selected clear indoor clips for a basic recognition check. Includes staged recordings. "
              "Some source recordings were used in prior benchmarks. No cutoff was selected on this cohort.",
        manifest_sha256=digest(manifest_path), runtime_seconds=round(time.monotonic() - start, 2),
        thresholds=dict(r3d18=mvit.BASE_CUT, mvit_confirmed=cut),
        summary=summary, by_source=by_source, records=results,
    ))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
