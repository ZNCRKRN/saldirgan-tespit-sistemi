"""Measure the application's R3D-18 upload path on a frozen environment manifest."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

import cv2
import torch


HERE = Path(__file__).resolve().parent
CHECKPOINT = "45fd0386888fb0385dc3973539a51171921558915678918a8238fe3b6fcfd40f"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def ratio(a, b):
    return a / b if b else None


def summarize(rows):
    counts = Counter((r["label"], r["alarm"]) for r in rows)
    tp, tn, fp, fn = [counts[key] for key in ((1, True), (0, False), (0, True), (1, False))]
    sensitivity, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
    delays = [r["timed_delay_s"] for r in rows if r["timed_delay_s"] is not None]
    timed_count = sum(bool(r["events_s"]) for r in rows)
    normals = [r for r in rows if r["label"] == 0]
    normal_seconds = sum(r["duration_s"] for r in normals)
    alarm_seconds = sum(r["alarm_seconds"] for r in normals)
    return dict(
        videos=len(rows), positive=tp + fn, normal=tn + fp, tp=tp, tn=tn, fp=fp, fn=fn,
        original_recordings=len({r["source_group"] for r in rows if r.get("original_group_known", True)}),
        files_without_original_group=sum(not r.get("original_group_known", True) for r in rows),
        documented_views=len({r["view_group"] for r in rows if r["view_group"]}),
        files_without_view_id=sum(not r["view_group"] for r in rows),
        accuracy=ratio(tp + tn, len(rows)), sensitivity=sensitivity, specificity=specificity,
        balanced_accuracy=(sensitivity + specificity) / 2 if tp + fn and tn + fp else None,
        precision=ratio(tp, tp + fp), f1=ratio(2 * tp, 2 * tp + fp + fn),
        timed_hits=len(delays), timed_positive_clips=timed_count,
        median_timed_delay_s=median(delays) if delays else None,
        normal_observation_s=round(normal_seconds, 3), normal_alarm_s=round(alarm_seconds, 3),
        normal_alarm_s_per_hour=ratio(round(alarm_seconds, 3), normal_seconds / 3600),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--manifest", type=Path, default=HERE / "ortam-manifest.json")
    parser.add_argument("--output", type=Path, default=HERE / "ortam-sonuclari.json")
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / "backend"))
    from app.ml import indoor_video

    manifest = load(args.manifest)
    records = manifest["records"]
    sizes = Counter(r["environment"] for r in records)
    if set(sizes.values()) != {50}:
        raise ValueError(f"Expected exactly 50 clips in every benchmark environment: {sizes}")
    for field in ("id", "sha256"):
        if len({r[field] for r in records}) != len(records):
            raise ValueError(f"Duplicate identities in {field}.")
    checkpoint = args.repo / "backend/models/ubi_r3d18.pt"
    if sha(checkpoint) != CHECKPOINT:
        raise ValueError("R3D-18 benchmark checkpoint changed.")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows = []
    for index, item in enumerate(records, 1):
        path = args.manifest.parent / item["path"]
        if sha(path) != item["sha256"]:
            raise ValueError(f"Clip hash changed: {item['id']}")
        if not item["label"] and item["events_s"]:
            raise ValueError(f"Normal clip has positive timing labels: {item['id']}")
        outcome = indoor_video.analyze(path, checkpoint)
        if outcome["threshold"] != .82:
            raise ValueError("R3D-18 alarm threshold changed.")
        first = outcome["first_alert_window"]
        duration = item["duration_s"]
        if any(not 0 <= a < b <= duration + .001 for a, b in item["events_s"]):
            raise ValueError(f"Invalid time label: {item['id']}")
        # The route exposes merged intervals. Use only the first completed alarm
        # for timing, which is observable without reconstructing intervals.
        completed = first["end_s"] if first else None
        delay = next((completed - lo for lo, hi in item["events_s"]
                      if completed is not None and lo <= completed <= hi), None)
        rows.append(dict(
            item, alarm=first is not None, timed_delay_s=delay,
            alarm_seconds=sum(x["end_s"] - x["start_s"] for x in outcome["intervals"]),
            application_output=outcome,
        ))
        if index % 10 == 0:
            print(f"{index}/{len(records)}", flush=True)
    summary = {name: summarize([r for r in rows if r["environment"] == name]) for name in sizes}
    save(args.output, dict(
        model="R3D-18", mode="indoor", threshold=.82, checkpoint_sha256=CHECKPOINT,
        implementation_sha256=sha(Path(indoor_video.__file__)), manifest_sha256=sha(args.manifest),
        timing_definition="First completed application alarm inside a reviewed positive interval. Unannotated positive clips are excluded from this denominator.",
        summary=summary, aggregate=summarize(rows), records=rows,
    ))
    print(json.dumps(summary, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
