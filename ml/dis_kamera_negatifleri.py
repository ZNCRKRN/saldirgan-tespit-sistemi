"""Measure false alarms on paired views of externally recorded normal scenarios."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import torch

from ilk_egitim import matches

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.ml.indoor_video import analyze


def evaluate(checkpoint, sources, output):
    manifest = json.loads(sources.read_text(encoding="utf8"))
    if manifest["split"] != "external_normal_only":
        raise ValueError("This evaluator expects external negative-only scenarios.")
    known = Path(__file__).parent / "veri/egitim_ayrimi_v1.jsonl"
    excluded = {row["sha"] for row in map(json.loads, known.read_text(encoding="utf8").splitlines())}
    files = manifest["files"]
    hashes = {row["sha"] for row in files}
    if len(hashes) != len(files) or hashes & excluded:
        raise ValueError("Duplicated video or a file already present in the project split.")
    keys = [(r["scene"], r["view"]) for r in files]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Expected exactly one recording per scene and view.")
    views = {}
    for scene, view in keys:
        views.setdefault(scene, set()).add(view)
    if any(pair != {"cor", "front"} for pair in views.values()):
        raise ValueError("Each Lisbon scene must include the corridor and frontal views.")
    digest = hashlib.sha256()
    with checkpoint.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    records = []
    for row in files:
        path = (sources.parent / row["file"]).resolve()
        if not path.is_relative_to(sources.parent.resolve()) or not matches(path, row["sha"]):
            raise ValueError(f"Invalid source video: {row['file']}")
        result = analyze(path, checkpoint)
        records.append(dict(file=row["file"], scene=row["scene"], view=row["view"],
                            peak=result["max_threat_score"], alarm_ranges=len(result["intervals"]),
                            windows=result["processed_frames"], alarm_windows=result["attacker_frames"]))
    false = [r for r in records if r["alarm_windows"]]
    summary = dict(n=len(records), false_videos=len(false), clean=len(records)-len(false),
                   scenes=len({r["scene"] for r in records}), false_scenes=len({r["scene"] for r in false}),
                   normal_ranges=sum(r["alarm_ranges"] for r in records),
                   by_view=dict(Counter(r["view"] for r in false)))
    report = dict(source=manifest["source"], model_sha256=digest.hexdigest(), summary=summary, results=records)
    output.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "sources", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    evaluate(args.checkpoint, args.sources, args.output)
