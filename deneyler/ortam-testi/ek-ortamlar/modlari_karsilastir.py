"""Compare the current standard upload route and R3D-18 on identical source files."""

import argparse
import asyncio
from collections import Counter
import os
from pathlib import Path
import sys
import tempfile

import cv2
import torch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ortam_olc import load, ratio, save, sha


RESNET_SHA = "a843a321740be002f48945e8880dcc1fa0852dd8a1da43d08d941c4bd124742c"


def metrics(rows, key):
    counts = Counter((r["label"], r[key]) for r in rows)
    tp, tn, fp, fn = [counts[k] for k in ((1, True), (0, False), (0, True), (1, False))]
    sensitivity, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, accuracy=ratio(tp + tn, len(rows)),
                sensitivity=sensitivity, specificity=specificity,
                balanced_accuracy=(sensitivity + specificity) / 2 if tp + fn and tn + fp else None)


def compare(rows):
    pairs = Counter((r["standard_alarm"] == bool(r["label"]), r["r3d_alarm"] == bool(r["label"])) for r in rows)
    return dict(videos=len(rows), standard=metrics(rows, "standard_alarm"), r3d=metrics(rows, "r3d_alarm"),
                corrected_from_standard=pairs[False, True], worsened_from_standard=pairs[True, False])


async def run_suite(paths, benchmark, args):
    from fastapi import UploadFile
    from app.config import settings
    from app.database import SessionLocal, engine, init_db
    from app.ml.pipeline import get_pipeline
    from app.routers.stream import analyze_video

    if settings.threat_threshold != .80 or not settings.motion_gate or settings.min_persons_for_alarm != 2:
        raise ValueError("Standard-mode settings changed since the preceding benchmarks.")
    init_db()
    pipeline = get_pipeline()
    if pipeline.clip is None or not getattr(pipeline.person_detector, "provides_keypoints", False):
        raise ValueError("Expected a loaded ResNet50–BiLSTM and Keypoint R-CNN.")
    records = []
    try:
        for i, (item, candidate) in enumerate(zip(paths, benchmark, strict=True), 1):
            file = args.manifest.parent / item["path"]
            if item["id"] != candidate["id"] or sha(file) != item["sha256"] or item["sha256"] != candidate["sha256"]:
                raise ValueError(f"The two modes must use identical test files: {file}")
            with file.open("rb") as stream, SessionLocal() as db:
                answer = await analyze_video(UploadFile(filename=file.name, file=stream), camera_id=None, db=db)
            row = dict(id=item["id"], environment=item["environment"], staged=item["staged"], label=item["label"],
                       sha256=item["sha256"], standard_alarm=bool(answer["attacker_frames"]),
                       r3d_alarm=bool(candidate["alarm"]), standard_output=answer)
            records.append(row)
            if i % 20 == 0:
                print(f"Standard upload {i}/{len(paths)}", flush=True)
        return records
    finally:
        engine.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE.parent / "ortam-manifest.json")
    parser.add_argument("--indoor-results", type=Path, default=HERE.parent / "ortam-sonuclari.json")
    parser.add_argument("--output", type=Path, default=HERE / "ortam-uygulama-karsilastirmasi.json")
    args = parser.parse_args()
    backend = HERE.parents[2] / "backend"
    if sha(backend / "models/best_model.pth") != RESNET_SHA:
        raise ValueError("The standard application checkpoint differs from the documented version.")
    sys.path.insert(0, str(backend))
    previous = load(args.indoor_results)
    manifest_hash = sha(args.manifest)
    if previous["manifest_sha256"] != manifest_hash or previous["threshold"] != .82:
        raise ValueError("R3D-18 benchmark and manifest do not match.")
    paths = load(args.manifest)["records"]
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    scratch = HERE / "onizleme"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="standard-app-", dir=scratch) as storage:
        folder = Path(storage)
        os.environ.update(STORAGE_DIR=str(folder), UPLOAD_DIR=str(folder / "uploads"),
                          SNAPSHOT_DIR=str(folder / "snapshots"), MODEL_DIR=str(backend / "models"),
                          DATABASE_URL=f"sqlite:///{(folder / 'evaluation.db').as_posix()}")
        records = asyncio.run(run_suite(paths, previous["records"], args))
    by_environment = {env: compare([r for r in records if r["environment"] == env])
                      for env in dict.fromkeys(r["environment"] for r in records)}
    by_staging = {name: compare(selected) for name, staged in (("recorded", False), ("staged", True))
                  if (selected := [r for r in records if r["staged"] == staged])}
    aggregate = compare(records)
    save(args.output, dict(
        scope="Paired offline file analysis, using the exact standard application upload route and the fixed R3D-18 indoor route. The standard route does not expose comparable timestamp intervals.",
        manifest_sha256=manifest_hash, standard_checkpoint_sha256=RESNET_SHA,
        indoor_checkpoint_sha256=previous["checkpoint_sha256"], thresholds=dict(standard=.80, indoor=.82),
        aggregate=aggregate, by_environment=by_environment, by_staging=by_staging, records=records,
    ))
    print(aggregate, flush=True)


if __name__ == "__main__":
    main()
