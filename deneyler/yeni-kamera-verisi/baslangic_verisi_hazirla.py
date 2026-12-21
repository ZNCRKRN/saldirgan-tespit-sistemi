"""Build the next onset-training inventory from source-verified recordings."""

import argparse
from collections import Counter
from pathlib import Path
import json
import re

import cv2
import numpy as np

from r3d_baslangic_egitimi import HERE, paired_windows, read, sha
from r3d_baslangic_son_blok import open_video, write_json


EVALUATION_FILES = [
    HERE / "net-50-manifest.json",
    HERE / "ucf-resmi-test-manifest.json",
    HERE / "r3d-baslangic-son-blok-sonuclari.json",
    HERE / "meva-ayri-kamera-sonuclari.json",
    HERE / "meva-zor-normal-manifest.json",
    HERE.parent / "ortam-testi/ortam-manifest.json",
    HERE.parent / "ortam-testi/ek-ortamlar/yeme_icme_servis-manifest.json",
    HERE.parent / "ortam-testi/ek-ortamlar/otobus_ici-manifest.json",
]
IDENTITIES = re.compile(
    r"Fighting\d{3}_x264|[FN]_\d+_\d+_\d+_\d+_\d+|(?:non-)?violent-cam[12]-\d+",
    re.IGNORECASE,
)


def canonical(identity):
    return re.sub(r"-cam[12]-", "-scene-", identity.lower())


def protected():
    hashes, names = set(), set()
    for path in EVALUATION_FILES:
        raw = path.read_text(encoding="utf-8")
        names.update(canonical(m.group()) for m in IDENTITIES.finditer(raw))
        hashes.update(re.findall(r'"(?:sha|source_sha256|sha256)"\s*:\s*"([a-f0-9]{64})"', raw))
    return hashes, names


def excluded(row, hashes, names):
    return row["sha"] in hashes or any(
        canonical(m.group()) in names for m in IDENTITIES.finditer(row["id"])
    )


def time_base(path):
    cap = open_video(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0 or frames < round(1.6 * fps):
            raise ValueError(f"Invalid source time base: {path}")
        return fps, frames, round(1.6 * fps)
    finally:
        cap.release()


def ubi_source(row, meta, project):
    relative = "work/veri/ubi-fights/" + row["path"]
    path = project / relative
    annotation = project / "work/veri/ubi-fights/annotation" / f"{path.stem}.csv"
    if sha(path) != row["sha"] or sha(annotation) != meta["etiket_sha256"]:
        raise ValueError(f"Video or annotation identity changed: {path}")
    fps, frames, span = time_base(path)
    labels = np.loadtxt(annotation, dtype=np.int64)
    bounds = np.flatnonzero(np.diff(labels, prepend=0, append=0)).reshape(-1, 2).tolist()
    if frames != len(labels) or fps != meta["fps"] or bounds != row["intervals"] or not np.isin(labels, (0, 1)).all():
        raise ValueError(f"Mismatched frame labels: {path}")
    pairs = paired_windows(labels, bounds, fps, span)
    replay = np.linspace(0, frames - span, 6).round().astype(int).tolist() if not row["label"] else []
    return dict(
        root="project", path=relative, id=row["id"], group=row["group"], sha=row["sha"],
        source="UBI-Fights", setting="outdoor_fixed", staged=False, label=row["label"],
        fps=fps, frames=frames, span=span, annotation_sha=meta["etiket_sha256"], events_frames=bounds,
        pairs=pairs, replay_starts=sorted(set(replay)),
    )


def airtlab_negatives(rows, project, hashes, names):
    used = set()
    for row in sorted(rows, key=lambda r: r["sha"]):
        if row["source"] != "AIRTLab" or row["split"] != "egitim" or row["label"]:
            continue
        if excluded(row, hashes, names):
            continue
        scene = canonical(row["id"])
        if scene in used:
            continue
        relative = "work/" + row["path"]
        path = project / relative
        if not path.is_file():
            continue
        if sha(path) != row["sha"]:
            raise ValueError(f"AIRTLab source changed: {path}")
        fps, frames, span = time_base(path)
        starts = np.linspace(0, frames - span, min(3, 1 + (frames - span) // max(1, round(.8 * fps))))
        used.add(scene)
        yield dict(root="project", path=relative, id=row["id"], group=scene, sha=row["sha"],
                   source="AIRTLab", setting="controlled_indoor", staged=True, label=0,
                   fps=fps, frames=frames, span=span, pairs=[],
                   replay_starts=starts.round().astype(int).tolist())


def local_baseline(project, rows, hashes, names):
    data = project / "kumulatif-ogrenme/ml/veri"
    metadata = {r["dosya"]: r for r in map(json.loads, (data / "ubi_adaylar.jsonl").read_text(encoding="utf-8").splitlines())}
    bad = {r["id"] for r in read(data / "zaman_egitimi_kalite_kontrolu.json")["fit_exclusions"]}
    eligible = [
        r for r in rows if r["source"] == "UBI" and r["split"] == "egitim"
        and r["id"] not in bad and metadata[r["id"]]["kamera"] == "sabit"
        and metadata[r["id"]]["ortam"] == "acik" and not excluded(r, hashes, names)
    ]
    chosen = [r for r in eligible if r["label"]]
    chosen.extend(sorted((r for r in eligible if not r["label"]), key=lambda r: r["sha"])[:32])
    result, dropped = [], []
    for r in chosen:
        try:
            item = ubi_source(r, metadata[r["id"]], project)
            if r["label"] and not item["pairs"]:
                dropped.append({"id": r["id"], "reason": "No supported pre-onset / onset window pair."})
                continue
            result.append(item)
        except (OSError, ValueError) as error:
            dropped.append({"id": r["id"], "reason": str(error)})
    result.extend(airtlab_negatives(rows, project, hashes, names))
    return result, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    project = args.project.resolve()
    cv2.setNumThreads(1)
    manifest = project / "kumulatif-ogrenme/ml/veri/egitim_ayrimi_v1.jsonl"
    rows = list(map(json.loads, manifest.read_text(encoding="utf-8").splitlines()))
    hashes, names = protected()
    records, dropped = local_baseline(project, rows, hashes, names)
    if len({r["sha"] for r in records}) != len(records) or any(r["sha"] in hashes for r in records):
        raise ValueError("Duplicate or protected training footage.")
    counts = Counter((r["source"], r["label"]) for r in records)
    summary = {
        "groups": len({r["group"] for r in records}),
        "pairs": sum(len(r["pairs"]) for r in records),
        "replay_windows": sum(len(r["replay_starts"]) for r in records),
        "records_by_source": [
            {"source": s, "label": label, "recordings": n} for (s, label), n in sorted(counts.items())
        ],
    }
    write_json(HERE / "baslangic-verisi-manifest.json", {
        "scope": "Candidate training additions. Existing evaluation manifests reserved by hashes and source identities. "
                 "UBI clips were absent from the previous onset fine-tune; this does not imply exclusion from base fitting.",
        "base_split_sha256": sha(manifest), "summary": summary, "dropped": dropped, "records": records,
    })
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
