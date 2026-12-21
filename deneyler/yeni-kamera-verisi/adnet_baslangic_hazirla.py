"""Verify the reviewed ADNet windows and combine them with the local fit inventory."""

import argparse
from collections import Counter
from pathlib import Path
import json

import cv2

from baslangic_verisi_hazirla import EVALUATION_FILES, HERE, canonical, protected, sha, time_base, write_json
from canli_alarm_zamani import cases
from ucf_dogrula import reference_index, screen, small_hash


def evaluation_fingerprints(hashes):
    sources = {}
    for manifest in EVALUATION_FILES:
        for row in json.loads(manifest.read_bytes()).get("records", []):
            relative = row.get("path", "")
            candidate = manifest.parent / relative
            if not candidate.is_file() or candidate.suffix.lower() not in (".avi", ".mp4"):
                continue
            identity = row.get("sha256") or row.get("sha")
            if identity:
                sources[identity] = candidate
    sources.update({row["sha256"]: row["path"] for row in cases()})
    for identity, candidate in sources.items():
        if identity in hashes:
            continue
        cap = cv2.VideoCapture(str(candidate), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                continue
            stride = max(1, round(fps / 2))
            items = []
            frame = 0
            while cap.grab():
                if frame % stride == 0:
                    ok, img = cap.retrieve()
                    items.append(small_hash(img) if ok else None)
                frame += 1
            if sum(x is not None for x in items) >= 3:
                hashes[identity] = items
        finally:
            cap.release()


def local_index(project):
    hashes, buckets = reference_index(project)
    if len(hashes) < 3500:
        raise ValueError("Historical fingerprint inventory is incomplete.")
    old = set(hashes)
    evaluation_fingerprints(hashes)
    for identity in set(hashes) - old:
        for index, value in enumerate(hashes[identity]):
            if value is not None:
                for shift in range(0, 64, 8):
                    buckets[(shift, (value >> shift) & 255)].append((identity, index, value))
    return hashes, buckets, len(hashes) - len(old)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    project = parser.parse_args().project
    cv2.setNumThreads(1)
    catalogue = HERE / "adnet-etiketler"
    download = {r["path"]: r for r in json.loads((catalogue / "aday-manifest.json").read_bytes())["records"]}
    train = json.loads((catalogue / "train.json").read_bytes())
    test = json.loads((catalogue / "test.json").read_bytes())
    held_hashes, held_names = protected()
    reviews = json.loads((HERE / "adnet-baslangic-inceleme.json").read_bytes())
    selected = [row["path"] for row in reviews["records"]]
    excluded = set(reviews["excluded"])
    if len(set(selected)) != len(selected) or set(selected) & excluded or set(download) != set(selected) | excluded:
        raise ValueError("Each downloaded recording must have one review decision.")
    print(f"Checking {len(selected)} proposed recordings from {len(download)} reviewed.", flush=True)
    prior, buckets, added_refs = local_index(project)
    candidates, rejected = [], []
    for row in reviews["records"]:
        name = row["path"]
        key = f"Fighting/{name}"
        path = HERE / "adnet-adaylar" / name
        digest = sha(path)
        if digest != download[name]["sha256"] or key not in train or key in test:
            raise ValueError(f"Unexpected ADNet source identity: {name}")
        if digest in held_hashes or digest in prior or canonical(path.stem) in held_names:
            rejected.append({"path": name, "reason": "Exact held-out or historic source overlap"})
            continue
        fps, frames, span = time_base(path)
        low, high = row["onset_bracket_frames"]
        before, ends = row["pre_end_frame"], row["early_end_frames"]
        if not (0 <= before - span < before <= low <= high < min(ends) <= max(ends) <= frames
                and all(end / fps - low / fps <= 2.0 for end in ends)):
            raise ValueError(f"Invalid verified onset windows: {name}")
        reviewed, matches = screen(path, fps, frames, prior, buckets)
        if reviewed < 3 or matches:
            rejected.append({"path": name, "reason": "Potential visual overlap or insufficient fingerprint frames",
                             "matches": matches})
            continue
        candidates.append(dict(
            root="workspace", path=f"adnet-adaylar/{name}", id=f"ADNet/{path.stem}",
            group=f"ADNet/{path.stem}", sha=digest, source="ADNet/UCF-Crime V2", label=1,
            setting=row["setting"], staged=False, fps=fps, frames=frames, span=span,
            onset_bracket_frames=[low, high], pairs=[[before - span, end - span, high] for end in ends],
            replay_starts=[], source_intervals_s=download[name]["intervals_s"],
            fingerprint_frames=reviewed, review=row["review"],
        ))
        print("Accepted verified onset:", name, len(ends), flush=True)
    original = json.loads((HERE / "baslangic-verisi-manifest.json").read_bytes())
    records = original["records"] + candidates
    if len({r["sha"] for r in records}) != len(records):
        raise ValueError("Duplicate local and ADNet training sources.")
    counts = Counter((r["source"], r["label"]) for r in records)
    write_json(HERE / "baslangic-verisi-genisletilmis-manifest.json", {
        "scope": "Local verified additions plus the visually selected ADNet training additions. "
                 "ADNet onset brackets are training annotations only.",
        "local_inventory_sha256": sha(HERE / "baslangic-verisi-manifest.json"),
        "review_sha256": sha(HERE / "adnet-baslangic-inceleme.json"),
        "fingerprint_reference_records": len(prior),
        "additional_project_evaluation_references": added_refs,
        "downloaded_adnet_sources_reviewed": len(download),
        "adnet_sources_excluded_by_review": len(excluded),
        "added_adnet_sources": len(candidates),
        "added_adnet_pairs": sum(len(r["pairs"]) for r in candidates),
        "pairs_total": sum(len(r["pairs"]) for r in records),
        "records_by_source": [{"source": s, "label": k, "recordings": n}
                              for (s, k), n in sorted(counts.items())],
        "rejected": rejected,
        "records": records,
    })
    print("Extended onset inventory:", len(records), "sources,", len(candidates), "ADNet sources", flush=True)


if __name__ == "__main__":
    main()
