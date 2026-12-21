"""Screen the RWF mirror against the trained model's original video inventory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import cv2

from ortam_olc import HERE, load, save

sys.path.insert(0, str(HERE.parent / "yeni-kamera-verisi"))
from ucf_dogrula import reference_index, screen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--download-index", type=Path, default=HERE / "rwf-indirme.json")
    parser.add_argument("--output", type=Path, default=HERE / "rwf-benzerlik.json")
    parser.add_argument("--media-root", type=Path, default=HERE)
    args = parser.parse_args()
    history_path = args.project / "kumulatif-ogrenme/ml/veri/egitim_ayrimi_v1.jsonl"
    history = {r["sha"]: r for r in map(json.loads, history_path.read_text(encoding="utf-8").splitlines())}
    fingerprints, buckets = reference_index(args.project)
    print("Historical fingerprints:", len(fingerprints), flush=True)
    records = load(args.download_index)["records"]
    cv2.setNumThreads(1)

    def audit(row):
        path = args.media_root / row["path"]
        cap = cv2.VideoCapture(str(path))
        try:
            fps, frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        if not fps or not frames:
            raise ValueError(f"Cannot decode {path}")
        probes, matches = screen(path, fps, frames, fingerprints, buckets)
        linked = []
        for match in matches:
            ref = history.get(match["reference_sha"], {})
            linked.append(dict(match, reference_id=ref.get("id"), split=ref.get("split"),
                               source_group=ref.get("group")))
        exact = history.get(row["sha256"], {})
        return dict(path=row["path"], sha256=row["sha256"], probes=probes, exact_split=exact.get("split"),
                    matches=linked)

    results = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for i, item in enumerate(executor.map(audit, records), 1):
            results.append(item)
            if i % 50 == 0:
                print(f"RWF overlap {i}/{len(records)}", flush=True)
    save(args.output, dict(reference_fingerprints=len(fingerprints), records=results))


if __name__ == "__main__":
    main()
