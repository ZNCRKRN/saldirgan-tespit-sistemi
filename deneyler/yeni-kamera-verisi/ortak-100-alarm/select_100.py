"""Select a fixed 100-recording validation cohort from existing labelled sources."""
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO, ARCHIVE = map(Path, sys.argv[1:3])
UBI = ARCHIVE / "work/veri/ubi-fights"
PROJECT = REPO / "deneyler/yeni-kamera-verisi"

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def probe(path):
    cap = cv2.VideoCapture(str(path))
    try:
        assert cap.isOpened(), path
        fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    assert math.isfinite(fps) and fps > 0 and count > 0, path
    return fps, count

def window(fps, count, intervals):
    if not intervals:
        width = min(count, round(20 * fps))
        assert width / fps >= 8
        start = (count - width) // 2
        return start, start + width, []
    with_history = [event for event in intervals if event[0] >= round(8 * fps)]
    a, b = max(with_history or intervals, key=lambda event: event[1] - event[0])
    start = max(0, a - round(8 * fps))
    natural_tail = min(b + round(6 * fps), a + round(20 * fps))
    stop = min(count, max(natural_tail, start + round(8 * fps)))
    truth = [[(max(lo, start)-start)/fps, (min(hi, stop)-start)/fps]
             for lo, hi in intervals if lo < stop and hi > start]
    assert truth and (stop - start) / fps >= 8
    return start, stop, truth

def ubi_record(row, fps, count):
    path = UBI / row["path"]
    assert sha(path) == row["sha"]
    labels = np.loadtxt(UBI / "annotation" / (path.stem + ".csv"), dtype=np.int64)
    actual = np.flatnonzero(np.diff(labels, prepend=0, append=0)).reshape(-1, 2).tolist()
    assert len(labels) == count and np.isin(labels, [0, 1]).all() and actual == row["intervals"]
    lo, hi, intervals = window(fps, count, actual)
    return dict(id=row["id"], root="ubi_archive", path=row["path"], sha256=row["sha"], source="UBI-Fights",
                setting="fixed_indoor" if row["indoor_fixed"] else "other_view",
                group=row["group"], label=row["label"], fps=fps, frames=[lo, hi], events=intervals)

def main():
    cv2.setNumThreads(1)
    split_file = ARCHIVE / "kumulatif-ogrenme/ml/veri/egitim_ayrimi_v1.jsonl"
    split = [json.loads(line) for line in split_file.read_bytes().splitlines()]
    test = [row for row in split if row["source"] == "UBI" and row["split"] == "dogrulama"]
    fitting = {r["group"] for r in split if r["source"] == "UBI" and r["split"] == "egitim"}
    available = [r for r in test if (UBI/r["path"]).is_file()]
    assert fitting.isdisjoint(r["group"] for r in available)
    positive = [r for r in available if r["label"] and r["intervals"]]
    assert len(positive) == 18
    records = [ubi_record(r, *probe(UBI/r["path"])) for r in positive]
    normal = sorted((r for r in available if not r["label"]),
                    key=lambda r: (not r["indoor_fixed"], r["sha"]))
    for row in normal:
        fps, count = probe(UBI / row["path"])
        if count < round(8 * fps):
            continue
        records.append(ubi_record(row, fps, count))
        if len(records) == 95:
            break
    ucf = read(PROJECT / "ucf-kamera-envanteri.json")["records"]
    for item in ucf:
        assert not item["exact_overlap"] and not item["visual_overlap_candidates"]
        path = PROJECT / "ucf-fighting" / item["path"]
        fps, count = probe(path)
        assert fps == item["fps"] and count == item["frames"] and sha(path) == item["sha256"]
        lo, hi, intervals = window(fps, count, item["truth"])
        records.append(dict(id=item["path"], root="project_ucf", path=item["path"],
                            sha256=item["sha256"], source="UCF-Crime", setting="ucf_mixed",
                            group=item["path"], label=1, fps=fps, frames=[lo, hi], events=intervals))
    assert len(records) == len({r["sha256"] for r in records}) == len({r["group"] for r in records}) == 100
    assert Counter(r["label"] for r in records) == {0:77, 1:23}
    result = dict(
        application_commit="6e5a540b149ec2d91d44e9d13b0550623a17725a",
        protocol="Same fixed source range per mode. Normal validation recordings, prefer fixed indoor then sort by pre-existing SHA-256; first 77 with at least 8 seconds. 18 frame-labelled UBI-Fights validation fight recordings and 5 previously screened time-labelled UCF-Crime recordings. Each source occurs once. Up to 20 middle seconds of normal footage. For fights, up to eight seconds of real history and up to 20 seconds from a labelled start, including event tail where available. The anchor is the longest labelled event with an eight-second lead-in when available, and otherwise the longest labelled event.",
        scope="Archived model validation and independent UCF pilot, as a paired regression cohort. Setting labels describe available metadata. Recording groups are not individual camera identities. No model scores used to select.",
        selection_manifest_sha256=sha(split_file),
        records=records,
    )
    out = ROOT / "alarm-100-manifest.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print("Frozen",len(records),"recordings",dict(Counter((r["label"],r["setting"]) for r in records)),
          "source seconds",round(sum((r["frames"][1]-r["frames"][0])/r["fps"] for r in records), 2),flush=True)

if __name__ == "__main__":
    main()
