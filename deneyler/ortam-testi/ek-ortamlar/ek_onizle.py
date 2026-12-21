"""Produce score-blind contact sheets for the new camera sources."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import re
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ortam_olc import load, save


DINING = re.compile(r"\b(caf[eé]|cafeteria|restaurant|bar|club|dining|eat(?:ing)?|meal|pizza|coffee|waiter|food)\b", re.I)


def source_rows(source):
    if source == "otobus":
        rows = load(HERE / "otobus-indirme.json")["records"]
        split = load(HERE / "indirilen/bus-violence/author-splits.json")
        expected = {Path(r["path"]).name: set(r["text"].lower().split()) for r in split}
        if expected["test.txt"] & expected["train.txt"]:
            raise ValueError("Publisher Bus Violence split has repeated filenames.")
        for r in rows:
            if PurePosixPath(r["archive_member"]).name.lower() in expected["test.txt"]:
                yield dict(r, full=str(HERE / r["path"]), split="publisher_test")
    elif source == "rwf-ek":
        for r in load(HERE / "rwf-ek-indirme.json")["records"]:
            p = HERE.parent / r["path"]
            yield dict(r, full=str(p), id=f"RWF/{p.parent.name}/{p.stem}")
    else:
        for r in load(HERE / "uca-yeme-indirme.json")["records"]:
            captions = r["captions"]
            intervals = [(lo, hi) for (lo, hi), sentence in zip(captions["timestamps"], captions["sentences"], strict=True)
                         if DINING.search(sentence)]
            if intervals:
                lo, hi = intervals[0]
                yield dict(r, full=str(HERE / r["path"]), focus_s=[lo, min(lo + 13, hi)])


def inspect(item, source):
    cap = cv2.VideoCapture(item["full"])
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if count <= 0 or fps <= 0:
            return None
        start, end = item.get("focus_s", [0., count / fps])
        positions = [.12, .50, .87] if source != "otobus" else [.10, .43, .84]
        images = []
        times = []
        for weight in positions:
            frame_no = min(count - 1, max(0, round((start + (end - start) * weight) * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ok, image = cap.read()
            if not ok:
                return None
            h, w = image.shape[:2]
            scale = min(105 / w, 87 / h)
            images.append(cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA))
            times.append(round(frame_no / fps, 3))
        return dict(item, fps=fps, frames=count, probe_times=times), images
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", choices=("otobus", "rwf-ek", "uca-yeme"), nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    out = HERE / "onizleme"
    out.mkdir(exist_ok=True)
    for source in args.sources:
        inputs = list(source_rows(source))
        for label in (1, 0):
            selected = sorted((r for r in inputs if r["label"] == label), key=lambda r: (r.get("ordinal", 0), r["id"]))
            with ThreadPoolExecutor(max_workers=4) as executor:
                decoded = [r for r in executor.map(lambda row: inspect(row, source), selected) if r is not None]
            entries = []
            for offset in range(0, len(decoded), 36):
                batch = decoded[offset:offset + 36]
                canvas = np.full((111 * ((len(batch) + 3) // 4), 4 * 322, 3), 242, np.uint8)
                for i, (item, images) in enumerate(batch):
                    y, x = (i // 4) * 111, (i % 4) * 322
                    number = offset + i + 1
                    entries.append(dict(item, number=number))
                    desc = f'{number:03} {Path(item["full"]).stem}  {item["frames"]/item["fps"]:.1f}s'
                    cv2.putText(canvas, desc, (x+1, y+16), cv2.FONT_HERSHEY_SIMPLEX, .47,
                                (20, 24, 31), 1, cv2.LINE_AA)
                    for k, image in enumerate(images):
                        left = x + k * 106
                        canvas[y+20:y+20+image.shape[0], left:left+image.shape[1]] = image
                path = out / f"{source}-{label}-{offset // 36 + 1}.jpg"
                path.write_bytes(cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 84])[1].tobytes())
            save(out / f"{source}-{label}.json", entries)
            print(source, label, len(entries), flush=True)


if __name__ == "__main__":
    main()
