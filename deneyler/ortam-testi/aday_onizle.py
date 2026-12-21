"""Create score-blind contact sheets and inventories for RWF and UBI candidates."""

import argparse
import concurrent.futures
import json
from pathlib import Path

import cv2
import numpy as np

from ortam_olc import HERE, load, save


def source_rows(source, project):
    if source == "rwf":
        for r in load(HERE / "rwf-indirme.json")["records"]:
            path = HERE / r["path"]
            yield dict(r, full=str(path), id=f'RWF/{path.parent.name}/{path.stem}')
    else:
        index = project / "kumulatif-ogrenme/ml/veri/egitim_ayrimi_v1.jsonl"
        for line in index.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["source"] == "UBI" and r["split"] == "dogrulama":
                yield dict(r, full=str(project / "work/veri/ubi-fights" / r["path"]),
                           sha256=r["sha"], source_group=r["group"])


def read_frames(row):
    cap = cv2.VideoCapture(row["full"])
    images = []
    try:
        fps, frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not frames or fps <= 0:
            return None
        probes = [int(frames * x) for x in (.19, .50, .80)]
        intervals = row.get("intervals", [])
        if intervals:
            lo, hi = max(intervals, key=lambda ab: ab[1] - ab[0])
            probes = [min(frames - 1, int(lo + (hi - lo) * x)) for x in (.13, .45, .73)]
        for number in probes:
            cap.set(cv2.CAP_PROP_POS_FRAMES, number)
            ok, frame = cap.read()
            if ok:
                h, w = frame.shape[:2]
                factor = min(101 / w, 84 / h)
                images.append(cv2.resize(frame, (round(w * factor), round(h * factor)),
                                         interpolation=cv2.INTER_AREA))
        return dict(row, fps=fps, frames=frames, probe_times=[f / fps for f in probes]), images
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("sources", choices=("rwf", "ubi"), nargs="+")
    args = parser.parse_args()
    out = HERE / "onizleme"
    out.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    for source in args.sources:
        candidates = list(source_rows(source, args.project))
        for label in (1, 0):
            items = sorted((r for r in candidates if r["label"] == label), key=lambda r:r["id"])
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                prepared = [r for r in executor.map(read_frames, items) if r is not None]
            rows = []
            for offset in range(0, len(prepared), 36):
                batch = prepared[offset:offset + 36]
                hd, wd = 114, 310
                canvas = np.full((hd * ((len(batch) + 3) // 4), wd * 4, 3), 240, dtype=np.uint8)
                for j, (r, images) in enumerate(batch):
                    ri, ci = divmod(j, 4)
                    x, y = ci * wd, ri * hd
                    number = offset + j + 1
                    rows.append(dict(r, number=number))
                    name = Path(r["full"]).stem
                    title = f'{number:03} {name}  {r["frames"]/r["fps"]:.1f}s'
                    cv2.putText(canvas, title, (x+1, y+17), cv2.FONT_HERSHEY_SIMPLEX, .49,
                                (16, 25, 31), 1, cv2.LINE_AA)
                    for k, thumb in enumerate(images):
                        left = x + k * 103
                        canvas[y+22:y+22+thumb.shape[0], left:left+thumb.shape[1]] = thumb
                panel = out / f"{source}-{label}-{offset//36+1}.jpg"
                panel.write_bytes(cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 86])[1].tobytes())
            save(out / f"{source}-{label}.json", rows)
            print(source, label, len(rows), flush=True)


if __name__ == "__main__":
    main()
