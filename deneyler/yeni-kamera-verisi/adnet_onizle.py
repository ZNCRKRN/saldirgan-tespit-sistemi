"""Render timestamped contact sheets for checking ADNet onset candidates."""

import json

import cv2
import numpy as np

from kaynaklari_al import HERE


def main():
    records = json.loads((HERE / "adnet-etiketler/aday-manifest.json").read_bytes())["records"]
    dest = HERE / "baslangic-veri-onizleme"
    dest.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    for row in records:
        source = HERE / "adnet-adaylar" / row["path"]
        for index, (start, _) in enumerate(row["intervals_s"]):
            output = dest / f"adnet-{source.stem}-{index + 1}.jpg"
            if output.exists():
                continue
            cap = cv2.VideoCapture(str(source))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if not cap.isOpened() or fps <= 0:
                    raise ValueError(f"Unreadable ADNet recording: {source}")
                times = np.clip(np.asarray([-3.0, -2.3, -1.8, -1.4, -1.0, -0.6,
                                            -0.3, 0, 0.3, 0.6, 1.0, 1.4, 1.7,
                                            2.0, 2.4, 3.0]) + start, 0, (frames - 1) / fps)
                sheet = np.zeros((608, 960, 3), np.uint8)
                for tile, t in enumerate(times):
                    frame = round(t * fps)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, bgr = cap.read()
                    if not ok:
                        raise ValueError(f"Cannot read frame {frame}: {source}")
                    x, y = (tile % 4) * 240, (tile // 4) * 152
                    h, w = bgr.shape[:2]
                    scale = min(240 / w, 130 / h)
                    w, h = round(w * scale), round(h * scale)
                    sheet[y:y+h, x:x+w] = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
                    cv2.putText(sheet, f"{frame / fps:.2f}s / f{frame}", (x + 2, y + 146),
                                cv2.FONT_HERSHEY_SIMPLEX, .45, (238, 238, 238), 1)
                success, encoded = cv2.imencode(".jpg", sheet)
                if not success:
                    raise ValueError(f"Cannot encode contact sheet: {source}")
                encoded.tofile(output)
                print(output.name, flush=True)
            finally:
                cap.release()


if __name__ == "__main__":
    main()
