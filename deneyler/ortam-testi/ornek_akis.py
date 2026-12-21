"""Trace three genuine standard-mode decisions for the report example pages."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from ortam_olc import HERE, load, save, sha


CASES = ("K02", "K21", "N12")


def make_panel(frames, indices, fps, out, result):
    middle = len(frames) // 2
    picks = [0, middle, len(frames) - 1, middle]
    border, width, height, label_height = 12, 600, 330, 30
    canvas = np.full((2 * (height + label_height + border) + border, 2 * width + 3 * border, 3),
                     250, dtype=np.uint8)
    for i, j in enumerate(picks):
        image = frames[j] if i < 3 else result
        h, w = image.shape[:2]
        k = min(width / w, height / h)
        thumb = cv2.resize(image, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        x = border + (i % 2) * (width + border)
        y = border + (i // 2) * (height + label_height + border)
        cv2.rectangle(canvas, (x, y), (x + width - 1, y + height - 1), (32, 30, 27), -1)
        dx, dy = (width - thumb.shape[1]) // 2, (height - thumb.shape[0]) // 2
        canvas[y + dy:y + dy + thumb.shape[0], x + dx:x + dx + thumb.shape[1]] = thumb
        label = f"{chr(65+i)}   {indices[j] / fps:.2f} s"
        if i == 3:
            label += "   Sistem ciktisi"
        cv2.putText(canvas, label, (x + 2, y + height + 22), cv2.FONT_HERSHEY_SIMPLEX,
                    .57, (25, 26, 29), 1, cv2.LINE_AA)
    out.write_bytes(cv2.imencode(".png", canvas)[1].tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()
    sys.path.insert(0, str(HERE.parents[1] / "backend"))
    from app.config import settings
    from app.ml.pipeline import DetectionPipeline

    prior = HERE.parent / "yeni-kamera-verisi"
    manifest = {x["id"]: x for x in load(prior / "net-50-manifest.json")["records"]}
    old = {x["id"]: x for x in load(prior / "uygulama-50-ablasyon-sonuclari.json")["per_clip"]}
    r3d = {x["id"]: x["r3d18"] for x in load(prior / "net-50-sonuclari.json")["records"]}
    out = HERE / "ornekler"
    out.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    pipeline = DetectionPipeline()
    if pipeline.clip is None or not getattr(pipeline.person_detector, "provides_keypoints", False):
        raise RuntimeError("Expected standard ResNet50–BiLSTM and a real keypoint person detector.")
    if not settings.motion_gate or settings.threat_threshold != .80:
        raise ValueError("Standard-mode settings changed since the report examples.")
    records = []
    for ident in CASES:
        item = manifest[ident]
        path = prior / item["path"]
        if sha(path) != item["sha256"]:
            raise ValueError(f"Changed example file: {path}")
        cap = cv2.VideoCapture(str(path))
        frames, samples = [], []
        count = 0
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                raise ValueError(f"Invalid example video rate: {path}")
            step = max(1, round(fps / 4))
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if count % step == 0:
                    frames.append(pipeline.enhance_frame(frame))
                    samples.append(count)
                count += 1
        finally:
            cap.release()
        n = pipeline.clip.num_frames
        if not frames or len(frames) >= 2 * n:
            raise ValueError(f"Expected exactly one standard-mode window: {path}")
        window, indices = frames[:n], samples[:n]
        raw = pipeline.clip.infer(window)
        motion = pipeline._motion_energy(window)
        floor = max(.1, settings.motion_floor)
        gated = raw * min(1., motion / floor) ** 2
        middle = window[len(window) // 2]
        result = pipeline.process(middle, scene_score=gated)
        if abs(raw - old[ident]["raw_peak"]) > .001 or result.has_attacker != old[ident]["decisions"]["full_system"]:
            raise ValueError(f"Standard-mode example no longer reproduces: {ident}")
        panel = out / f"{ident}.png"
        make_panel(window, indices, fps, panel, pipeline.annotate(middle, result))
        result_data = result.to_dict()
        records.append(dict(
            id=ident, video=item["source_name"], source=item["source"], label=item["label"],
            clip_sha256=item["sha256"], panel=panel.name, frames=count, fps=fps, sample_step=step,
            duration_s=count / fps, sampled=len(samples), selected_frame_indices=indices,
            classifier_frames=n, classifier_size=pipeline.clip.img_size,
            raw_score=raw, motion=motion, motion_floor=floor, post_motion_score=gated,
            threshold=settings.threat_threshold, required_persons=settings.min_persons_for_alarm,
            final_max_threat=result.max_threat, result=result_data, r3d18=r3d[ident],
        ))
        print(ident, round(raw, 3), len(result.persons), round(result.max_threat, 3), result.has_attacker, flush=True)
    save(out / "islem-izleri.json", dict(
        scope="The standard upload path in the report. Model and person inference are executed locally using the original application processing functions. Example clips are diagnostic cases from the preceding clear-clip set.",
        records=records,
    ))


if __name__ == "__main__":
    main()
