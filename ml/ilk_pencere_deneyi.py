"""Reproduce the first warning using just its frames; repeat the middle frame as a control."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.ml.indoor_video import load_model, normalized_batches

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def check_window(row, video_root, model, device, threshold):
    hits = [(start, score) for start, score in zip(row["starts"], row["scores"]) if score >= threshold]
    if not hits:
        return None
    start, archived = hits[0]
    span = row["span"]
    cap = cv2.VideoCapture(str(video_root / row["id"]))
    try:
        with torch.inference_mode():
            x = next(normalized_batches(cap, [start], span, device))
            if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != start + span:
                raise ValueError("Decoder read past the selected window")
            actual = model(x).sigmoid().item()
            frozen = model(x[:, :, 8:9].expand_as(x).contiguous()).sigmoid().item()
        if abs(actual - archived) >= 1e-4:
            raise ValueError(f"Archived score differs for {row['id']}")
    finally:
        cap.release()
    return dict(id=row["id"], start_s=start/row["fps"], end_s=(start+span)/row["fps"],
                score_archived=archived, score_window_only=actual, score_repeated_middle_frame=frozen,
                next_strong_start_s=hits[1][0]/row["fps"] if len(hits)>1 else None,
                first_csv_interval_s=[p/row["fps"] for p in row["truth"][0]] if row["truth"] else None)

def first_alarm_counts(rows, threshold):
    counts = dict(videos=len(rows), normal_videos=0, normal_with_alarm=0, positives=0,
                  starts_at_frame_zero=0, observable_with_alarm=0, observable_no_alarm=0,
                  early=0, overlapping_first_onset=0, first_alarm_after_first_onset=0)
    for row in rows:
        first = next((s for s,p in zip(row["starts"],row["scores"]) if p >= threshold), None)
        if not row["truth"]:
            counts["normal_videos"] += 1
            counts["normal_with_alarm"] += first is not None
            continue
        counts["positives"] += 1
        onset = row["truth"][0][0]
        if not onset:
            counts["starts_at_frame_zero"] += 1
        elif first is None:
            counts["observable_no_alarm"] += 1
        else:
            counts["observable_with_alarm"] += 1
            if first + row["span"] <= onset:
                counts["early"] += 1
            elif first <= onset:
                counts["overlapping_first_onset"] += 1
            else:
                counts["first_alarm_after_first_onset"] += 1
    return counts

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("video_root", "checkpoint", "review_scores", "indoor_scores", "outdoor_scores", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model, device, threshold = load_model(args.checkpoint, args.checkpoint.stat().st_mtime_ns)
    review, indoor, outdoor = map(read, (args.review_scores, args.indoor_scores, args.outdoor_scores))
    if any(group["threshold"] != threshold for group in (review, indoor, outdoor)):
        raise ValueError("Mismatch between checkpoint and archived thresholds")
    checks = [check_window(row, args.video_root, model, device, threshold) for row in review["records"]]
    held_out = [r for r in indoor["records"] if r["split"] == "dogrulama"]
    report = dict(threshold=threshold,
                  experiment="Isolated first alarming window; frozen input repeats sample 8 of 16 (zero-indexed).",
                  controls=[r for r in checks if r is not None],
                  reference="First UBI CSV interval. Video-level counts, half-open frame boundaries.",
                  indoor_validation=first_alarm_counts(held_out, threshold),
                  outdoor_fixed_validation=first_alarm_counts(outdoor["records"], threshold))
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
