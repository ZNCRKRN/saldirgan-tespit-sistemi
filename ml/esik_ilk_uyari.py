"""Compare the availability time of raw alarms and recheck the frozen model on video."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.ml.indoor_video import load_model, normalized_batches, starts_for_video


THRESHOLDS = (.82, .70)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def high_times(record, threshold):
    """Frame timestamps when a qualifying window has finished, before inference latency."""
    return [start + record["span"] for start, score in zip(record["starts"], record["scores"], strict=True)
            if score >= threshold]


def summarize(records, include_cases):
    output = []
    for threshold in THRESHOLDS:
        normal = false_normals = positive = positive_alarm = intervals = supported = 0
        observable = early5 = already_active = 0
        cases = []
        for r in records:
            times = high_times(r, threshold)
            if not r["truth"]:
                normal += 1
                false_normals += bool(times)
                continue
            positive += 1
            positive_alarm += bool(times)
            intervals += len(r["truth"])
            supported += sum(any(a <= t < b for t in times) for a,b in r["truth"])
            onset, end = r["truth"][0]
            if onset == 0:
                already_active += 1
                continue
            observable += 1
            first = times[0] if times else None
            fps = r["fps"]
            early5 += first is not None and 0 < onset - first <= 5*fps
            if include_cases:
                cases.append(dict(id=r["id"], onset_s=onset/fps, end_s=end/fps,
                                  first_available_s=first/fps if first is not None else None,
                                  first_delay_s=(first-onset)/fps if first is not None else None))
        output.append(dict(threshold=threshold, positive=positive, positive_with_alarm=positive_alarm,
                           normal=normal, normal_with_alarm=false_normals, labeled_intervals=intervals,
                           intervals_with_completed_high_window=supported, starts_at_first_frame=already_active,
                           observable_first_onsets=observable, first_alarm_in_previous_five_seconds=early5,
                           **({"first_onset_cases":cases} if include_cases else {})))
    return output


def real_scores(path, starts, span, model, device):
    cap = cv2.VideoCapture(str(path))
    try:
        with torch.inference_mode():
            return [p for x in normalized_batches(cap, starts, span, device)
                    for p in model(x).sigmoid().flatten().tolist()]
    finally:
        cap.release()


def event_peaks(rows):
    counts = dict(no_window_end=0, below_050=0, from_050_to_below_070=0, at_least_070=0)
    events = []
    for row in rows:
        windows = [(s + row["span"], p) for s,p in zip(row["starts"],row["scores"],strict=True)]
        for start,end in row["truth"]:
            scores = [p for frame,p in windows if start <= frame < end]
            peak = max(scores, default=None)
            if peak is None:
                counts["no_window_end"] += 1
            elif peak < .5:
                counts["below_050"] += 1
            elif peak < .7:
                counts["from_050_to_below_070"] += 1
            else:
                counts["at_least_070"] += 1
            events.append(dict(id=row["id"],start_frame=start,end_frame_exclusive=end,
                               window_end_count=len(scores),peak_score=peak))
    return dict(counts=counts, events=events)


def check_first_alarms(rows, root, manifest, model, device):
    checks = []
    for row in rows:
        if not row["truth"] or row["truth"][0][0] == 0:
            continue
        path = root / row["id"]
        if digest(path) != manifest[row["id"]]["sha"]:
            raise ValueError(f"Video checksum mismatch: {path}")
        first_high = next((i for i,p in enumerate(row["scores"]) if p >= max(THRESHOLDS)),
                          len(row["scores"])-1)
        # Re-decode all the windows from the start up to the baseline alert. The
        # frames beyond that window are never supplied to the network.
        starts = row["starts"][:first_high+1]
        scores = real_scores(path, starts, row["span"], model, device)
        live = dict(row, starts=starts, scores=scores)
        for threshold in THRESHOLDS:
            archived = high_times(row, threshold)[:1]
            if high_times(live, threshold)[:1] != archived:
                raise ValueError(f"First alarm differs: {path} at {threshold}")
        checks.append(dict(id=row["id"], windows_rescored=len(starts),
                           max_score_difference=max(abs(p-q) for p,q in zip(scores, row["scores"]))))
    return checks


def lisbon(root, model, device):
    videos=[]
    for item in read(root/"sources.json")["files"]:
        path = root/item["file"]
        if digest(path) != item["sha"]:
            raise ValueError(f"Video checksum mismatch: {path}")
        cap = cv2.VideoCapture(str(path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            frames = 0
            while cap.grab():
                frames += 1
        finally:
            cap.release()
        span, starts = starts_for_video(frames, fps)
        scores = real_scores(path, starts, span, model, device)
        videos.append(dict(file=item["file"],scene=item["scene"],duration_s=frames/fps,
                           windows=len(scores),max_score=max(scores)))
    return dict(scenes=len({v["scene"] for v in videos}), videos=videos, thresholds=[
        dict(threshold=t, false_videos=sum(v["max_score"]>=t for v in videos)) for t in THRESHOLDS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("indoor_scores","outdoor_scores","paired_scores","ubi_root","lisbon_root","checkpoint",
                  "prior_reviews","output"):
        parser.add_argument(param, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    checkpoint_sha = digest(args.checkpoint)
    if checkpoint_sha != read(args.prior_reviews)["checkpoint"]:
        raise ValueError("Checkpoint differs from the previously reviewed model")
    model, device, baseline = load_model(args.checkpoint, args.checkpoint.stat().st_mtime_ns)
    report=dict(checkpoint=checkpoint_sha, method="Offline application window grid; score becomes available "
                "at the exclusive end of its window in video time. Frame intervals are half-open. "
                "No inference or streaming latency included. Original UBI annotation supplies the onset. "
                "Frame-zero onsets excluded from first-onset timing. No human tension labels are inferred.")
    manifest_path = Path(__file__).parent/"veri/egitim_ayrimi_v1.jsonl"
    manifest = {r["id"]: r for r in map(json.loads,manifest_path.read_text(encoding="utf8").splitlines())}
    for name, path, split in (("indoor",args.indoor_scores,"dogrulama"),("outdoor",args.outdoor_scores,"dogrulama"),
                              ("paired_training_diagnostic",args.paired_scores,"egitim")):
        data=read(path)
        if data["threshold"] != baseline or baseline != THRESHOLDS[0]:
            raise ValueError("Unexpected checkpoint threshold")
        rows=[r for r in data["records"] if r["split"]==split]
        report[name]=summarize(rows, include_cases=name!="paired_training_diagnostic")
        positive=[r for r in rows if r["truth"] and r["truth"][0][0]>0]
        earlier=0
        for r in positive:
            before, after = (high_times(r,t) for t in THRESHOLDS)
            earlier += bool(before and after and after[0] < before[0])
        report[name+"_paired_first_alarm"]=dict(
            observable_onsets=len(positive),
            both_alert=sum(all(high_times(r,t) for t in THRESHOLDS) for r in positive),
            earlier_at_070=earlier)
        if name=="indoor":
            report["indoor_scores_at_event_time"]=event_peaks(rows)
            report["video_rechecks"]=check_first_alarms(rows,args.ubi_root,manifest,model,device)
            print("First alarms reproduced from source video:",len(report["video_rechecks"]),flush=True)
    report["lisbon_normal"]=lisbon(args.lisbon_root,model,device)
    args.output.write_text(json.dumps(report,indent=2)+"\n", encoding="utf8")
    print("Lisbon:",report["lisbon_normal"]["thresholds"],flush=True)


if __name__ == "__main__":
    main()
