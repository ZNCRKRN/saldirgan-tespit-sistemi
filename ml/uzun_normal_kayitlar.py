"""Check both frozen candidates on all remaining fixed outdoor UBI validation negatives."""
import argparse
import json
from pathlib import Path

import cv2
import torch

from esit_yanlis_alarm import BASE_THRESHOLD
from ilk_egitim import matches
from ortak_alarm_deneyi import source_video
from zor_kesit_egitimi import DATA, digest, lines, read, setup, video


def result(row, score_key):
    intervals=video.alarm_intervals(row["starts"],row[score_key],row["span"],row["fps"],BASE_THRESHOLD)
    return dict(peak=max(row[score_key]),alarm_ranges=len(intervals),
                alarm_seconds=round(sum(r["end_s"]-r["start_s"] for r in intervals),3))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","checkpoint","candidate","previous_outdoor","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows=lines(DATA/"egitim_ayrimi_v1.jsonl")
    metadata={r["dosya"]:r for r in lines(DATA/"ubi_adaylar.jsonl")}
    seen={r["id"] for r in read(args.previous_outdoor)["records"]}
    excluded={r["group"] for r in rows if r["id"] in seen}
    normal=[r for r in rows if r["source"]=="UBI" and not r["label"] and r["split"]=="dogrulama"
            and metadata[r["id"]]["ortam"]=="acik" and metadata[r["id"]]["kamera"]=="sabit"
            and r["group"] not in excluded]
    checkpoint=digest(args.checkpoint)
    candidate=torch.load(args.candidate,map_location="cpu",weights_only=True)
    if candidate["base_sha"]!=checkpoint or candidate["threshold"]!=BASE_THRESHOLD:
        raise ValueError("Unexpected candidate")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    cache=args.output.parent/("long-normal-"+digest(args.candidate))
    cache.mkdir(exist_ok=True)
    net,original,device=setup(args.checkpoint)
    recorded=[]
    for i,r in enumerate(normal,1):
        path=args.root/r["path"]
        if not matches(path,r["sha"]):
            raise ValueError(str(path))
        dest=cache/(r["sha"]+".json")
        if dest.exists():
            record=read(dest)
        else:
            row=source_video(path,r,net,original,candidate["head"],device)
            if row["frames"]!=metadata[r["id"]]["video_kare"] or row["fps"]!=metadata[r["id"]]["fps"]:
                raise ValueError(f"Decode differs from dataset time base: {path}")
            record=dict(id=r["id"],group=r["group"],duration_s=row["frames"]/row["fps"],windows=len(row["starts"]),
                        base=result(row,"scores"),multi_source=result(row,"candidate"))
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(record),encoding="utf8")
            tmp.replace(dest)
        recorded.append(record)
        if i%5==0 or i==len(normal):
            print(f"Normal videos {i}/{len(normal)}",flush=True)
    hours=sum(r["duration_s"] for r in recorded)/3600
    metrics={}
    for method in ("base","multi_source"):
        seconds=sum(r[method]["alarm_seconds"] for r in recorded)
        metrics[method]=dict(normal_with_alarm=sum(r[method]["alarm_ranges"]>0 for r in recorded),
                             alarm_ranges=sum(r[method]["alarm_ranges"] for r in recorded),
                             alarm_seconds=round(seconds,3),seconds_per_normal_camera_hour=seconds/hours)
    report=dict(method="Remaining UBI-Fights fixed-camera outdoor normal development partition. "
                "Exclude the previously scored outdoor groups. Same window grid and 0.82 score threshold. "
                "Checks exposure to false alarms only.",checkpoint=checkpoint,candidate=digest(args.candidate),
                videos=len(recorded),normal_hours=hours,windows=sum(r["windows"] for r in recorded),
                metrics=metrics,records=recorded)
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(metrics,flush=True)


if __name__=="__main__":
    main()
