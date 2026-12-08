"""Mine training-only normal recordings for windows that trigger either field of view."""
import argparse
import hashlib
from pathlib import Path
import json

import cv2
import numpy as np
import torch

from bos_kenar_deneyi import CroppedCapture, initial_layout
from ilk_egitim import matches, read_clip
from kare_etiketli_zaman import roles
from zaman_olcumu import video


@torch.inference_mode()
def inspect(row, root, net, device, threshold):
    path=root/row["path"]
    if not matches(path,row["sha"]):
        raise ValueError(f"Checksum mismatch: {path}")
    labels=np.loadtxt(root/"annotation"/(path.stem+".csv"),dtype=int)
    if row["label"] or row["intervals"] or labels.any():
        raise ValueError(f"Not a normal annotated recording: {path}")
    cap=cv2.VideoCapture(str(path))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if len(labels)!=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or not np.isfinite(fps) or fps<=0:
            raise ValueError(f"Invalid time base: {path}")
        span=min(len(labels),max(1,round(1.6*fps)))
        starts=np.unique(np.linspace(0,len(labels)-span,min(12,int(np.ceil(len(labels)/span)))).round().astype(int))
        layout=initial_layout(cap,span)
        scores=[]
        for batch in (starts[:6],starts[6:]):
            if not len(batch):
                continue
            full=torch.stack([read_clip(cap,s,s+span,False) for s in batch]).to(device)
            original=net(full).sigmoid().flatten().tolist()
            changed=original
            if layout:
                crop=CroppedCapture(cap,layout)
                local=torch.stack([read_clip(crop,s,s+span,False) for s in batch]).to(device)
                changed=net(local).sigmoid().flatten().tolist()
            scores.extend(zip(original,changed))
    finally:
        cap.release()
    i=max(range(len(starts)),key=lambda j:max(scores[j]))
    window=None
    if max(scores[i])>=threshold:
        window=dict(start_frame=int(starts[i]),end_frame_exclusive=int(starts[i])+span,
                    full_score=scores[i][0],trim_score=scores[i][1])
    return dict(id=row["id"],sha=row["sha"],group=row["group"],fps=fps,sampled=len(starts),window=window)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","checkpoint","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--exclude-reviews",type=Path,nargs="+",required=True)
    args=parser.parse_args()
    manifest=Path(__file__).parent/"veri/egitim_ayrimi_v1.jsonl"
    rows=[r for r in map(json.loads,manifest.read_text(encoding="utf8").splitlines())
          if r["source"]=="UBI" and r["indoor_fixed"]]
    previous=roles(rows)
    groups={r["group"] for subset in previous.values() for r in subset}
    excluded_ids=set()
    for path in args.exclude_reviews:
        excluded_ids.update(r["id"] for r in json.loads(path.read_text(encoding="utf8"))["records"])
    groups.update(r["group"] for r in rows if r["id"] in excluded_ids)
    selected=[]
    for row in sorted(rows,key=lambda r:hashlib.sha256(("negative-bank-v1/"+r["sha"]).encode()).digest()):
        if row["split"]=="egitim" and not row["label"] and row["group"] not in groups:
            selected.append(row)
            groups.add(row["group"])
            if len(selected)==100:
                break
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net,device,t=video.load_model(args.checkpoint,args.checkpoint.stat().st_mtime_ns)
    if t!=.82:
        raise ValueError("Unexpected model threshold")
    records=[]
    for i,r in enumerate(selected,1):
        records.append(inspect(r,args.root,net,device,t))
        if i%25==0:
            print(i,"/",len(selected),flush=True)
    report=dict(selection="Independent of scores, 100 source-labelled normal training groups outside the paired "
                "fit/calibration, validation and reviewer groups. Up to 12 uniformly spaced windows per video. "
                "One strongest triggering window per video, for future training review only.",
                checkpoint_sha=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),threshold=t,
                sampled_windows=sum(r["sampled"] for r in records),
                hard_negative_videos=sum(r["window"] is not None for r in records),records=records)
    args.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print("Hard negative videos:",report["hard_negative_videos"],"of",len(records),flush=True)


if __name__=="__main__":
    main()
