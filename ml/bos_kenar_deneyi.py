"""Paired input ablation for the frozen offline R3D-18 model on fixed indoor cameras."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from alarm_esigi_kontrolu import evaluate
from esik_ilk_uyari import event_peaks
from zaman_olcumu import video


THRESHOLD = .82


def margins(gray, axis):
    # A bar must be nearly uniform black or white across the orthogonal dimension.
    low = (gray <= 14).mean(axis=axis) >= .98
    high = (gray >= 240).mean(axis=axis) >= .98
    for flat, white in ((low, False), (high, True)):
        interior = np.flatnonzero(~flat)
        if not len(interior):
            continue
        a, b = int(interior[0]), len(flat)-1-int(interior[-1])
        if min(a,b) >= 2 and max(a,b) <= len(flat)*.3 and abs(a-b) <= max(3, .025*len(flat)):
            return a,b,white
    return None


def detect_bars(frame):
    # Detect on half resolution for stable edges. Use the original BGR pixels for inference.
    gray = cv2.cvtColor(frame[::2,::2], cv2.COLOR_BGR2GRAY)
    y,x = 0,0
    h,w = gray.shape
    strips = []
    for axis in (0,1,0,1):
        band = margins(gray[y:h,x:w],axis)
        if band is None:
            continue
        a,b,white = band
        if axis==0:
            strips.extend(((x,y,x+a,h,white),(w-b,y,w,h,white)))
            x,w=x+a,w-b
        else:
            strips.extend(((x,y,w,y+a,white),(x,h-b,w,h,white)))
            y,h=y+a,h-b
    if (h-y)*(w-x) >= .92*gray.size or (h-y)*(w-x) < .30*gray.size:
        return None
    return (2*x,2*y,min(2*w,frame.shape[1]),min(2*h,frame.shape[0])), [
        (2*a,2*b,2*c,2*d,white) for a,b,c,d,white in strips]


def initial_layout(cap, span):
    sample=set(np.linspace(0,span-1,min(6,span)).round().astype(int))
    first=None
    for i in range(span):
        ok,frame=cap.read()
        if not ok:
            raise ValueError("Incomplete first window")
        if i in sample:
            layout=detect_bars(frame)
            if layout is None:
                return None
            if first is None:
                first=layout
            if (len(first[1])!=len(layout[1]) or any(a[-1]!=b[-1] for a,b in zip(first[1],layout[1]))
                    or any(abs(a-b)>4 for a,b in zip(first[0],layout[0]))):
                return None
    return first


class CroppedCapture:
    def __init__(self, cap, layout):
        self.cap, self.layout = cap, layout
        self.cropped = self.total = 0

    def read(self):
        ok,frame=self.cap.read()
        if not ok:
            return ok,frame
        return True,self.transform(frame)

    def set(self, key, value):
        return self.cap.set(key,value)

    def grab(self):
        return self.cap.grab()

    def retrieve(self):
        ok,frame=self.cap.retrieve()
        return (True,self.transform(frame)) if ok else (ok,frame)

    def transform(self, frame):
        self.total+=1
        bounds,strips=self.layout
        for x,y,w,h,white in strips:
            # If a shot changes or visible content enters a bar, use the whole frame.
            sample=frame[y+1:h:12,x+1:w:12]
            if not sample.size:
                return frame
            good=(sample>=230).all(axis=2) if white else (sample<=24).all(axis=2)
            if good.mean()<.975:
                return frame
        x,y,w,h=bounds
        self.cropped+=1
        return frame[y:h,x:w]


def rescore(row, path, model, device):
    cap=cv2.VideoCapture(str(path))
    try:
        layout=initial_layout(cap,row["span"])
    finally:
        cap.release()
    if layout is None:
        return row, dict(bounds=None,cropped_frames=0)
    cap=cv2.VideoCapture(str(path))
    wrapped=CroppedCapture(cap,layout)
    try:
        with torch.inference_mode():
            scores=[p for x in video.normalized_batches(wrapped,row["starts"],row["span"],device)
                    for p in model(x).sigmoid().flatten().tolist()]
    finally:
        cap.release()
    if len(scores)!=len(row["scores"]) or wrapped.total!=row["frames"]:
        raise ValueError(f"Incomplete scan: {path}")
    return dict(row,scores=scores),dict(bounds=layout[0],cropped_frames=wrapped.cropped)


def metrics(rows):
    summary=evaluate(rows,THRESHOLD)
    peak=event_peaks(rows)
    summary["intervals_with_completed_alarm"]=sum(e["peak_score"] is not None and e["peak_score"]>=THRESHOLD
                                                  for e in peak["events"])
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for param in ("scores","video_root","checkpoint","cache","output"):
        parser.add_argument(param,type=Path)
    args=parser.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    archive=json.loads(args.scores.read_text(encoding="utf8"))
    rows=[r for r in archive["records"] if r["split"]=="dogrulama"]
    model,device,threshold=video.load_model(args.checkpoint,args.checkpoint.stat().st_mtime_ns)
    if archive["threshold"]!=threshold or threshold!=THRESHOLD:
        raise ValueError("Checkpoint threshold differs from baseline")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    manifest=Path(__file__).parent/"veri/egitim_ayrimi_v1.jsonl"
    by_id={r["id"]:r for r in map(json.loads,manifest.read_text(encoding="utf8").splitlines())}
    checkpoint=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    identity=hashlib.sha256(Path(__file__).read_bytes()+Path(video.__file__).read_bytes()
                            +args.scores.read_bytes()+checkpoint.encode()
                            +f"{cv2.__version__},{torch.__version__},{device}".encode()).hexdigest()
    updated=[]
    records=[]
    for i,r in enumerate(rows):
        path=args.video_root/r["id"]
        with path.open("rb") as f:
            sha=hashlib.file_digest(f,"sha256").hexdigest()
        if sha!=by_id[r["id"]]["sha"]:
            raise ValueError(f"Checksum mismatch: {path}")
        entry=args.cache/(identity+"-"+sha+".json")
        if entry.is_file():
            cached=json.loads(entry.read_text())
            info,scores=cached["layout"],cached["scores"]
            candidate=dict(r,scores=scores)
        else:
            candidate,info=rescore(r,path,model,device)
            tmp=entry.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(layout=info,scores=candidate["scores"])),encoding="utf8")
            tmp.replace(entry)
        updated.append(candidate)
        records.append(dict(id=r["id"],frames=r["frames"],layout=info))
        if (i+1)%5==0 or r["truth"]:
            print(i+1,"/",len(rows),path.stem,info,flush=True)
    before,after=metrics(rows),metrics(updated)
    gates=dict(more_localized_events=after["intervals_with_completed_alarm"]>before["intervals_with_completed_alarm"],
               preserves_half_coverage=after["intervals_covered_at_least_half"]>=before["intervals_covered_at_least_half"],
               preserves_iou50=after["matches_iou50"]>=before["matches_iou50"],
               preserves_positive_videos=after["positive_videos_with_alarm"]>=before["positive_videos_with_alarm"],
               no_more_false_videos=after["normal_videos_with_alarm"]<=before["normal_videos_with_alarm"],
               no_more_false_seconds=after["normal_alarm_seconds"]<=before["normal_alarm_seconds"])
    report=dict(checkpoint=checkpoint, protocol="Offline frozen R3D-18 at 0.82, same temporal windows. "
                "Only stable paired black/white borders present at the first window may be removed. "
                "Full-frame fallback at a layout change. Existing development validation, no new independent test.",
                before=before,after=after,gates=gates,passed=all(gates.values()),videos=records,
                original_events=event_peaks(rows)["events"],candidate_events=event_peaks(updated)["events"])
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print("Summary",before,after,gates,flush=True)


if __name__=="__main__":
    main()
