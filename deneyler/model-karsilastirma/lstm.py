"""Compare the existing LSTM and R3D-18 on the same completed scan times."""

import argparse
from pathlib import Path
import sys

import cv2
import torch

from ortak import BASE_CUT, HERE, clips, digest, known_sources, logit, sigmoid, write


@torch.inference_mode()
def lstm_scores(row, path, classifier):
    context = max(1, round(5.0*row["fps"]))
    ends = [i+row["span"] for i in row["starts"]]
    intervals = [(max(0,end-context),end) for end in ends]
    scores = []
    batch = []
    for i,frames in enumerate(clips(path, intervals, classifier.num_frames),1):
        batch.append(classifier._to_tensor(frames))
        if len(batch)==3 or i==len(intervals):
            p, _ = classifier.model(torch.cat(batch).to(classifier.device))
            scores.extend(p.flatten().tolist())
            batch.clear()
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    project = parser.parse_args().project
    repo = project / "kumulatif-ogrenme"
    sys.path.insert(0,str(repo/"ml"))
    from ortak_alarm_deneyi import group_metrics, source_grid
    from zaman_olcumu import video
    from app.ml.violence_classifier import ViolenceClipClassifier

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    weights = repo/"backend/models/best_model.pth"
    checkpoint = repo/"backend/models/ubi_r3d18.pt"
    classifier = ViolenceClipClassifier(weights)
    base, device, threshold = video.load_model(checkpoint, checkpoint.stat().st_mtime_ns)
    if threshold!=BASE_CUT:
        raise ValueError("Unexpected R3D-18 threshold.")
    report={}
    for group, items in known_sources(project).items():
        records=[]
        for i,(path,item) in enumerate(items,1):
            if "sha256" in item and digest(path)!=item["sha256"]:
                raise ValueError(f"Input changed: {path}")
            row = source_grid(path)
            cap=cv2.VideoCapture(str(path))
            try:
                with torch.inference_mode():
                    raw=[v for x in video.normalized_batches(cap,row["starts"],row["span"],device)
                         for v in base(x).sigmoid().flatten().tolist()]
            finally:
                cap.release()
            if group=="VioPeru" and (abs(max(raw)-item["score"])>.001 or (max(raw)>=threshold)!=item["alarm"]):
                raise ValueError(f"Baseline API score did not reproduce: {path}")
            old=lstm_scores(row,path,classifier)
            blend=[sigmoid((logit(a)+logit(b))/2) for a,b in zip(raw,old,strict=True)]
            records.append(dict(path=item["path"],label=item["label"],**row,base=raw,lstm=old,blend=blend))
            if i%10==0 or i==len(items):
                print(group,i,len(items),flush=True)
        comparison={}
        for key,cut in (("base",BASE_CUT),("lstm",.80),("blend",BASE_CUT)):
            comparison[key]=group_metrics([dict(label=r["label"],scores=r[key]) for r in records],cut)
        report[group]=dict(metrics=comparison,records=records)
        print(group,comparison,flush=True)
        write(HERE/"lstm-sonuclar.json",dict(
            scope="Offline comparison at fixed thresholds; the live pipeline integrates temporal filters separately.",
            resnet_sha=digest(weights),r3d_sha=digest(checkpoint),cohorts=report))


if __name__=="__main__":
    main()
