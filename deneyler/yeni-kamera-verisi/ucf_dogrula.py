"""Verify the original timed UCF subset and replay two already fixed detectors."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models.video import mvit_v2_s


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "model-karsilastirma"
sys.path.insert(0, str(OLD))
import mvit
from ortak import digest, logit, read, sigmoid, write


SETTINGS = {
    "Fighting003_x264.mp4": "Kapalı kamusal alan",
    "Fighting018_x264.mp4": "Üstü kapalı geçit",
    "Fighting033_x264.mp4": "Üstü kapalı koridor",
    "Fighting042_x264.mp4": "Kapalı bina girişi",
    "Fighting047_x264.mp4": "Kapalı atölye",
}


def small_hash(frame):
    grey = cv2.cvtColor(cv2.resize(frame, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    if grey.std() < 12:
        return None
    vector = cv2.dct(grey.astype(np.float32))[:8, :8].ravel()[1:]
    return int.from_bytes(np.packbits(vector > np.median(vector)).tobytes(), "big")


def reference_index(project):
    hashes = {}
    for folder in (project/"work/veri/parmakizleri", project/"work/veri/vioperu-50/fingerprints"):
        for file in folder.glob("*.json"):
            vector = read(file)
            if isinstance(vector, list) and sum(v is not None for v in vector) >= 3:
                hashes[file.stem] = vector
    buckets = defaultdict(list)
    for sha, vector in hashes.items():
        for position, value in enumerate(vector):
            if value is not None:
                for shift in range(0, 64, 8):
                    buckets[(shift, (value >> shift) & 255)].append((sha, position, value))
    return hashes, buckets


def screen(path, fps, n_frames, old, buckets):
    sequence = []
    cap = cv2.VideoCapture(str(path))
    try:
        every = max(1, round(fps / 2))
        for index in range(n_frames):
            if not cap.grab():
                break
            if index % every:
                continue
            ok, frame = cap.retrieve()
            if ok and (h := small_hash(frame)) is not None:
                sequence.append((index, h))
    finally:
        cap.release()
    candidates = defaultdict(set)
    for frame, value in sequence:
        found = set()
        for shift in range(0,64,8):
            found.update((sha,j) for sha,j,probe in buckets[(shift, (value>>shift)&255)]
                         if (value^probe).bit_count()<=5)
        for sha,j in found:
            candidates[sha].add((frame,j))
    potential = []
    for sha, pairs in candidates.items():
        vector = old[sha]
        ordered = sorted(pairs)
        matched = set()
        for a, j in ordered:
            for c, k in ordered:
                if not a < c or not j+1 < k or (vector[j]^vector[k]).bit_count()<8:
                    continue
                if any(a < b < c and j < i < k for b,i in ordered):
                    matched.add((a,c))
                    break
            if matched:
                break
        if matched:
            potential.append(dict(reference_sha=sha,new_frames=list(min(matched))))
    return len(sequence), potential


def result(row, scores, threshold, alarm_intervals):
    times = [
        s + row["span"] for s,p in zip(row["starts"],scores,strict=True) if p>=threshold
    ]
    supported = [
        bool(any(start <= frame < end for frame in times))
        for start,end in row["truth"]
    ]
    delay = [
        next(((frame-start)/row["fps"] for frame in times if start <= frame < end),None)
        for start,end in row["truth"]
    ]
    return dict(threshold=threshold, highest_score=max(scores), timed_events=sum(supported),
                first_timed_delay_seconds=delay,
                alarm_intervals=alarm_intervals(row["starts"],scores,row["span"],row["fps"],threshold))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    project=parser.parse_args().project
    repo=project/"kumulatif-ogrenme"
    sys.path.insert(0,str(repo/"ml"))
    from ortak_alarm_deneyi import source_grid
    from zaman_olcumu import video

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    hashes,buckets=reference_index(project)
    if len(hashes)<3500:
        raise ValueError("Historic fingerprint inventory is incomplete.")
    doc=read(HERE/"ucf-resmi-test-manifest.json")
    audited=[]
    for record in doc["records"]:
        path=HERE/"ucf-fighting"/record["path"]
        if digest(path)!=record["sha256"]:
            raise ValueError(f"Changed source: {path}")
        row=source_grid(path)
        truth=[]
        for start,end in record["source_intervals_frames"]:
            if not 0<=start<min(end,row["frames"]) or end>row["frames"]+1:
                raise ValueError(f"Invalid time annotation: {path}:{start}:{end}")
            truth.append([start,min(end,row["frames"])])
        count,matches=screen(path,row["fps"],row["frames"],hashes,buckets)
        if count<3:
            raise ValueError(f"Insufficient frames for a visual overlap screen: {path}")
        audited.append(dict(record,**row,truth=truth,view=SETTINGS[path.name],
                            fingerprint_frames=count,exact_overlap=record["sha256"] in hashes,
                            visual_overlap_candidates=matches))
        print("UCF provenance",path.name,count,len(matches),flush=True)
    write(HERE/"ucf-kamera-envanteri.json",dict(
        source=doc["source"],historic_files_with_fingerprints=len(hashes),records=audited,
        notes="Setting visually reviewed on sampled frames. Near-duplicate screen is heuristic. "
              "A one-frame overrun in the official source timestamp is clamped to the decoded length."
    ))
    checkpoint=repo/"backend/models/ubi_r3d18.pt"
    candidate=OLD/"mvit_v2_s-ae3be167.pth"
    if digest(checkpoint)!=mvit.BASE_SHA or digest(candidate)!=mvit.WEIGHT_SHA:
        raise ValueError("Unexpected detector weights.")
    base,device,cut=video.load_model(checkpoint,checkpoint.stat().st_mtime_ns)
    net=mvit_v2_s(weights=None)
    net.load_state_dict(torch.load(candidate,map_location="cpu",weights_only=True))
    net.head=nn.Identity()
    net.to(device).eval()
    frozen=read(OLD/"mvit-karar.json")
    out=[]
    for row in audited:
        if row["exact_overlap"] or row["visual_overlap_candidates"]:
            continue
        path=HERE/"ucf-fighting"/row["path"]
        cap=cv2.VideoCapture(str(path))
        try:
            with torch.inference_mode():
                raw=[p for batch in video.normalized_batches(cap,row["starts"],row["span"],device)
                     for p in base(batch).sigmoid().flatten().tolist()]
        finally:
            cap.release()
        selected=[i for i,p in enumerate(raw) if p>=mvit.FLOOR]
        feats=mvit.embeddings(net,device,path,[(row["starts"][i],row["starts"][i]+row["span"]) for i in selected])
        scores=[0.]*len(raw)
        for i,feat in zip(selected,feats,strict=True):
            scores[i]=sigmoid((logit(raw[i])+logit(mvit.score_feats(feat,frozen["head"])))/2)
        before=result(row,raw,cut,video.alarm_intervals)
        after=result(row,scores,frozen["calibration"]["threshold"],video.alarm_intervals)
        out.append(dict(path=row["path"],truth=row["truth"],base=before,candidate=after))
        print("Timed alarms",row["path"],before["timed_events"],after["timed_events"],flush=True)
    write(HERE/"ucf-ilk-test-sonuclari.json",dict(
        scope="Publisher-timed positive videos only; no thresholds or heads fitted here. No false-alarm rate "
              "can be inferred from this positive cohort.",
        evaluated=len(out), excluded_by_overlap_screen=len(audited)-len(out),
        base_timed_events=sum(r["base"]["timed_events"] for r in out),
        candidate_timed_events=sum(r["candidate"]["timed_events"] for r in out),records=out,
    ))


if __name__=="__main__":
    main()
