"""Evaluate the deployed indoor upload route on a fixed balanced VioPeru subset."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ilk_egitim import metrics
from uygulama_sure_olcumu import video_info
from zor_kesit_egitimi import DATA, digest, lines, read

sys.path.insert(0,str(DATA))
from rlvs_benzerlik import sample


def similar(left,right):
    close=[(i,j) for i,x in enumerate(left) if x is not None
           for j,y in enumerate(right) if y is not None and (x^y).bit_count()<=5]
    for (a,x),(b,y),(c,z) in combinations(close,3):
        if a<b<c and x<y<z and (left[a]^left[c]).bit_count()>=8:
            return True
    return False


def screen(rows, root, references, root_cache):
    sources=lines(DATA/"egitim_ayrimi_v1.jsonl")
    hashes={r["sha"] for r in sources}
    if len(rows)!=50 or Counter(r["label"] for r in rows)!={0:25,1:25}:
        raise ValueError("Balanced 50-file selection expected")
    if len({r["sha256"] for r in rows})!=50 or any(r["sha256"] in hashes for r in rows):
        raise ValueError("Exact duplicate in selection or past datasets")
    root_cache.mkdir(exist_ok=True)
    new=[]
    for row in rows:
        path=root/row["path"]
        if digest(path)!=row["sha256"]:
            raise ValueError(f"File digest mismatch: {path}")
        new.append(sample((row["path"],path,row["sha256"],root_cache)))
    cached=[]
    for row in sources:
        f=references/(row["sha"]+".json")
        if f.is_file():
            values=read(f)
            if sum(x is not None for x in values)>=3:
                cached.append((row["id"],values))
    candidates=[]
    for i,(name,values) in enumerate(new):
        for other,related in cached+new[:i]:
            if similar(values,related):
                candidates.append((name,other))
    return dict(existing_videos_total=len(sources),existing_videos_with_fingerprints=len(cached),
                sample_frames_per_video=7,exact_overlaps=0,visual_similarity_candidates=candidates,
                fewer_than_three_fingerprints=[name for name,h in new if sum(x is not None for x in h)<3])


def test(rows,root):
    from app.config import settings
    from app.routers.stream import router
    app=FastAPI()
    app.include_router(router)
    scores=[]
    with TemporaryDirectory(prefix="vioperu-uploads-") as temp, TestClient(app) as client:
        settings.upload_dir=Path(temp)
        for i,row in enumerate(rows,1):
            path=root/row["path"]
            info=video_info(path)
            with path.open("rb") as stream:
                started=perf_counter()
                response=client.post("/api/analyze",params={"mode":"indoor"},
                                     files={"file":(path.name,stream,"video/x-msvideo")})
                elapsed=perf_counter()-started
            response.raise_for_status()
            data=response.json()
            if data["threshold"]!=.82 or data["model"]!="R3D-18":
                raise ValueError("Unexpected loaded model or threshold")
            scores.append(dict(row,source_seconds=info["source_duration_s"],
                               source_frames=info["source_frames"],source_fps=info["source_fps"],
                               elapsed_s=elapsed,score=data["max_threat_score"],alarm=bool(data["attacker_frames"]),
                               windows=data["processed_frames"],high_windows=data["attacker_frames"],
                               intervals=data["intervals"],first_window=data["first_alert_window"]))
            if i%10==0:
                print(f"API {i}/{len(rows)}",flush=True)
        if list(settings.upload_dir.iterdir()):
            raise ValueError("Temporary uploads remained after completing the requests")
    return scores,digest(settings.model_dir/"ubi_r3d18.pt")


def summarize(rows):
    # Use the endpoint's unrounded alarm decision; displayed scores are rounded.
    result=metrics([dict(label=r["label"],score=float(r["alarm"])) for r in rows],.5)
    normal_s=sum(r["source_seconds"] for r in rows if r["label"]==0)
    false_s=sum(interval["end_s"]-interval["start_s"] for r in rows if r["label"]==0 for interval in r["intervals"])
    return dict(result,specificity=result["tn"]/(result["tn"]+result["fp"]),
                normal_seconds=normal_s,false_alarm_seconds=round(false_s,3),
                false_alarm_seconds_per_normal_camera_hour=round(3600*false_s/normal_s,3),
                windows=sum(r["windows"] for r in rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","prior_fingerprints","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--audit-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    manifest=read(args.root/"manifest.json")
    rows=manifest["records"]
    audit=screen(rows,args.root,args.prior_fingerprints,args.root/"fingerprints")
    print("Overlap screen",audit,flush=True)
    if args.audit_only:
        return
    if audit["visual_similarity_candidates"]:
        raise ValueError("Visually review potential shared footage before testing")
    scored,checkpoint=test(rows,args.root)
    report=dict(source=manifest["source"],revision=manifest["revision"],selection=manifest["selection"],
                overlap_checks=audit,method="Video-level label, actual local POST /api/analyze?mode=indoor response",
                checkpoint_sha=checkpoint,threshold=.82,summary=summarize(scored),records=scored)
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(report["summary"],flush=True)


if __name__=="__main__":
    main()
