"""Combine independently fitted VioPeru and R3D video scores by municipality."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F

import belediye
from ortak import BASE_CUT,HERE,digest,logit,read,sigmoid,write
from vioperu_veri import ROOT


def mix_head(x,y):
    features=torch.tensor(x,dtype=torch.float64)
    truth=torch.tensor(y,dtype=torch.float64)
    theta=torch.zeros(3,dtype=torch.float64,requires_grad=True)
    optimizer=torch.optim.LBFGS([theta],max_iter=40,line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        z=features@theta[:2]+theta[2]
        weights=torch.where(truth>0,.5/truth.sum(),.5/(len(truth)-truth.sum()))
        loss=(F.binary_cross_entropy_with_logits(z,truth,reduction="none")*weights).sum()
        loss=loss+.10*theta[:2].square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return theta.detach().numpy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    args=parser.parse_args()
    repo=args.project/"kumulatif-ogrenme"
    sys.path.insert(0,str(repo/"ml"))
    from ortak_alarm_deneyi import source_grid
    from zaman_olcumu import video

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    fitted=read(HERE/"belediye-sonuclar.json")
    baseline=read(HERE/"lstm-sonuclar.json")["cohorts"]["VioPeru"]["records"]
    base_test={r["path"]:max(r["base"]) for r in baseline}
    manifest=read(ROOT/"manifest.json")
    archived=HERE/("belediye-cache-"+digest(Path(belediye.__file__))[:12])
    cache=HERE/"birlesim-r3d"
    cache.mkdir(exist_ok=True)
    blocked={name for name,_ in fitted["near_duplicate_train_exclusions"]}
    blocked.update(fitted["exact_duplicate_train_exclusions"])
    weights=repo/"backend/models/ubi_r3d18.pt"
    net,device,cut=video.load_model(weights,weights.stat().st_mtime_ns)
    if cut!=BASE_CUT:
        raise ValueError("Unexpected baseline.")
    scores={}
    features=[]
    for i,row in enumerate(manifest["records"],1):
        if row["path"] in blocked:
            continue
        sha=row["sha256"]
        path=ROOT/row["path"]
        if digest(path)!=sha:
            raise ValueError(f"Changed source recording: {path}")
        features.append(read(archived/(sha+".json")))
        saved=cache/(sha+".json")
        if not saved.exists():
            grid=source_grid(path)
            cap=cv2.VideoCapture(str(path))
            try:
                with torch.inference_mode():
                    predictions=[q for batch in video.normalized_batches(cap,grid["starts"],grid["span"],device)
                                 for q in net(batch).sigmoid().flatten().tolist()]
            finally:
                cap.release()
            write(saved,dict(path=row["path"],peak=max(predictions)))
        scores[row["path"]]=read(saved)["peak"]
        if i%25==0:
            print(f"R3D adaptation scores: {i}/{len(manifest['records'])}",flush=True)
    results=[]
    folds={}
    for city,fold in fitted["folds"].items():
        _,cal=belediye.split_training(features,city)
        old=fold["candidates"]["mixed"]
        mvit=old["model"]
        x=np.asarray([[logit(scores[r["path"]]),logit(belediye.video_score(r,mvit))] for r in cal])
        center,spread=x.mean(0),x.std(0).clip(.1)
        y=np.asarray([r["label"] for r in cal])
        theta=mix_head((x-center)/spread,y)
        calibration=[sigmoid(float(z)) for z in ((x-center)/spread)@theta[:2]+theta[2]]
        negatives=[value for value,label in zip(calibration,y,strict=True) if not label]
        allowed=int(.20*len(negatives))
        choices=[0.]+[float(np.nextafter(value,np.inf)) for value in negatives]
        selected=min(c for c in choices if sum(value>=c for value in negatives)<=allowed)
        eval_rows=[]
        for record in old["decisions"]:
            r3d=base_test[record["path"]]
            inputs=(np.asarray([logit(r3d),logit(record["score"])])-center)/spread
            fused=sigmoid(float(inputs@theta[:2]+theta[2]))
            eval_rows.append(dict(record,score=fused,alarm=fused>=selected))
        measured=belediye.summarize(eval_rows)
        folds[city]=dict(threshold=selected,measured=measured,center=center.tolist(),scale=spread.tolist(),
                         weights=theta.tolist(),records=eval_rows)
        results.extend(eval_rows)
        print(city,measured,flush=True)
    combined=belediye.summarize(results)
    print("Held municipality aggregate",combined,flush=True)
    write(HERE/"birlesim-sonuclar.json",dict(
        scope="Video-level blend and cutoff fitted on publisher train only, excluding the test municipality.",
        aggregate=combined,folds=folds,base=fitted["base"],previous_mixed=fitted["aggregate"]["mixed"]))


if __name__=="__main__":
    main()
