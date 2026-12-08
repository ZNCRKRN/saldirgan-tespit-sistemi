"""Retrain the residual head with whole-video supervision from two additional training sources."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from esit_yanlis_alarm import BASE_THRESHOLD, load_features, measure, score_features, select_threshold
from ilk_egitim import atomic_save, matches
from ortak_alarm_deneyi import camera_pair_metrics, group_metrics, source_grid
from zaman_olcumu import video
from zor_kesit_egitimi import BOUNDARY, DATA, arrays, digest, lines, read, setup


@torch.inference_mode()
def features(path, net, device):
    timing=source_grid(path)
    cap=cv2.VideoCapture(str(path))
    try:
        return torch.cat([net(x).cpu() for x in video.normalized_batches(
            cap,timing["starts"],timing["span"],device)])
    finally:
        cap.release()


def score_groups(rows, work, net, original, device, cache):
    results=[]
    for i,r in enumerate(rows,1):
        path=work/r["path"]
        if not matches(path,r["sha"]):
            raise ValueError(f"File checksum mismatch: {path}")
        dest=cache/(r["sha"]+".pt")
        if dest.exists():
            x=torch.load(dest,map_location="cpu",weights_only=True)
        else:
            x=features(path,net,device)
            atomic_save(x,dest)
        if x.ndim!=2 or x.shape[0]<1 or x.shape[1]!=512 or not torch.isfinite(x).all():
            raise ValueError(f"Unexpected clip features: {path}")
        with torch.inference_mode():
            full=original(x.to(device)).flatten().cpu()
        results.append((r,x,full))
        if i%40==0:
            print("Multi-source clips:",i,"/",len(rows),flush=True)
    return results


def fit_head(ubi, replay, old):
    full_data=[arrays(ubi[k],False) for k in ("hard_pos","hard_neg","replay")]
    replay_x,replay_full,replay_y=[],[],[]
    sources=Counter((r["source"],r["label"]) for r,_,_ in replay)
    weights=[]
    for r,x,full in replay:
        with torch.no_grad():
            old_score=full+x@old["weight"]+old["bias"]
        # The strongest window represents a labelled recording. Normal video
        # contributes its most confusing window rather than a random still.
        i=torch.argmax(old_score)
        replay_x.append(x[i])
        replay_full.append(full[i])
        replay_y.append(r["label"])
        weights.append(1/(len(sources)*sources[r["source"],r["label"]]))
    x,y,base=torch.stack(replay_x),torch.tensor(replay_y,dtype=torch.float32),torch.stack(replay_full)
    weights=torch.tensor(weights)
    train=torch.cat([a for a,_,_ in full_data]+[x])
    mean,std=train.mean(0),train.std(0).clamp_min(.1)
    groups=[((a-mean)/std,b,c) for a,b,c in full_data]
    x=(x-mean)/std
    w=nn.Parameter(torch.zeros_like(mean))
    b=nn.Parameter(torch.zeros(()))
    optimizer=torch.optim.LBFGS([w,b],max_iter=80,line_search_fn="strong_wolfe")
    def loss_fn():
        optimizer.zero_grad()
        loss=.10*w.square().sum()+.40*(F.binary_cross_entropy_with_logits(
            base+x@w+b-BOUNDARY,y,reduction="none")*weights).sum()
        for (a,initial,labels), importance in zip(groups,(.14,.14,.32),strict=True):
            correction=a@w+b
            loss=loss+importance*F.binary_cross_entropy_with_logits(initial+correction-BOUNDARY,labels)
            if importance==.32:
                loss=loss+.12*F.smooth_l1_loss(correction,torch.zeros_like(correction))
        loss.backward()
        return loss
    optimizer.step(loss_fn)
    weight=w.detach()/std
    bias=b.detach()-mean@weight
    if not (torch.isfinite(weight).all() and torch.isfinite(bias)):
        raise ValueError("Nonfinite multi-source classifier")
    return dict(weight=weight,bias=bias,two_views=False)


def decide(indoor, external):
    b,c=indoor["base"],indoor["multi_source"]
    return dict(more_indoor_events=c["intervals_with_completed_alarm"]>b["intervals_with_completed_alarm"],
                preserves_indoor_violence_videos=c["positive_videos_with_alarm"]>=b["positive_videos_with_alarm"],
                preserves_false_alarm_seconds=c["normal_alarm_seconds"]<=b["normal_alarm_seconds"],
                no_more_external_normal_alarms=all(d["multi_source"]["fp"]<=d["base"]["fp"] for d in external.values()),
                preserves_external_violence=all(d["multi_source"]["tp"]>=d["base"]["tp"] for d in external.values()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("work","checkpoint","previous_head","examples","indoor","indoor_cache","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    manifest=lines(DATA/"egitim_ayrimi_v1.jsonl")
    index={r["id"]:r for r in manifest}
    fit=[r for r in manifest if r["source"] in ("AIRTLab","SCFD") and r["split"]=="egitim"]
    validation=[r for r in manifest if r["source"] in ("AIRTLab","SCFD") and r["split"]=="dogrulama"]
    previous=torch.load(args.previous_head,map_location="cpu",weights_only=True)
    bundle=torch.load(args.examples,map_location="cpu",weights_only=True)
    base_sha=digest(args.checkpoint)
    if previous["base_sha"]!=base_sha or bundle["base_sha"]!=base_sha:
        raise ValueError("Training inputs use different checkpoints")
    training=fit+bundle["hard_pos"]+bundle["hard_neg"]+bundle["replay"]
    evaluation=[r for r in manifest if r["split"] in ("dogrulama","son_test")]
    for field in ("sha","group"):
        if {r[field] for r in training}&{r[field] for r in evaluation}:
            raise ValueError(f"Training and validation share {field}")
    net,original,device=setup(args.checkpoint)
    args.output.mkdir(parents=True,exist_ok=True)
    cache=args.output/(base_sha+"-source-v1")
    cache.mkdir(exist_ok=True)
    old=previous["heads"]["full"]
    replay=score_groups(fit,args.work,net,original,device,cache)
    head=fit_head(bundle,replay,old)
    weights_path=args.output/"cok_kaynakli_aday.pt"
    atomic_save(dict(base_sha=base_sha,threshold=BASE_THRESHOLD,head=head),weights_path)
    scored=score_groups(validation,args.work,net,original,device,cache)
    cross={}
    camera_pairs={}
    for source in ("AIRTLab","SCFD"):
        paired=[(r,x,z) for r,x,z in scored if r["source"]==source]
        rows=dict(base=[dict(r,scores=z.sigmoid().tolist()) for r,_,z in paired])
        for name,h in (("earlier_candidate",old),("multi_source",head)):
            rows[name]=[dict(r,scores=(z+x@h["weight"]+h["bias"]).sigmoid().tolist()) for r,x,z in paired]
        cross[source]={name:group_metrics(part,BASE_THRESHOLD) for name,part in rows.items()}
        if source=="AIRTLab":
            camera_pairs={name:camera_pair_metrics(part,BASE_THRESHOLD) for name,part in rows.items()}
    dev=[r for r in read(args.indoor)["records"] if r["split"]=="dogrulama"]
    rows={"base":dev,"earlier_candidate":[],"multi_source":[]}
    for r in dev:
        x=load_features(args.indoor_cache/(index[r["id"]]["sha"]+".npy"),len(r["starts"]))
        for name,h in (("earlier_candidate",old),("multi_source",head)):
            base,updated=score_features(x,original,h,device)
            if not np.allclose(base,r["scores"],atol=.001,rtol=0):
                raise ValueError(f"Baseline cache differs: {r['id']}")
            rows[name].append(dict(r,scores=updated))
    indoor={name:measure(part,BASE_THRESHOLD) for name,part in rows.items()}
    checks=decide(indoor,cross)
    cutoff,_=select_threshold(rows["multi_source"],indoor["base"]["false_alarm_seconds_per_hour"])
    diagnostic=dict(method="Retrospective cutoff from the development videos, for comparison only.",
                    metrics=measure(rows["multi_source"],cutoff))
    report=dict(checkpoint=base_sha,earlier_candidate=digest(args.previous_head),
                multi_source_sha=digest(weights_path),same_development_false_alarm_load=diagnostic,
                fitted_recordings=[dict(id=r["id"],group=r["group"],sha=r["sha"],label=r["label"]) for r in fit],
                indoor_development=indoor,other_source_development=cross,airtlab_camera_pairs=camera_pairs,
                checks=checks,passed=all(checks.values()))
    (args.output/"sonuclar.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print("Indoor:",indoor,flush=True)
    print("External:",cross,checks,flush=True)
    print("Same development false alarm load:", diagnostic["metrics"], flush=True)


if __name__=="__main__":
    main()
