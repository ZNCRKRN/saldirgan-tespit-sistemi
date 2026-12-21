"""Learn a video-level MViT head while holding out each VioPeru municipality."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import sys

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.video import mvit_v2_s

import mvit
from ortak import HERE,digest,read,write
from vioperu_veri import ROOT,REVISION


def stable(value):
    return hashlib.sha256(("vioperu-city-v1/"+value).encode()).digest()


def fit_video_head(rows,strong):
    width=len(rows[0]["embeddings"][0])
    flat=torch.tensor([v for r in rows for v in r["embeddings"]],dtype=torch.float64)
    center=flat.mean(0)
    scale=flat.std(0).clamp_min(.10)
    max_windows=max(len(r["embeddings"]) for r in rows)
    x=torch.zeros((len(rows),max_windows,width),dtype=torch.float64)
    mask=torch.zeros((len(rows),max_windows),dtype=torch.bool)
    for i,r in enumerate(rows):
        features=torch.tensor(r["embeddings"],dtype=torch.float64)
        x[i,:len(features)]=(features-center)/scale
        mask[i,:len(features)]=True
    labels=torch.tensor([r["label"] for r in rows],dtype=torch.float64)
    counts=Counter((r["city"],r["label"]) for r in rows)
    weigh=torch.tensor([1/(len(counts)*counts[(r["city"],r["label"])]) for r in rows],dtype=torch.float64)
    if strong:
        sx=(torch.tensor([r["feat"] for r in strong],dtype=torch.float64)-center)/scale
        sy=torch.tensor([r["label"] for r in strong],dtype=torch.float64)
        sn=Counter(r["label"] for r in strong)
        sw=torch.tensor([.5/sn[r["label"]] for r in strong],dtype=torch.float64)
    w=torch.zeros(width,dtype=torch.float64,requires_grad=True)
    bias=torch.zeros((),dtype=torch.float64,requires_grad=True)
    optimizer=torch.optim.LBFGS([w,bias],max_iter=65,line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        # Soft maximum has one target per complete video.
        logits=(x@w+bias).masked_fill(~mask,float("-inf"))
        pooled=(torch.logsumexp(2*logits,dim=1)-mask.sum(1).log())/2
        bag=(F.binary_cross_entropy_with_logits(pooled,labels,reduction="none")*weigh).sum()
        penalty=.06*w.square().sum()
        if strong:
            timed=(F.binary_cross_entropy_with_logits(sx@w+bias,sy,reduction="none")*sw).sum()
            loss=.75*bag+.25*timed+penalty
        else:
            loss=bag+penalty
        loss.backward()
        return loss

    optimizer.step(closure)
    w=w.detach()/scale
    return dict(weight=w.tolist(),bias=(bias.detach()-center@w).item())


def video_score(row,model):
    logits=np.asarray(row["embeddings"])@np.asarray(model["weight"])+model["bias"]
    pooled=(np.logaddexp.reduce(2*logits)-np.log(len(logits)))/2
    return mvit.sigmoid(pooled)


def summarize(rows):
    c=Counter(("tp" if r["alarm"] else "fn") if r["label"] else ("fp" if r["alarm"] else "tn") for r in rows)
    tp,fp,tn,fn=(c[k] for k in ("tp","fp","tn","fn"))
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,accuracy=(tp+tn)/len(rows),
                balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2)


def decide(rows,model,cut):
    out=[]
    for row in rows:
        score=video_score(row,model)
        out.append(dict(path=row["path"],city=row["city"],label=row["label"],score=score,alarm=score>=cut))
    return out


def calibrate(rows,model):
    scored=decide(rows,model,0.)
    positives=sum(r["label"] for r in scored)
    allowed_fp=int(.20*(len(scored)-positives))
    cuts=[0.]+[float(np.nextafter(r["score"],np.inf)) for r in scored if not r["label"]]
    cut=min(c for c in cuts if sum(not r["label"] and r["score"]>=c for r in scored)<=allowed_fp)
    result=summarize([dict(r,alarm=r["score"]>=cut) for r in scored])
    return cut,result


def split_training(pool,held_city):
    fit,cal=[],[]
    strata={(r["city"],r["label"]) for r in pool if r["city"]!=held_city}
    if len(strata)!=4:
        raise ValueError(f"Incomplete training classes outside {held_city}")
    for city,label in sorted(strata):
        subset=sorted((r for r in pool if (r["city"],r["label"])==(city,label)),key=lambda r:stable(r["sha256"]))
        if len(subset)<5:
            raise ValueError(f"Insufficient training clips for {city}/{label}")
        cal.extend(subset[::5])
        fit.extend(r for i,r in enumerate(subset) if i%5)
    return fit,cal


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    args=parser.parse_args()
    repo=args.project/"kumulatif-ogrenme"
    sys.path.insert(0,str(repo/"ml"))
    from ortak_alarm_deneyi import source_grid
    from vioperu_50_test import sample,similar

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    root=args.project/"work/veri/vioperu-50"
    train=read(ROOT/"manifest.json")
    test=read(root/"manifest.json")
    if train["revision"]!=REVISION or test["revision"]!=REVISION:
        raise ValueError("Unexpected dataset revision.")
    if {r["sha256"] for r in train["records"]} & {r["sha256"] for r in test["records"]}:
        raise ValueError("Exact content overlap between training and validation.")
    unique = {}
    exact_duplicates = []
    for row in train["records"]:
        previous = unique.get(row["sha256"])
        if previous is None:
            unique[row["sha256"]] = row
            continue
        if (previous["label"], previous["city"]) != (row["label"], row["city"]):
            raise ValueError("Identical source clips have conflicting labels or locations.")
        exact_duplicates.append(row["path"])
    training = list(unique.values())
    cache=HERE/("belediye-cache-"+digest(Path(__file__))[:12])
    cache.mkdir(exist_ok=True)
    fingerprints=cache/"phash"
    fingerprints.mkdir(exist_ok=True)
    indexed=[]
    for records,where in ((training,ROOT),(test["records"],root)):
        for row in records:
            path=where/row["path"]
            if digest(path)!=row["sha256"]:
                raise ValueError(f"Changed video: {path}")
            city=re.search(r"(and|sanj|tala)\.avi$",row["path"],re.IGNORECASE)
            if not city:
                raise ValueError(f"Missing city tag: {path}")
            indexed.append((path,dict(row,city=city.group(1).lower())))
    with ThreadPoolExecutor(max_workers=4) as workers:
        hashes=dict(workers.map(sample,[(row["path"],path,row["sha256"],fingerprints) for path,row in indexed]))
    training_names={r["path"] for r in training}
    test_names={r["path"] for r in test["records"]}
    test_hashes=[(n,hashes[n]) for n in sorted(test_names)]
    exclusions=[]
    for name in sorted(training_names):
        row_hash=hashes[name]
        for other,other_hash in test_hashes:
            if similar(row_hash,other_hash):
                exclusions.append((name,other))
    blocked={name for name,_ in exclusions}
    print("Visual overlap candidates excluded:",len(blocked),flush=True)

    model_path=HERE/"mvit_v2_s-ae3be167.pth"
    if digest(model_path)!=mvit.WEIGHT_SHA or not torch.cuda.is_available():
        raise ValueError("Expected verified PyTorch MViTv2 on CUDA.")
    device=torch.device("cuda")
    net=mvit_v2_s(weights=None)
    net.load_state_dict(torch.load(model_path,map_location="cpu",weights_only=True))
    net.head=nn.Identity()
    net=net.to(device).eval()
    fit,test_rows=[],[]
    for i,(path,row) in enumerate(indexed,1):
        if row["path"] in blocked:
            continue
        key=cache/(row["sha256"]+".json")
        if not key.exists():
            timing=source_grid(path)
            intervals=[(a,a+timing["span"]) for a in timing["starts"]]
            feats=mvit.embeddings(net,device,path,intervals)
            write(key,dict(path=row["path"],sha256=row["sha256"],city=row["city"],label=row["label"],embeddings=feats))
        entry=read(key)
        (fit if row["path"] in training_names else test_rows).append(entry)
        if i%25==0 or i==len(indexed):
            print(f"VioPeru features {i}/{len(indexed)}",flush=True)
    family=HERE/("mvit-cache-"+digest(Path(mvit.__file__))[:12])
    strong=[r for f in sorted(family.glob("fit-*.json")) for r in read(f)]
    if len(strong)<100:
        raise ValueError("Expected verified UBI training clips.")
    cities=sorted({r["city"] for r in test_rows})
    if len(test_rows)!=50 or len(cities)!=3:
        raise ValueError("Expected 50 balanced evaluation clips from three municipalities.")
    combined_results={"same_domain":[],"mixed":[]}
    folds={}
    for city in cities:
        train_rows,cal_rows=split_training(fit,city)
        test_part=[r for r in test_rows if r["city"]==city]
        details={}
        for name,clean in (("same_domain",[]),("mixed",strong)):
            model=fit_video_head(train_rows,clean)
            cut,cal=calibrate(cal_rows,model)
            predictions=decide(test_part,model,cut)
            details[name]=dict(threshold=cut,calibration=cal,measured=summarize(predictions),
                               decisions=predictions,model=model)
            combined_results[name].extend(predictions)
        folds[city]=dict(fit=len(train_rows),calibration=len(cal_rows),test=len(test_part),candidates=details)
        print("Held municipality",city,{k:v["measured"] for k,v in details.items()},flush=True)
    aggregate={name:summarize(records) for name,records in combined_results.items()}
    previous=read(repo/"ml/veri/vioperu_50_test.json")["summary"]
    print("Aggregate",aggregate,flush=True)
    write(HERE/"belediye-sonuclar.json",dict(
        scope="Video-level VioPeru comparison. Each municipality is excluded from head training and calibration "
              "for its own predictions. Inner calibration split is stratified by city/label; camera metadata is unavailable.",
        base={key:previous[key] for key in ("tp","fp","tn","fn","accuracy")},
        official_training_files=len(train["records"]),near_duplicate_train_exclusions=exclusions,
        exact_duplicate_train_exclusions=exact_duplicates,
        total_fit_pool=len(fit), strong_verified_ubi_windows=len(strong),folds=folds,aggregate=aggregate,
    ))


if __name__=="__main__":
    main()
