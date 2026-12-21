"""Train a frozen MViTv2 transfer classifier on verified timed CCTV windows."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.video import mvit_v2_s

from ortak import BASE_CUT, HERE, clips, digest, known_sources, logit, read, sigmoid, write


FLOOR = .10
WEIGHT_SHA = "ae3be16733081f6d1cd40e4ab980ca23d6df6dc6486d15ada05a5e8ab8c9b975"
BASE_SHA = "45fd0386888fb0385dc3973539a51171921558915678918a8238fe3b6fcfd40f"


def preprocess(frames):
    prepared = []
    for frame in frames:
        h,w = frame.shape[:2]
        scale = 224/max(h,w)
        width,height = max(1,round(w*scale)),max(1,round(h*scale))
        x,y = (224-width)//2,(224-height)//2
        canvas = np.full((224,224,3),115,dtype=np.uint8)
        canvas[y:y+height,x:x+width] = cv2.resize(frame,(width,height),interpolation=cv2.INTER_AREA)[:,:,::-1]
        prepared.append(canvas)
    return np.stack(prepared)


@torch.inference_mode()
def embeddings(net, device, path, intervals):
    vectors,batch = [],[]
    for i,frames in enumerate(clips(path,intervals,16),1):
        batch.append(preprocess(frames))
        if len(batch)==4 or i==len(intervals):
            x=torch.from_numpy(np.stack(batch)).to(device).permute(0,4,1,2,3).contiguous().float()
            x=(x/255.-.45)/.225
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
                z=net(x)
            vectors.extend(z.float().cpu().tolist())
            batch.clear()
    return vectors


def split(bundle,index,excluded):
    stages={}
    for stage,tags in (("fit",("hard_pos","hard_neg","replay")),("calibration",("calibration",))):
        pools=defaultdict(dict)
        for tag in tags:
            for e in bundle[tag]:
                row=index[e["id"]]
                if row["split"]!="egitim" or (row["sha"],row["group"])!=(e["sha"],e["group"]):
                    raise ValueError(f"Training identity mismatch: {e['id']}")
                if row["id"] in excluded:
                    continue
                pools[e["id"]][e["start"]]=e
        selected={}
        for name,group in pools.items():
            entries=[]
            for label in (0,1):
                options=sorted((e for e in group.values() if e["label"]==label),
                               key=lambda r:hashlib.sha256(f"mvit-transfer-v1/{name}/{r['start']}".encode()).digest())
                entries.extend(options[:4])
            selected[name]=sorted(entries,key=lambda e:e["start"])
        stages[stage]=selected
    for field in ("group","sha"):
        fit={index[i][field] for i in stages["fit"]}
        cal={index[i][field] for i in stages["calibration"]}
        other={r[field] for r in index.values() if r["split"]!="egitim"}
        if fit & cal or (fit | cal) & other:
            raise ValueError(f"Separation failure: {field}")
    return stages


def fit_head(rows):
    x=torch.tensor([r["feat"] for r in rows],dtype=torch.float64)
    y=torch.tensor([r["label"] for r in rows],dtype=torch.float64)
    group_counts=Counter((r["group"],r["label"]) for r in rows)
    counts=Counter(k[1] for k in group_counts)
    if min(counts[0],counts[1])<10:
        raise ValueError("Insufficient labelled groups.")
    importance=torch.tensor([.5/(group_counts[(r["group"],r["label"])]*counts[r["label"]])
                             for r in rows],dtype=torch.float64)
    center=x.mean(0)
    scale=x.std(0).clamp_min(.1)
    x=(x-center)/scale
    w=torch.zeros(x.shape[1],dtype=x.dtype,requires_grad=True)
    b=torch.zeros((),dtype=x.dtype,requires_grad=True)
    optimizer=torch.optim.LBFGS([w,b],max_iter=60,line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss=(F.binary_cross_entropy_with_logits(x@w+b,y,reduction="none")*importance).sum()
        loss=loss+.04*w.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    scaled=w.detach()/scale
    bias=(b.detach()-center@scaled).item()
    return dict(weight=scaled.tolist(),bias=bias,examples=len(rows),labelled_groups=dict(counts))


def score_feats(vector, head):
    z=np.asarray(vector)@np.asarray(head["weight"])+head["bias"]
    return sigmoid(z)


def choose_calibration(rows, head):
    entries=[]
    for r in rows:
        before=r["base"]
        new=score_feats(r["feat"],head)
        combined=sigmoid((logit(before)+logit(new))/2) if before>=FLOOR else 0.
        entries.append((r["label"],before,combined))
    fp=sum(not y and original>=BASE_CUT for y,original,_ in entries)
    candidates=[FLOOR]+[float(np.nextafter(p,np.inf)) for y,_,p in entries if not y and p>=FLOOR]
    cutoff=min(c for c in candidates if sum(not y and score>=c for y,_,score in entries)<=fp)
    if not np.isfinite(cutoff) or cutoff>=1:
        raise ValueError("No deployable cutoff on calibration.")
    return dict(threshold=cutoff,normal_windows=sum(not y for y,_,_ in entries),
                base_fp=fp,candidate_fp=sum(not y and p>=cutoff for y,_,p in entries),
                base_tp=sum(y and original>=BASE_CUT for y,original,_ in entries),
                candidate_tp=sum(y and p>=cutoff for y,_,p in entries))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    args=parser.parse_args()
    repo=args.project/"kumulatif-ogrenme"
    work=args.project/"work"
    sys.path.insert(0,str(repo/"ml"))
    from esit_yanlis_alarm import measure,select_threshold
    from ortak_alarm_deneyi import group_metrics,source_grid
    from zaman_olcumu import video

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    checkpoint=repo/"backend/models/ubi_r3d18.pt"
    weights=HERE/"mvit_v2_s-ae3be167.pth"
    if digest(weights)!=WEIGHT_SHA or digest(checkpoint)!=BASE_SHA or not torch.cuda.is_available():
        raise ValueError("Expected verified checkpoints and NVIDIA CUDA.")
    base,device,threshold=video.load_model(checkpoint,checkpoint.stat().st_mtime_ns)
    if threshold!=BASE_CUT:
        raise ValueError("Unexpected production cutoff.")
    net=mvit_v2_s(weights=None)
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    net.head=nn.Identity()
    net=net.to(device).eval()
    manifest=repo/"ml/veri/egitim_ayrimi_v1.jsonl"
    index={r["id"]:r for r in map(json.loads,manifest.read_text(encoding="utf-8").splitlines())}
    bundle_file=work/"ubi_alarm_deneyi/kamera_ici/zor_ornekler.pt"
    bundle=torch.load(bundle_file,map_location="cpu",weights_only=True)
    if bundle["base_sha"]!=BASE_SHA:
        raise ValueError("Unexpected training-window bundle.")
    excluded={r["id"] for r in read(repo/"ml/veri/zaman_egitimi_kalite_kontrolu.json")["fit_exclusions"]}
    source=work/"veri/ubi-fights"
    parts=split(bundle,index,excluded)
    cache=HERE/("mvit-cache-"+digest(Path(__file__))[:12])
    cache.mkdir(exist_ok=True)
    cohorts={}
    for stage,groups in parts.items():
        rows=[]
        for i,(name,entries) in enumerate(groups.items(),1):
            raw=index[name]
            path=source/raw["path"]
            file=cache/(stage+"-"+raw["sha"]+".json")
            if not file.exists():
                if digest(path)!=raw["sha"]:
                    raise ValueError(f"Changed training recording: {path}")
                labels=np.loadtxt(source/"annotation"/(path.stem+".csv"),dtype=int)
                if not np.isin(labels,[0,1]).all():
                    raise ValueError(f"Invalid labels: {path}")
                intervals=np.flatnonzero(np.diff(labels,prepend=0,append=0)).reshape(-1,2).tolist()
                if intervals!=raw["intervals"]:
                    raise ValueError(f"Changed labels: {path}")
                times=[(e["start"],e["end"]) for e in entries]
                for (a,b),e in zip(times,entries,strict=True):
                    if not 0<=a<b<=len(labels) or not np.all(labels[a:b]==e["label"]):
                        raise ValueError(f"Ambiguous fit interval: {path}")
                feats=embeddings(net,device,path,times)
                write(file,[dict(group=raw["group"],label=e["label"],start=e["start"],
                                 base=sigmoid(e["full"]),feat=f) for e,f in zip(entries,feats,strict=True)])
            rows.extend(read(file))
            if i%10==0 or i==len(groups):
                print(stage,i,len(groups),flush=True)
        cohorts[stage]=rows
    head=fit_head(cohorts["fit"])
    cal=choose_calibration(cohorts["calibration"],head)
    write(HERE/"mvit-karar.json",dict(head=head,calibration=cal,pretrained_sha=WEIGHT_SHA,
                                     manifest=digest(manifest),bundle=digest(bundle_file)))
    print("Locked calibration",cal,flush=True)

    def compare(row,path,sha):
        name=cache/("evaluate-"+sha+".json")
        if name.exists():
            r=read(name)
            if r["baseline"]!=row["scores"]:
                raise ValueError(f"Changed evaluation baseline: {path}")
            return r["candidate"]
        selected=[i for i,p in enumerate(row["scores"]) if p>=FLOOR]
        result=[0.]*len(row["scores"])
        times=[(row["starts"][i],row["starts"][i]+row["span"]) for i in selected]
        feats=embeddings(net,device,path,times)
        for i,feat in zip(selected,feats,strict=True):
            result[i]=sigmoid((logit(row["scores"][i])+logit(score_feats(feat,head)))/2)
        write(name,dict(baseline=row["scores"],candidate=result))
        return result

    external={}
    for group,items in known_sources(args.project).items():
        rows=[]
        for i,(path,item) in enumerate(items,1):
            sha=digest(path)
            if "sha256" in item and sha!=item["sha256"]:
                raise ValueError(f"Unexpected evaluation file: {path}")
            timing=source_grid(path)
            cap=cv2.VideoCapture(str(path))
            try:
                with torch.inference_mode():
                    raw=[p for x in video.normalized_batches(cap,timing["starts"],timing["span"],device)
                         for p in base(x).sigmoid().flatten().tolist()]
            finally:
                cap.release()
            if group=="VioPeru" and abs(max(raw)-item["score"])>.001:
                raise ValueError(f"Archived application score did not reproduce: {path}")
            row=dict(path=item["path"],label=item["label"],**timing,scores=raw)
            rows.append(dict(row,candidate=compare(row,path,sha)))
            if i%10==0 or i==len(items):
                print("External",group,i,len(items),flush=True)
        stats=dict(base=group_metrics(rows,BASE_CUT),
                   candidate=group_metrics([dict(r,scores=r["candidate"]) for r in rows],cal["threshold"]))
        external[group]=dict(metrics=stats,records=rows)
        print(group,stats,flush=True)
        write(HERE/"mvit-dis-dogrulama.json",dict(calibration=cal,external=external))

    previous=read(work/"ubi_alarm_deneyi/zaman_skorlari.json")["records"]
    dev=[r for r in previous if r["split"]=="dogrulama"]
    updated=[]
    for i,r in enumerate(dev,1):
        origin=index[r["id"]]
        path=source/origin["path"]
        if digest(path)!=origin["sha"]:
            raise ValueError(f"Changed development file: {path}")
        updated.append(dict(r,scores=compare(r,path,origin["sha"])))
        if i%5==0 or i==len(dev):
            print("UBI",i,len(dev),flush=True)
    ub=measure(dev,BASE_CUT)
    uc=measure(updated,cal["threshold"])
    cut,_=select_threshold(updated,ub["false_alarm_seconds_per_hour"])
    matched=measure(updated,max(FLOOR,cut))
    out=dict(
        scope="Fixed detector and frozen MViTv2 encoder. Calibration used separated labelled clips. "
              "The known external cohorts were not used to fit weights or choose the deployed threshold.",
        base_sha=BASE_SHA,calibration=cal,external={k:v["metrics"] for k,v in external.items()},
        ubi=dict(base=ub,candidate=uc,retrospective_same_alarm_budget=matched))
    write(HERE/"mvit-sonuclar.json",out)
    print("UBI results",out["ubi"],flush=True)


if __name__=="__main__":
    main()
