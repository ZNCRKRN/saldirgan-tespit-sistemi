"""Fine-tune the final R3D convolution using paired action and quiet clips from the same video."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bos_kenar_deneyi import CroppedCapture, initial_layout, metrics
from ilk_egitim import atomic_save, matches, read_clip
from kare_etiketli_zaman import roles
from zaman_olcumu import video


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def spaced(values, count):
    indices=np.linspace(0,len(values)-1,min(count,len(values))).round().astype(int)
    return [values[i] for i in indices]


def choose_clips(n, fps, intervals, label):
    span=min(n, max(1,round(1.6*fps)))
    grid=np.arange(0,n-span+1,max(1,round(.8*fps)))
    if not label:
        return span, [(int(s),) for s in spaced(grid,3)]
    positive=np.zeros(len(grid),bool)
    quiet=np.ones(len(grid),bool)
    guard=round(2*fps)
    for a,b in intervals:
        positive |= (a<=grid) & (grid+span<=b)
        quiet &= (grid+span<=a-guard) | (grid>=b+guard)
    available=grid[quiet].tolist()
    pairs=[]
    for start in spaced(grid[positive],min(3,len(available))):
        other=min(available,key=lambda s:abs(s-start))
        pairs.append((int(start),int(other)))
        available.remove(other)
    return span,pairs


@torch.inference_mode()
def prepare(rows, root, net, device, trim=False):
    # The prefix stays frozen, so every clip needs decoding and prefix inference only once.
    features,base_scores,examples=[],[],[]
    for row in rows:
        path=root/row["path"]
        if not matches(path,row["sha"]):
            raise ValueError(f"Checksum mismatch: {path}")
        labels=np.loadtxt(root/"annotation"/(path.stem+".csv"),dtype=int)
        intervals=np.flatnonzero(np.diff(labels,prepend=0,append=0)).reshape(-1,2).tolist()
        if intervals!=row["intervals"] or not np.isin(labels,[0,1]).all():
            raise ValueError(f"Invalid frame annotations: {path}")
        cap=cv2.VideoCapture(str(path))
        try:
            if int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=len(labels):
                raise ValueError(f"Frame count mismatch: {path}")
            span,selected=choose_clips(len(labels),cap.get(cv2.CAP_PROP_FPS),intervals,row["label"])
            if not selected:
                continue
            starts=[s for group in selected for s in group]
            layout=initial_layout(cap,span) if trim else None
            source=CroppedCapture(cap,layout) if layout else cap
            clips=torch.stack([read_clip(source,s,s+span,False) for s in starts]).to(device)
        finally:
            cap.release()
        mid=net.layer4[0](net.layer3(net.layer2(net.layer1(net.stem(clips)))))
        logits=net.fc(net.avgpool(net.layer4[1](mid)).flatten(1)).flatten()
        offset=len(base_scores)
        features.append(mid.cpu())
        base_scores.extend(logits.cpu().tolist())
        for group in selected:
            indices=list(range(offset,offset+len(group)))
            examples.append(dict(id=row["id"],starts=group,indices=indices))
            offset+=len(group)
    if not features:
        raise ValueError("Empty training or calibration set")
    return torch.cat(features),torch.tensor(base_scores),examples


def head(net, x):
    return net.fc(net.avgpool(net.layer4[1](x)).flatten(1)).flatten()


def quality(logits, examples):
    pred=logits.sigmoid() >= .82
    pairs=[e["indices"] for e in examples if len(e["indices"])==2]
    normal=[e["indices"][0] for e in examples if len(e["indices"])==1]
    pos,quiet=zip(*pairs)
    return dict(pairs=len(pairs), other_normal=len(normal), positive_hits=int(pred[list(pos)].sum()),
                same_video_false=int(pred[list(quiet)].sum()), normal_false=int(pred[normal].sum()),
                correctly_ranked=sum(int(logits[p]>logits[n]) for p,n in pairs))


def paired_loss(logits):
    high,low,other=logits.chunk(3)
    return (.5*F.softplus(-high).mean()+.25*F.softplus(low).mean()+.25*F.softplus(other).mean()
            +.30*F.softplus(1-high+low).mean())


def fit(net, data, device, other_view=None):
    features,baseline,entries=data
    pairs=[e["indices"] for e in entries if len(e["indices"])==2]
    normal=[e["indices"][0] for e in entries if len(e["indices"])==1]
    net.requires_grad_(False)
    conv=net.layer4[1].conv2[0]
    conv.requires_grad_(True)
    net.fc.requires_grad_(True)
    # Keep all batch-normalization statistics frozen on this small training set.
    net.eval()
    conv_lr,fc_lr,epochs=(2e-6,3e-5,2) if other_view is None else (1e-5,1e-4,4)
    opt=torch.optim.AdamW([{"params":conv.parameters(),"lr":conv_lr},
                           {"params":net.fc.parameters(),"lr":fc_lr}],weight_decay=1e-3)
    rng=np.random.default_rng(2209)
    steps=0
    for _ in range(epochs):
        order=rng.permutation(len(pairs))
        replay=rng.permutation(normal).tolist()
        for start in range(0,len(order),4):
            batch=[pairs[k] for k in order[start:start+4]]
            pos,neg=zip(*batch)
            control=[replay[(start+k)%len(replay)] for k in range(len(batch))]
            indices=list(pos)+list(neg)+control
            logits=head(net,features[indices].to(device))
            loss=paired_loss(logits)
            if other_view is not None:
                alternate=head(net,other_view[0][indices].to(device))
                loss=.5*(loss+paired_loss(alternate))+.10*F.smooth_l1_loss(logits,alternate)
            loss=loss+.10*F.smooth_l1_loss(logits,baseline[indices].to(device))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*conv.parameters(),*net.fc.parameters()],2.)
            opt.step()
            steps+=1
    return steps


@torch.inference_mode()
def predictions(net, data, device):
    return torch.cat([head(net,x.to(device)).cpu() for x in data[0].split(8)])


@torch.inference_mode()
def dense_validation(net, device, rows, root, index, trim):
    result=[]
    for i,row in enumerate(rows):
        path=root/row["id"]
        if not matches(path,index[row["id"]]["sha"]):
            raise ValueError(f"Checksum mismatch: {path}")
        cap=cv2.VideoCapture(str(path))
        try:
            if trim:
                probe=cv2.VideoCapture(str(path))
                try:
                    layout=initial_layout(probe,row["span"])
                finally:
                    probe.release()
            source=CroppedCapture(cap,layout) if trim and layout else cap
            scores=[p for x in video.normalized_batches(source,row["starts"],row["span"],device)
                    for p in net(x).sigmoid().flatten().tolist()]
        finally:
            cap.release()
        if len(scores)!=len(row["scores"]):
            raise ValueError(f"Incomplete scan: {path}")
        result.append(dict(row,scores=scores))
        if (i+1)%10==0:
            print("Dense validation",i+1,"/",len(rows),flush=True)
    return metrics(result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for param in ("root","checkpoint","scores","candidate","report"):
        parser.add_argument(param,type=Path)
    parser.add_argument("--exclude-reviews",type=Path,nargs="+",required=True)
    parser.add_argument("--paired-views",action="store_true",
                        help="Train on both the original and trimmed clips and evaluate the trimmed-input candidate")
    args=parser.parse_args()
    if args.checkpoint.resolve()==args.candidate.resolve():
        raise ValueError("Use a separate candidate checkpoint")
    torch.manual_seed(2209)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    data_dir=Path(__file__).parent/"veri"
    manifest=[r for r in map(json.loads,(data_dir/"egitim_ayrimi_v1.jsonl").read_text(encoding="utf8").splitlines())
              if r["source"]=="UBI" and r["indoor_fixed"]]
    split=roles(manifest)
    exclude={r["id"] for r in read(data_dir/"zaman_egitimi_kalite_kontrolu.json")["fit_exclusions"]}
    for path in args.exclude_reviews:
        exclude.update(r["id"] for r in read(path)["records"])
    excluded_groups={r["group"] for r in manifest if r["id"] in exclude}
    net,device,threshold=video.load_model(args.checkpoint,args.checkpoint.stat().st_mtime_ns)
    archive=read(args.scores)
    if threshold!=.82 or threshold!=archive["threshold"]:
        raise ValueError("Unexpected baseline")
    arrays,trimmed={},{}
    for role in ("fit","calibration"):
        rows=[r for r in split[role] if r["group"] not in excluded_groups]
        arrays[role]=prepare(rows,args.root,net,device)
        if args.paired_views:
            trimmed[role]=prepare(rows,args.root,net,device,trim=True)
            if trimmed[role][2]!=arrays[role][2]:
                raise ValueError("Paired views must use identical frames and labels")
        print(role,len(arrays[role][1]),"clips from",len({e["id"] for e in arrays[role][2]}),"videos",flush=True)
    steps=fit(net,arrays["fit"],device,trimmed.get("fit"))
    args.candidate.parent.mkdir(exist_ok=True,parents=True)
    state=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    state["model"]={k:v.detach().cpu() for k,v in net.state_dict().items()}
    atomic_save(state,args.candidate)
    report=dict(threshold=threshold,steps=steps,seed=2209,epochs=4 if args.paired_views else 2,
                paired_views=args.paired_views,
                base_sha=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                candidate_sha=hashlib.sha256(args.candidate.read_bytes()).hexdigest(),subsets={})
    for role,data in arrays.items():
        eval_data=trimmed.get(role,data)
        report["subsets"][role]=dict(before=quality(data[1],data[2]),
                                    after=quality(predictions(net,eval_data,device),data[2]),entries=data[2])
        if args.paired_views:
            report["subsets"][role]["trimmed_before_training"]=quality(eval_data[1],eval_data[2])
            report["subsets"][role]["full_view_after_training"]=quality(predictions(net,data,device),data[2])
    cal=report["subsets"]["calibration"]
    before,after=cal["before"],cal["after"]
    checks=dict(more_positive_hits=after["positive_hits"]>before["positive_hits"],
                preserves_same_scene_false=after["same_video_false"]<=before["same_video_false"],
                preserves_other_false=after["normal_false"]<=before["normal_false"],
                preserves_pair_ranking=after["correctly_ranked"]>=before["correctly_ranked"])
    report["calibration_checks"]=checks
    report["dense_validation"]=None
    print("Calibration",cal["before"],cal["after"],checks,flush=True)
    if all(checks.values()):
        val=[r for r in archive["records"] if r["split"]=="dogrulama"]
        if {r["id"] for r in val}!={r["id"] for r in split["validation"]}:
            raise ValueError("Unexpected validation population")
        report["dense_validation"]=dict(before=metrics(val),after=dense_validation(
            net,device,val,args.root,{r["id"]:r for r in manifest},args.paired_views))
    args.report.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
