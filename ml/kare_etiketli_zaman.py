"""Train a clip occupancy head from UBI frame labels on a frozen R3D-18 backbone."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn

from ilk_egitim import matches, read_clip
from zaman_olcumu import video
from zaman_karsilastir import summarize


def roles(rows):
    train = [r for r in rows if r["split"] == "egitim"]
    positive, normal = [sorted((r for r in train if r["label"] == label),
                               key=lambda r: r["sha"]) for label in (1, 0)]
    groups = dict(fit=positive[12:]+normal[12:70], calibration=positive[:12]+normal[:12],
                  validation=[r for r in rows if r["split"] == "dogrulama"])
    for field in ("sha", "group"):
        assigned = set()
        for group in groups.values():
            keys = {r[field] for r in group}
            if assigned & keys:
                raise ValueError(f"Overlapping {field} in model splits")
            assigned |= keys
    return groups


def training_grid(starts, span, labels, row):
    grid = np.asarray(starts)
    cumulative = np.r_[0, np.cumsum(labels)]
    occupancy = (cumulative[grid+span]-cumulative[grid])/span
    rng = np.random.default_rng(int(row["sha"][:16], 16))
    bins = [grid[occupancy==0], grid[(occupancy>0) & (occupancy<1)], grid[occupancy==1]]
    selected = [rng.choice(values, min(len(values), limit), replace=False)
                for values,limit in zip(bins, (16, 24, 20))]
    return sorted(np.concatenate(selected).astype(int).tolist())


@torch.inference_mode()
def collect(role, row, args, net, head, device, cache, references):
    path = args.root / row["path"]
    if not matches(path, row["sha"]):
        raise ValueError(str(path))
    labels = np.loadtxt(args.root/"annotation"/(path.stem+".csv"), dtype=np.int64)
    truth = row.get("intervals", [])
    if (not np.isin(labels, [0,1]).all() or
            np.flatnonzero(np.diff(labels, prepend=0, append=0)).reshape(-1,2).tolist() != truth):
        raise ValueError(f"Frame labels disagree with manifest: {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = len(labels)
        if n != int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError(f"Frame count mismatch: {path}")
        span, starts = video.starts_for_video(n, fps)
        if role == "fit":
            starts = training_grid(starts, span, labels, row)
        own = cache / (role+"-"+row["sha"]+".npy")
        prior = args.validation_cache / (row["sha"]+".npy")
        if own.is_file():
            x = np.load(own, allow_pickle=False)
        elif role == "validation" and prior.is_file():
            x = np.load(prior, allow_pickle=False)
        else:
            if role == "fit":
                batches = (torch.stack([read_clip(cap,s,s+span,False) for s in starts[i:i+6]]).to(device)
                           for i in range(0,len(starts),6))
            else:
                batches = video.normalized_batches(cap, starts, span, device)
            x = torch.cat([net(batch).cpu() for batch in batches]).numpy()
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as f:
                temp = Path(f.name)
            try:
                with temp.open("wb") as f:
                    np.save(f, x, allow_pickle=False)
                os.replace(temp, own)
            finally:
                temp.unlink(missing_ok=True)
        if x.shape != (len(starts),512) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Corrupt features: {path}")
        scores = head(torch.from_numpy(x)).sigmoid().flatten().tolist()
        if role == "validation":
            ref = references[row["id"]]
            if starts != ref["starts"] or not np.allclose(scores,ref["scores"],atol=2e-5,rtol=0):
                raise ValueError(f"Cached predictions differ from the reference: {path}")
        y = np.array([labels[s:s+span].mean() for s in starts], dtype=np.float32)
        if args.camera_context:
            # The same label-independent grid at fit, calibration and inference.
            anchors = np.unique(np.linspace(0,n-span,min(12,int(np.ceil(n/span)))).round().astype(int))
            lookup = {s:i for i,s in enumerate(starts)}
            reference = {}
            missing = [int(s) for s in anchors if s not in lookup]
            for offset in range(0,len(missing),6):
                part = missing[offset:offset+6]
                batch = torch.stack([read_clip(cap,s,s+span,False) for s in part]).to(device)
                reference.update(zip(part,net(batch).cpu().numpy(),strict=True))
            scene = np.median([x[lookup[s]] if s in lookup else reference[s] for s in anchors],axis=0)
            delta = x-scene
            x = np.concatenate([x,delta,np.abs(delta)],axis=1)
        return dict(id=row["id"], truth=truth, fps=fps, frames=n, span=span, starts=starts,
                    scores=scores), x, y
    finally:
        cap.release()


def fit_head(examples):
    x = torch.from_numpy(np.concatenate([x for _,x,_ in examples]))
    y = torch.from_numpy(np.concatenate([y for _,_,y in examples]))
    weights = torch.cat([torch.full((len(y),), 1/(len(y)*len(examples))) for _,_,y in examples])
    mean = (x*weights[:,None]).sum(0)
    scale = (((x-mean).square()*weights[:,None]).sum(0)).sqrt().clamp_min(0.1)
    norm = (x-mean)/scale
    coef = nn.Parameter(torch.zeros(x.shape[1]))
    bias = nn.Parameter(torch.zeros(()))
    opt = torch.optim.LBFGS([coef,bias],max_iter=120,line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        logits = norm @ coef + bias
        loss = (nn.functional.binary_cross_entropy_with_logits(logits,y,reduction="none")*weights).sum()
        loss = loss + 0.05 * coef.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    w = (coef.detach()/scale)
    return w, (bias.detach()-mean@w)


def scored(examples, w, bias):
    rows = []
    for r,x,_ in examples:
        # Keep the application video alarm gate; only localize events on flagged videos.
        scores = (torch.from_numpy(x)@w+bias).sigmoid().tolist() if max(r["scores"])>=0.82 else [0.] * len(x)
        rows.append(dict(r,scores=scores))
    return rows


def label_diagnostic(records):
    # Give the decoder exact annotation occupancy, without model scores or video gating.
    # This is a diagnostic of sampling/decoding and must not be reported as model accuracy.
    ideal = []
    for r in records:
        occupancy = np.zeros(r["frames"], dtype=int)
        for start, end in r["truth"]:
            occupancy[start:end] = 1
        prefix = np.r_[0, np.cumsum(occupancy)]
        starts = np.array(r["starts"])
        target = (prefix[starts+r["span"]]-prefix[starts])/r["span"]
        ideal.append(dict(r, scores=target.tolist()))
    metrics, details = summarize(ideal, 0.5, dict(support=0.5,gap_s=0))
    return dict(description="Exact ground-truth occupancy fed to a 50% crossing decoder. Diagnostic only.",
                metrics=metrics, per_video=[dict(id=v["id"], exact_within_1s=v["both_within_1s"])
                                           for v in details if v["truth"]])


def within_scene_ranking(validation, predicted):
    rows = []
    for (r, _, target), scored_row in zip(validation, predicted, strict=True):
        keep = (target==0) | (target==1)
        pos = target[keep]==1
        n_pos, n_neg = int(pos.sum()), int((~pos).sum())
        if not n_pos or not n_neg:
            continue
        item = dict(id=r["id"], positive_windows=n_pos, normal_windows=n_neg)
        for name, scores in (("original",r["scores"]),("candidate",scored_row["scores"])):
            ranks = rankdata(np.asarray(scores)[keep])
            item[name] = float((ranks[pos].sum()-n_pos*(n_pos+1)/2)/(n_pos*n_neg))
        rows.append(item)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","checkpoint","validation_cache","reference_scores","work","result"):
        p.add_argument(k,type=Path)
    p.add_argument("--fit-audit",type=Path,help="Verified hashes of fit videos to set aside")
    p.add_argument("--camera-context",action="store_true",help="Add deviations from 12 uniform reference clips")
    args = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    cache = args.work / ("occupancy-v1-"+model_sha)
    cache.mkdir(parents=True,exist_ok=True)
    manifest = Path(__file__).parent / "veri/egitim_ayrimi_v1.jsonl"
    groups = roles([r for r in map(json.loads,manifest.read_text(encoding="utf8").splitlines())
                    if r["source"]=="UBI" and r["indoor_fixed"]])
    excluded = []
    if args.fit_audit:
        excluded = json.loads(args.fit_audit.read_text(encoding="utf8"))["fit_exclusions"]
        keys = {(r["id"],r["sha"]) for r in excluded}
        if not keys <= {(r["id"],r["sha"]) for r in groups["fit"]}:
            raise ValueError("Exclusions must match the ID and contents of fit videos")
        groups["fit"] = [r for r in groups["fit"] if (r["id"],r["sha"]) not in keys]
    references = {r["id"]:r for r in json.loads(args.reference_scores.read_text(encoding="utf8"))["records"]}
    net,device,gate = video.load_model(args.checkpoint,args.checkpoint.stat().st_mtime_ns)
    if gate != 0.82:
        raise ValueError("Expected base alarm threshold 0.82")
    video.load_model.cache_clear()
    head = net.fc.cpu()
    net.fc = nn.Identity()
    def load(role):
        output = []
        for i,r in enumerate(groups[role],1):
            output.append(collect(role,r,args,net,head,device,cache,references))
            if i%10==0 or i==len(groups[role]):
                print(role,i,"/",len(groups[role]),flush=True)
        return output
    train = load("fit")
    w,bias = fit_head(train)
    calibration = load("calibration")
    cal_scores = scored(calibration,w,bias)
    # Select using training-side calibration only. First minimize excess false seconds,
    # then maximize one-to-one event F1. Resolve ties with temporal intersection/union.
    baseline_cal,_ = summarize([r for r,_,_ in calibration],gate,None)
    grid = []
    for seed in (.4,.5,.6,.7,.8,.9):
        for support in (seed,seed*.75):
            metrics,_ = summarize(cal_scores,seed,dict(support=support,gap_s=0))
            grid.append(dict(seed=seed,support=support,metrics=metrics))
    def priority(cfg):
        m = cfg["metrics"]
        excess = max(0.,m["normal_seconds"]-baseline_cal["normal_seconds"])
        return -excess,m["event_f1_30"],m["time_iou"]
    choice = max(grid,key=priority)
    seed,support = choice["seed"],choice["support"]
    model_file = args.work/(args.result.stem+".npz") if args.fit_audit or args.camera_context else args.work/"zaman_basligi.npz"
    np.savez(model_file,weight=w.numpy(),bias=bias.numpy(),seed=seed,support=support,
             gate=gate,backbone_sha256=model_sha,camera_context=args.camera_context)
    validation = load("validation")
    base_rows = [r for r,_,_ in validation]
    existing,old_rows = summarize(base_rows,gate,dict(support=0.35,gap_s=0))
    raw,_ = summarize(base_rows,gate,None)
    predicted = scored(validation,w,bias)
    new,review = summarize(predicted,seed,dict(support=support,gap_s=0))
    baseline_record = json.loads((manifest.parent/"zaman_karsilastirmasi.json").read_text(encoding="utf8"))
    if raw != baseline_record["raw"]["summary"] or existing != baseline_record["estimated"]["summary"]:
        raise ValueError("Previous validation results did not reproduce")
    pairs = [{(v["id"],e["event"]):e for v in rows for e in v["errors"]} for rows in (old_rows,review)]
    common = sorted(pairs[0].keys() & pairs[1].keys())
    paired = {name:{k:np.mean([abs(m[key][k]) for key in common]).item() if common else None
                    for k in ("start_s","end_s")} for name,m in zip(("previous","candidate"),pairs)}
    timing_key = "overlapping_both_ends_within_1s"
    checks = dict(more_events_within_1s=new[timing_key]>existing[timing_key],
                  preserves_hits50=new["hits50"]>=existing["hits50"],
                  no_extra_false_seconds=new["normal_seconds"]<=raw["normal_seconds"])
    result = dict(checkpoint_sha=model_sha,head_sha=hashlib.sha256(model_file.read_bytes()).hexdigest(),
                  splits={k:[r["id"] for r in g] for k,g in groups.items()},
                  windows=dict(fit=sum(len(x) for _,x,_ in train),calibration=sum(len(x) for _,x,_ in calibration),
                               validation=sum(len(x) for _,x,_ in validation)),
                  training_target="fraction of positive annotated frames in a 1.6s clip",
                  fit_exclusions=excluded,camera_context=args.camera_context,
                  annotation_diagnostic=label_diagnostic(base_rows),
                  within_scene_auc=within_scene_ranking(validation,predicted),
                  validation_checks=checks,
                  calibration_grid=grid,selected=dict(seed=seed,support=support),raw=raw,previous=existing,
                  candidate=new,paired=dict(events=common,mean_absolute_errors=paired),per_video=review)
    args.result.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(result["windows"],result["selected"],new,result["paired"],flush=True)


if __name__ == "__main__":
    main()
