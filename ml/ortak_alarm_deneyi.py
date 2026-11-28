"""Test conservative supplemental alarms without altering baseline alarm windows."""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from esit_yanlis_alarm import BASE_THRESHOLD, load_features, measure, score_features
from ilk_egitim import matches
from zaman_olcumu import video
from zor_kesit_egitimi import DATA, digest, lines, read, setup


def supplemental(row, rule):
    # A confirmation is a completed window. No earlier window is backfilled.
    if rule is None:
        return row
    base, candidate = np.asarray(row["scores"]), np.asarray(row["candidate"])
    starts = np.asarray(row["starts"])
    strong = (base >= rule["base_floor"]) & (candidate >= rule["candidate_floor"])
    accepted = (base >= BASE_THRESHOLD).copy()
    if rule["persistence"]:
        times = starts[strong]
        oldest = times - round(row["fps"]*2.4)
        most_recent = times - row["span"]/2
        left = np.searchsorted(times,oldest,side="left")
        right = np.searchsorted(times,most_recent,side="right")
        accepted[np.flatnonzero(strong)[right>left]] = True
    else:
        accepted |= strong
    return dict(row,scores=np.where(accepted,np.maximum(base,BASE_THRESHOLD),base).tolist())


def with_rule(rows, rule):
    return [supplemental(r,rule) for r in rows]


def outside_label_seconds(rows):
    seconds = 0.
    for r in rows:
        if not r["truth"]:
            continue
        local = np.zeros(r["frames"],dtype=bool)
        for s,p in zip(r["starts"],r["scores"],strict=True):
            if p>=BASE_THRESHOLD:
                local[s:s+r["span"]] = True
        for a,b in r["truth"]:
            local[a:b] = False
        seconds += int(local.sum())/r["fps"]
    return seconds


def select(rows):
    original = measure(rows,BASE_THRESHOLD)
    normal = original["normal_alarm_seconds"]
    outside = outside_label_seconds(rows)
    candidates=[]
    for floor,cutoff,persistence in itertools.product((.35,.50,.65,.72),(.82,.88,.93,.97),(True,False)):
        rule=dict(base_floor=floor,candidate_floor=cutoff,persistence=persistence)
        replay=with_rule(rows,rule)
        stats=measure(replay,BASE_THRESHOLD)
        outside_seconds=outside_label_seconds(replay)
        eligible=(stats["normal_alarm_seconds"]<=normal and outside_seconds<=outside+1e-6 and
                  stats["intervals_with_completed_alarm"]>original["intervals_with_completed_alarm"])
        candidates.append(dict(rule=rule,eligible=eligible,metrics=stats,
                               alarm_seconds_outside_positive_labels=outside_seconds))
    supported=[c for c in candidates if c["eligible"]]
    chosen=max(supported,key=lambda c:(c["metrics"]["intervals_with_completed_alarm"],
              c["metrics"]["matches_iou50"],c["rule"]["persistence"],c["rule"]["base_floor"],
              c["rule"]["candidate_floor"]),default=None)
    # Report the strongest calibration alternative even if none passed the preselected constraints.
    best_diagnostic=max(candidates,key=lambda c:(c["metrics"]["intervals_with_completed_alarm"],
                        -c["alarm_seconds_outside_positive_labels"],-c["metrics"]["normal_alarm_seconds"]))
    return dict(original=original,original_alarm_seconds_outside_positive_labels=outside,
                selected=chosen,diagnostic=best_diagnostic,grid=candidates)


def paired_rows(args, index, meta, net, original, candidate, device):
    bundle=torch.load(args.examples,map_location="cpu",weights_only=True)
    training=bundle["hard_pos"]+bundle["hard_neg"]+bundle["replay"]
    calibration_ids={r["id"] for r in bundle["calibration"]}
    develop=[r for r in read(args.validation)["records"] if r["split"]=="dogrulama"]
    calibration=[index[name] for name in sorted(calibration_ids)]
    for field in ("sha","group"):
        groups=[{r[field] for r in subset} for subset in (training,calibration,[index[r["id"]] for r in develop])]
        if any(groups[a]&groups[b] for a,b in ((0,1),(0,2),(1,2))):
            raise ValueError(f"Overlap between fitting and evaluation ({field})")
    c_rows=[]
    for r in calibration:
        m=meta[r["id"]]
        span,starts=video.starts_for_video(m["video_kare"],m["fps"])
        x=load_features(args.calibration_cache/("calibration-"+r["sha"]+".npy"),len(starts))
        b,n=score_features(x,original,candidate,device)
        c_rows.append(dict(id=r["id"],frames=m["video_kare"],fps=m["fps"],span=span,starts=starts,
                           truth=r["intervals"],scores=b,candidate=n))
    d_rows=[]
    for r in develop:
        x=load_features(args.full_cache/(index[r["id"]]["sha"]+".npy"),len(r["starts"]))
        b,n=score_features(x,original,candidate,device)
        if not np.allclose(b,r["scores"],atol=.001,rtol=0):
            raise ValueError(f"Baseline scoring does not reproduce: {r['id']}")
        d_rows.append(dict(r,candidate=n))
    return c_rows,d_rows


def source_grid(path):
    probe=cv2.VideoCapture(str(path))
    try:
        fps=probe.get(cv2.CAP_PROP_FPS)
        frames=0
        while probe.grab():
            frames+=1
    finally:
        probe.release()
    span,starts=video.starts_for_video(frames,fps)
    return dict(fps=fps,frames=frames,span=span,starts=starts)


@torch.inference_mode()
def source_video(path, entry, net, original, head, device):
    timing=source_grid(path)
    cap=cv2.VideoCapture(str(path))
    base,new=[],[]
    try:
        for batch in video.normalized_batches(cap,timing["starts"],timing["span"],device):
            a,b=score_features(net(batch),original,head,device)
            base.extend(a)
            new.extend(b)
    finally:
        cap.release()
    return dict(id=entry["id"],label=entry["label"],group=entry["group"],source=entry["source"],
                **timing,scores=base,candidate=new)


def group_metrics(rows, threshold):
    decisions = [bool(max(r["scores"])>=threshold) for r in rows]
    truth = [bool(r["label"]) for r in rows]
    values = dict(tp=0,tn=0,fp=0,fn=0)
    for pred,y in zip(decisions,truth,strict=True):
        values["tp" if pred and y else "fp" if pred else "fn" if y else "tn"]+=1
    values["accuracy"]=(values["tp"]+values["tn"])/len(rows)
    values["balanced_accuracy"]=(values["tp"]/sum(truth)+values["tn"]/(len(rows)-sum(truth)))/2
    return values


def camera_pair_metrics(rows, threshold):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["group"]].append(row)
    if any(len(pair)!=2 or pair[0]["label"]!=pair[1]["label"] for pair in grouped.values()):
        raise ValueError("AIRTLab comparison requires two labelled views of each scene")
    both_correct = disagreements = 0
    for pair in grouped.values():
        a,b = (max(r["scores"])>=threshold for r in pair)
        both_correct += a==b==bool(pair[0]["label"])
        disagreements += a!=b
    return dict(paired_scenes=len(grouped), both_views_correct=both_correct, disagreeing_views=disagreements)


def external(args, manifest, net, original, candidate, device, rule):
    rows=[]
    for r in manifest:
        if r["source"] not in ("AIRTLab","SCFD") or r["split"]!="dogrulama":
            continue
        path=args.work/r["path"]
        if not matches(path,r["sha"]):
            raise ValueError(f"External clip checksum differs: {path}")
        rows.append(source_video(path,r,net,original,candidate,device))
        if len(rows)%10==0:
            print("Cross-source recordings scored:",len(rows),flush=True)
    result={}
    for source in ("AIRTLab","SCFD"):
        part=[r for r in rows if r["source"]==source]
        variants=dict(base=part,candidate=[dict(r,scores=r["candidate"]) for r in part],rule=with_rule(part,rule))
        result[source]=dict(videos=len(part),groups=len({r["group"] for r in part}),
                            **{name:group_metrics(rows,BASE_THRESHOLD) for name,rows in variants.items()},
                            records=[dict(id=r["id"],label=r["label"],base=max(r["scores"]),
                                          candidate=max(r["candidate"]),rule=max(supplemental(r,rule)["scores"]))
                                     for r in part])
        if source=="AIRTLab":
            result[source]["camera_pairs"]={name:camera_pair_metrics(rows,BASE_THRESHOLD)
                                             for name,rows in variants.items()}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("work","checkpoint","heads","examples","validation","full_cache","calibration_cache","report"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    base_sha=digest(args.checkpoint)
    saved=torch.load(args.heads,map_location="cpu",weights_only=True)
    if saved["base_sha"]!=base_sha or not args.calibration_cache.name.endswith(base_sha):
        raise ValueError("The frozen weights or calibration scores do not match")
    candidate=saved["heads"]["full"]
    manifest=lines(DATA/"egitim_ayrimi_v1.jsonl")
    index={r["id"]:r for r in manifest if r["source"]=="UBI"}
    meta={r["dosya"]:r for r in lines(DATA/"ubi_adaylar.jsonl")}
    net,original,device=setup(args.checkpoint)
    cal,dev=paired_rows(args,index,meta,net,original,candidate,device)
    calibration=select(cal)
    choice=calibration["selected"] or calibration["diagnostic"]
    rule=choice["rule"]
    before=measure(dev,BASE_THRESHOLD)
    after=measure(with_rule(dev,rule),BASE_THRESHOLD)
    cross=external(args,manifest,net,original,candidate,device,rule)
    checks=dict(selected_on_calibration=calibration["selected"] is not None,
                added_events=after["intervals_with_completed_alarm"]>before["intervals_with_completed_alarm"],
                no_more_indoor_normal_seconds=after["normal_alarm_seconds"]<=before["normal_alarm_seconds"],
                no_more_cross_source_false=sum(r["rule"]["fp"] for r in cross.values())<=
                                          sum(r["base"]["fp"] for r in cross.values()))
    report=dict(checkpoint=base_sha,head_sha=digest(args.heads),calibration=calibration,
                assessed_rule=rule,indoor_development=dict(base=before,rule=after),tests=checks,
                accepted=all(checks.values()),
                cross_source_scope="Prior AIRTLab and SCFD development validation partitions. "
                                   "Clip classification only, using their video-level labels.",
                cross_source=cross)
    args.report.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print("Indoor:",before,after,flush=True)
    print("Cross source:",{k:{a:r[a] for a in ("base","candidate","rule")} for k,r in cross.items()},checks)


if __name__=="__main__":
    main()
