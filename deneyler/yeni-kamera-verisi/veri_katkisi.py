"""Measure the contribution of reviewed UCF and MEVA windows to the frozen MViT head."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.video import mvit_v2_s


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "model-karsilastirma"
sys.path.insert(0, str(PREVIOUS))
import mvit
from ortak import digest, logit, read, sigmoid, write
from ucf_dogrula import result as timed_result


FALSE_SECONDS_PER_HOUR = 41.6 / 3.0755555555555554
NEW_DATA_WEIGHT = .20


def weight_by_group(rows):
    samples = Counter((r["group"], r["label"]) for r in rows)
    groups = Counter(label for _, label in samples)
    if not groups[0] or not groups[1]:
        raise ValueError("Each fitted source must include both labels.")
    return torch.tensor([.5/(groups[r["label"]]*samples[r["group"],r["label"]])
                         for r in rows], dtype=torch.float64)


def fit_head(original, added):
    old = torch.tensor([r["feat"] for r in original], dtype=torch.float64)
    mean = old.mean(0)
    scale = old.std(0).clamp_min(.1)
    stages = [(original, (1-NEW_DATA_WEIGHT) if added else 1., old)]
    if added:
        stages.append((added, NEW_DATA_WEIGHT, torch.tensor([r["feat"] for r in added],dtype=torch.float64)))
    batches = [((x-mean)/scale,torch.tensor([r["label"] for r in rows],dtype=torch.float64),
                weight_by_group(rows)*w) for rows,w,x in stages]
    w = torch.zeros(old.shape[1],dtype=torch.float64,requires_grad=True)
    b = torch.zeros((),dtype=torch.float64,requires_grad=True)
    optimizer = torch.optim.LBFGS([w,b],max_iter=60,line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = .04*w.square().sum()
        for x,y,importance in batches:
            loss = loss+(F.binary_cross_entropy_with_logits(x@w+b,y,reduction="none")*importance).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    calibrated = w.detach()/scale
    bias = (b.detach()-mean@calibrated).item()
    return dict(weight=calibrated.tolist(),bias=bias)


class Backbones:
    def __init__(self, repo, video):
        checkpoint = repo/"backend/models/ubi_r3d18.pt"
        weights = PREVIOUS/"mvit_v2_s-ae3be167.pth"
        if digest(checkpoint)!=mvit.BASE_SHA or digest(weights)!=mvit.WEIGHT_SHA:
            raise ValueError("Frozen model checkpoints changed.")
        self.video=video
        self.base,self.device,threshold=video.load_model(checkpoint,checkpoint.stat().st_mtime_ns)
        if threshold!=mvit.BASE_CUT or self.device.type!="cuda":
            raise ValueError("Expected CUDA and the original R3D-18 configuration.")
        model=mvit_v2_s(weights=None)
        model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
        model.head=nn.Identity()
        self.encoder=model.to(self.device).eval()
        self.cache=HERE/"katki-ozellikleri"
        self.cache.mkdir(exist_ok=True)

    @torch.inference_mode()
    def base_scores(self, row, path, sha):
        key=hashlib.sha256(json.dumps([sha,row["starts"],row["span"],mvit.BASE_SHA]).encode()).hexdigest()
        cached=self.cache/(key+".json")
        if cached.exists():
            return read(cached)
        cap=cv2.VideoCapture(str(path))
        try:
            scores=[p for x in self.video.normalized_batches(cap,row["starts"],row["span"],self.device)
                    for p in self.base(x).sigmoid().flatten().tolist()]
        finally:
            cap.release()
        if len(scores)!=len(row["starts"]):
            raise ValueError(f"Unexpected base score grid: {path}")
        write(cached,scores)
        return scores

    def feats(self,path,sha,intervals):
        key=hashlib.sha256(json.dumps([sha,intervals,mvit.WEIGHT_SHA],sort_keys=True).encode()).hexdigest()
        cached=self.cache/(key+".json")
        if cached.exists():
            return read(cached)
        feats=mvit.embeddings(self.encoder,self.device,path,intervals)
        if len(feats)!=len(intervals) or not np.isfinite(feats).all():
            raise ValueError(f"Unexpected frozen features: {path}")
        write(cached,feats)
        return feats

    def prepare(self, row, path, sha):
        chosen=[i for i,p in enumerate(row["scores"]) if p>=mvit.FLOOR]
        intervals=[(row["starts"][i],row["starts"][i]+row["span"]) for i in chosen]
        return dict(row,chosen=chosen,feats=self.feats(path,sha,intervals))


def apply_head(row,head):
    scores=[0.]*len(row["scores"])
    for i,feat in zip(row["chosen"],row["feats"],strict=True):
        local=mvit.score_feats(feat,head)
        scores[i]=sigmoid((logit(row["scores"][i])+logit(local))/2)
    return dict(row,scores=scores)


def confirmation_scores(row):
    """Confirm each score using only earlier windows with distinct start times."""
    starts, scores = row["starts"], row["scores"]
    minimum_gap = math.ceil(.4 * row["fps"])
    maximum_gap = math.floor(.85 * row["fps"])
    confirmed = []
    for i, start in enumerate(starts):
        lo = bisect_left(starts, start - maximum_gap, 0, i)
        hi = bisect_right(starts, start - minimum_gap, lo, i)
        confirmed.append(min(scores[i], max(scores[lo:hi], default=0.)))
    return dict(row, scores=confirmed)


def timed_candidate_rows(backbones, source_grid):
    out=[]
    for row in read(HERE/"ucf-kamera-envanteri.json")["records"]:
        if row["exact_overlap"] or row["visual_overlap_candidates"]:
            continue
        path=HERE/"ucf-fighting"/row["path"]
        if digest(path)!=row["sha256"] or source_grid(path)["frames"]!=row["frames"]:
            raise ValueError(f"Changed held UCF recording: {path}")
        scores=backbones.base_scores(row,path,row["sha256"])
        out.append(backbones.prepare(dict(row,scores=scores),path,row["sha256"]))
    return out


def normal_only_metrics(rows,cutoff,alarm_intervals):
    seconds=0.
    intervals=0
    videos=0
    for r in rows:
        alarms=alarm_intervals(r["starts"],r["scores"],r["span"],r["fps"],cutoff)
        seconds+=sum(x["end_s"]-x["start_s"] for x in alarms)
        intervals+=len(alarms)
        videos+=bool(alarms)
    hours=sum(r["frames"]/r["fps"] for r in rows)/3600
    return dict(normal_videos=len(rows), normal_videos_with_alarm=videos, normal_alarm_intervals=intervals,
                normal_hours=hours, normal_alarm_seconds=round(seconds,3),
                false_alarm_seconds_per_hour=seconds/hours)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("--hazirlik",action="store_true")
    args=parser.parse_args()
    repo=args.project/"kumulatif-ogrenme"
    work=args.project/"work"
    sys.path.insert(0,str(repo/"ml"))
    from esit_yanlis_alarm import measure, select_threshold
    from ortak_alarm_deneyi import group_metrics,source_grid
    from zaman_olcumu import video

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model=Backbones(repo,video)
    data=repo/"ml/veri"
    index={r["id"]:r for r in map(json.loads,(data/"egitim_ayrimi_v1.jsonl").read_text(encoding="utf-8").splitlines())}
    ubi=work/"veri/ubi-fights"
    meta={r["dosya"]:r for r in map(json.loads,(data/"ubi_adaylar.jsonl").read_text(encoding="utf8").splitlines())}
    cal_report=read(data/"esit_yanlis_alarm.json")
    cached_base=work/"ubi_alarm_deneyi/kare_etiketli"/("occupancy-v1-"+mvit.BASE_SHA)
    calibration=[]
    for clip in cal_report["calibration_videos"]:
        label=index[clip]
        if label["label"]:
            continue
        details=meta[clip]
        frames,fps=details["video_kare"],details["fps"]
        span,starts=video.starts_for_video(frames,fps)
        sha=label["sha"]
        path=ubi/label["path"]
        if digest(path)!=sha:
            raise ValueError(f"Changed calibration recording: {path}")
        features=np.load(cached_base/("calibration-"+sha+".npy"),allow_pickle=False)
        if features.shape!=(len(starts),512):
            raise ValueError(f"Unexpected calibration feature grid: {path}")
        with torch.inference_mode():
            scores=model.base.fc(torch.from_numpy(features).to(model.device)).sigmoid().flatten().tolist()
        row=dict(id=clip,frames=frames,fps=fps,span=span,starts=starts,truth=[],scores=scores)
        calibration.append(model.prepare(row,path,sha))
    if len(calibration)!=12 or any(max(r["scores"])>=mvit.BASE_CUT for r in calibration):
        raise ValueError("Normal calibration cohort did not reproduce.")
    print("Normal calibration recordings:",len(calibration),flush=True)
    archived=read(work/"ubi_alarm_deneyi/zaman_skorlari.json")["records"]
    development=[]
    for i,r in enumerate((r for r in archived if r["split"]=="dogrulama"),1):
        source=index[r["id"]]
        path=ubi/source["path"]
        if digest(path)!=source["sha"]:
            raise ValueError(f"Changed development recording: {path}")
        development.append(model.prepare(r,path,source["sha"]))
        if i%10==0 or i==59:
            print("UBI development feature files:",i,flush=True)
    locked=timed_candidate_rows(model,source_grid)
    if len(development)!=59 or len(locked)!=5:
        raise ValueError("Incomplete recorded-video evaluation sets.")
    if args.hazirlik:
        print("Feature preparation complete. No model fit or cutoff selection performed.",flush=True)
        return

    old_dir=PREVIOUS/("mvit-cache-"+digest(Path(mvit.__file__))[:12])
    original=[r for f in sorted(old_dir.glob("fit-*.json")) for r in read(f)]
    clip_calibration=[r for f in sorted(old_dir.glob("calibration-*.json")) for r in read(f)]
    reserved_groups={index[r["id"]]["group"] for r in calibration+development}
    reserved_groups.update(r["group"] for r in clip_calibration)
    if reserved_groups & {r["group"] for r in original} or len(clip_calibration)<70:
        raise ValueError("Original head fitting overlaps calibration or evaluation groups.")
    labels=read(HERE/"incelenmis-kesitler.json")
    paired=read(HERE/"es-kamera-normal.json")
    if {r["sha256"] for r in paired["records"]} - {r["sha256"] for r in labels["records"] if r["label"]==1}:
        raise ValueError("Paired normal views must share a reviewed positive camera recording.")
    reserved={r["sha256"] for r in locked}
    reserved.update(r["sha256"] for r in read(work/"veri/vioperu-50/manifest.json")["records"])

    def read_new(raw):
        reviewed=[]
        for row in raw:
            path=HERE/row["path"]
            if row["sha256"] in reserved or digest(path)!=row["sha256"]:
                raise ValueError(f"Changed or held evaluation recording in new training data: {path}")
            intervals=[tuple(v) for v in row["intervals_frames"]]
            for feat in model.feats(path,row["sha256"],intervals):
                reviewed.append(dict(group=row["camera_group"],label=row["label"],source=row["source"],feat=feat))
        return reviewed

    added=read_new(labels["records"])
    same_camera=read_new(paired["records"])
    if len(original)<300 or len(added)<25:
        raise ValueError("Insufficient reviewed training material.")
    models={"A_original_only":fit_head(original,[]),
            "B_with_new":fit_head(original,added),
            "C_with_same_camera_negatives":fit_head(original,added+same_camera)}

    earlier=read(PREVIOUS/"mvit-dis-dogrulama.json")["external"]
    vfeatures=PREVIOUS/("belediye-cache-"+digest(PREVIOUS/"belediye.py")[:12])
    identity={r["path"]:r for r in read(work/"veri/vioperu-50/manifest.json")["records"]}
    external=[]
    for row in earlier["VioPeru"]["records"]:
        all_feats=read(vfeatures/(identity[row["path"]]["sha256"]+".json"))["embeddings"]
        if len(all_feats)!=len(row["scores"]):
            raise ValueError(f"Changed VioPeru score grid: {row['path']}")
        chosen=[i for i,p in enumerate(row["scores"]) if p>=mvit.FLOOR]
        external.append(dict(row,chosen=chosen,feats=[all_feats[i] for i in chosen]))

    def external_metrics(rows, cut):
        confusion = group_metrics(rows, cut)
        load = normal_only_metrics([r for r in rows if not r["label"]], cut, video.alarm_intervals)
        return dict(confusion, **load)

    output=dict(scope="Paired study on the same frozen encoder. Primary cutoffs respect the historical "
                "calibration clip budget and the long UBI normal recordings budget. The long-normal-only "
                "operating point was evaluated first and exposed weak calibration coverage. UBI development, "
                "VioPeru and the five UCF test videos do not choose cutoffs.",
                added_examples_by_source=dict(Counter(r["source"] for r in added)),
                added_labels=dict(Counter(r["label"] for r in added)),
                original_examples=len(original),
                same_camera_normal_examples=len(same_camera),
                target_false_seconds_per_normal_hour=FALSE_SECONDS_PER_HOUR,
                base=dict(ubi=measure(development,mvit.BASE_CUT),
                          vioperu=external_metrics(external,mvit.BASE_CUT),
                          ucf=[timed_result(r,r["scores"],mvit.BASE_CUT,video.alarm_intervals) for r in locked]),
                arms={})
    ub_budget=output["base"]["ubi"]["false_alarm_seconds_per_hour"]

    def confirmed_out(ubi_rows, external_rows, ucf_rows, cut):
        ubi_confirmed = [confirmation_scores(row) for row in ubi_rows]
        external_confirmed = [confirmation_scores(row) for row in external_rows]
        ucf_confirmed = [confirmation_scores(row) for row in ucf_rows]
        equal, _ = select_threshold(ubi_confirmed, ub_budget)
        return dict(
            scope="Earlier window must start 0.4 to 0.85 seconds before the current window. "
                  "Primary cutoff stays unchanged. The equal-load cutoff is retrospective.",
            ubi=measure(ubi_confirmed, cut), vioperu=external_metrics(external_confirmed, cut),
            diagnostic_equal_ubi_false_load=measure(ubi_confirmed, max(mvit.FLOOR, equal)),
            ucf=[timed_result(r, r["scores"], cut, video.alarm_intervals) for r in ucf_confirmed],
        )

    output["base"]["temporal_confirmation"] = confirmed_out(development, external, locked, mvit.BASE_CUT)
    for name,head in models.items():
        fitted_calibration=[apply_head(r,head) for r in calibration]
        long_cut,_=select_threshold(fitted_calibration,FALSE_SECONDS_PER_HOUR)
        long_cut=max(mvit.FLOOR,long_cut)
        clip_result=mvit.choose_calibration(clip_calibration,head)
        cut=max(long_cut,clip_result["threshold"])
        ubi_rows=[apply_head(r,head) for r in development]
        external_rows=[apply_head(r,head) for r in external]
        ucf_rows=[apply_head(r,head) for r in locked]
        equivalent,_=select_threshold(ubi_rows,ub_budget)
        out=dict(
            threshold=cut, calibration=normal_only_metrics(fitted_calibration,cut,video.alarm_intervals),
            clip_calibration=clip_result, ubi=measure(ubi_rows,cut),
            long_only_ubi=measure(ubi_rows,long_cut), long_only_vioperu=external_metrics(external_rows,long_cut),
            diagnostic_equal_ubi_false_load=measure(ubi_rows,max(mvit.FLOOR,equivalent)),
            vioperu=external_metrics(external_rows,cut),
            ucf=[timed_result(r,r["scores"],cut,video.alarm_intervals) for r in ucf_rows],
            temporal_confirmation=confirmed_out(ubi_rows, external_rows, ucf_rows, cut),
        )
        output["arms"][name]=out
        print(name,"threshold",cut,"UBI timed",out["ubi"]["intervals_with_completed_alarm"],
              "VioPeru",out["vioperu"],"UCF",sum(r["timed_events"] for r in out["ucf"]),flush=True)
    original_cut = output["arms"]["A_original_only"]["threshold"]
    output["other_external_replays"] = {}
    for name, cohort in earlier.items():
        if name == "VioPeru":
            continue
        rows = cohort["records"]
        candidate = [dict(r, scores=r["candidate"]) for r in rows]
        confirmed = [confirmation_scores(r) for r in candidate]
        output["other_external_replays"][name] = dict(
            baseline=external_metrics(rows, mvit.BASE_CUT),
            original_candidate=external_metrics(candidate, original_cut),
            original_candidate_confirmed=external_metrics(confirmed, original_cut),
        )
    write(HERE/"veri-katkisi-sonuclari.json",output)
    write(HERE/"veri-katkisi-adaylari.json",dict(heads=models,source_manifest=digest(HERE/"incelenmis-kesitler.json"),
                                             paired_manifest=digest(HERE/"es-kamera-normal.json")))


if __name__=="__main__":
    main()
