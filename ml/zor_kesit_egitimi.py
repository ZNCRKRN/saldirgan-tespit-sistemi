"""Train a two-view residual decision head with source-verified hard clips."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bos_kenar_deneyi import CroppedCapture, initial_layout, metrics
from ilk_egitim import atomic_save, matches, read_clip
from kamera_ici_ciftler import spaced
from zaman_olcumu import video


DATA = Path(__file__).parent / "veri"
THRESHOLD = .82
BOUNDARY = float(np.log(THRESHOLD/(1-THRESHOLD)))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def setup(checkpoint):
    video.load_model.cache_clear()
    net, device, threshold = video.load_model(checkpoint, checkpoint.stat().st_mtime_ns)
    if threshold != THRESHOLD:
        raise ValueError("Unexpected model threshold")
    original = net.fc
    net.fc = nn.Identity()
    return net, original, device


@torch.inference_mode()
def extract(path, row, requests, net, original, device, mine):
    if not matches(path, row["sha"]):
        raise ValueError(f"Checksum mismatch: {path}")
    labels = np.loadtxt(path.parents[2] / "annotation" / (path.stem + ".csv"), dtype=int)
    intervals = np.flatnonzero(np.diff(labels, prepend=0, append=0)).reshape(-1, 2).tolist()
    if intervals != row["intervals"] or not np.isin(labels, [0, 1]).all():
        raise ValueError(f"Source annotations differ: {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0 or len(labels) != int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError(f"Unexpected video time base: {path}")
        span = min(len(labels), max(1, round(1.6 * fps)))
        requested = dict(requests)
        if mine:
            grid = np.arange(0, len(labels) - span + 1, max(1, round(fps * .8)))
            prefix = np.r_[0, np.cumsum(labels)]
            valid = grid[prefix[grid + span] - prefix[grid] == span]
            for s in spaced(valid, 12):
                requested[int(s)] = 1
        starts = sorted(requested)
        layout = initial_layout(cap, span) if starts else None
        trim = CroppedCapture(cap, layout) if layout else None
        examples = []
        for start in range(0, len(starts), 6):
            batch = starts[start:start+6]
            for s in batch:
                if not (0 <= s <= len(labels)-span and (labels[s:s+span] == requested[s]).all()):
                    raise ValueError(f"Clip label does not match all source frames: {path}:{s}")
            clips = torch.stack([read_clip(cap, s, s+span, False) for s in batch]).to(device)
            features = net(clips)
            full_logits = original(features).flatten()
            trim_logits = full_logits
            if trim is not None:
                alt = torch.stack([read_clip(trim, s, s+span, False) for s in batch]).to(device)
                trim_logits = original(net(alt)).flatten()
            for j, s in enumerate(batch):
                examples.append(dict(id=row["id"], group=row["group"], sha=row["sha"], start=s,
                                     end=s+span, fps=fps, label=requested[s], indoor=row["indoor_fixed"],
                                     feature=features[j].cpu().clone(), full=full_logits[j].item(),
                                     trim=trim_logits[j].item()))
        return examples
    finally:
        cap.release()


def gather(args):
    bank = read(DATA / "normal_kesit_havuzu.json")
    pair_study = read(DATA / "kamera_ici_ciftler.json")
    base_sha = digest(args.checkpoint)
    if bank["checkpoint_sha"] != base_sha or pair_study["base_sha"] != base_sha:
        raise ValueError("Mining bank and paired study must use the same frozen checkpoint")
    index = {r["id"]: r for r in lines(DATA / "egitim_ayrimi_v1.jsonl") if r["source"] == "UBI"}
    camera = {r["dosya"]: r["kamera"] for r in lines(DATA / "ubi_adaylar.jsonl")}
    excluded = {r["id"] for r in read(DATA / "zaman_egitimi_kalite_kontrolu.json")["fit_exclusions"]}
    for file in args.reviews:
        excluded.update(r["id"] for r in read(file)["records"])
    stages = {role: defaultdict(dict) for role in ("fit", "calibration")}
    for role, stage in stages.items():
        for e in pair_study["subsets"][role]["entries"]:
            for s, label in zip(e["starts"], (1, 0) if len(e["starts"]) == 2 else (0,), strict=True):
                stage[e["id"]][s] = label
    def identities(ids, field):
        return {index[name][field] for name in ids}
    reserved_ids = excluded | set(stages["calibration"]) | {name for name,r in index.items() if r["split"]!="egitim"}
    forbidden = {f: identities(reserved_ids, f) for f in ("group", "sha")}
    def allowed(name):
        return all(index[name][f] not in keys for f,keys in forbidden.items())
    bank_windows = {r["id"]: r for r in bank["records"] if r["window"] is not None}
    count = len(bank_windows)
    if count != 38 or not all(allowed(name) for name in set(stages["fit"]) | set(bank_windows)):
        raise ValueError("Unexpected bank size or overlap with calibration, review or validation")
    ordered = sorted((r for r in index.values() if r["label"] and camera[r["id"]]=="sabit" and allowed(r["id"])),
                     key=lambda r:(not r["indoor_fixed"], hashlib.sha256(("hard-pos-v1/"+r["sha"]).encode()).digest()))
    net, original, device = setup(args.checkpoint)
    replay, hard_pos, hard_neg, calibration = [], [], [], []
    seen, mined_groups = set(), set()
    for r in ordered:
        name = r["id"]
        if r["group"] in mined_groups:
            continue
        requested = stages["fit"].get(name, {})
        examples = extract(args.root / r["path"], r, requested, net, original, device, True)
        seen.add(name)
        missed = sorted((e for e in examples if e["label"] and e["full"] < BOUNDARY),
                        key=lambda e:e["full"])
        chosen = missed[len(missed)//2] if missed else None
        if chosen is not None:
            hard_pos.append(chosen)
            mined_groups.add(r["group"])
        replay.extend(e for e in examples if e["start"] in requested and e is not chosen)
        if len(hard_pos) == count:
            break
    if len(hard_pos) != count:
        raise ValueError(f"Expected {count} missed positive windows from separate source groups")
    for name, sample in bank_windows.items():
        r, window = index[name], sample["window"]
        if sample["sha"] != r["sha"] or sample["group"] != r["group"] or r["label"]:
            raise ValueError(f"Normal sample identity differs: {name}")
        example, = extract(args.root/r["path"], r, {window["start_frame"]:0}, net, original, device, False)
        before = torch.tensor([example["full"], example["trim"]]).sigmoid().numpy()
        if (example["end"] != window["end_frame_exclusive"] or example["fps"] != sample["fps"] or
                not np.allclose(before, [window["full_score"],window["trim_score"]], atol=.001, rtol=0)):
            raise ValueError(f"Cannot reproduce mined normal prediction: {name}")
        hard_neg.append(example)
    for role, target in (("fit",replay), ("calibration",calibration)):
        for name, requested in stages[role].items():
            if role=="fit" and name in seen:
                continue
            r = index[name]
            target.extend(extract(args.root/r["path"],r,requested,net,original,device,False))
    atomic_save(dict(base_sha=base_sha, hard_pos=hard_pos, hard_neg=hard_neg,
                     replay=replay, calibration=calibration), args.examples)
    print("Hard positives / negatives / replay / calibration:",len(hard_pos),len(hard_neg),
          len(replay),len(calibration), "indoor positives:",sum(e["indoor"] for e in hard_pos),flush=True)


def inputs(features, full, trim, two_views):
    if not two_views:
        return features
    return torch.cat((features, full[:, None], (trim-full)[:, None]), dim=1)


def arrays(rows, two_views):
    full = torch.tensor([r["full"] for r in rows])
    trim = torch.tensor([r["trim"] for r in rows])
    values = inputs(torch.stack([r["feature"] for r in rows]), full, trim, two_views)
    return values, full, torch.tensor([r["label"] for r in rows], dtype=torch.float32)


def train_head(bundle, two_views):
    positive, negative, replay = (arrays(bundle[key], two_views) for key in ("hard_pos", "hard_neg", "replay"))
    fit, cal = bundle["replay"], bundle["calibration"]
    combined = torch.cat([positive[0], negative[0], replay[0]])
    mean, scale = combined.mean(0), combined.std(0).clamp_min(.1)
    groups = [( (x-mean)/scale, full, y) for x, full, y in (positive, negative, replay)]
    w = nn.Parameter(torch.zeros_like(mean))
    b = nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.LBFGS([w, b], max_iter=80, line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        loss = .10 * w.square().sum()
        for (x, full, y), weight in zip(groups, (.22, .22, .56), strict=True):
            correction = x @ w + b
            loss = loss + weight*F.binary_cross_entropy_with_logits(full + correction - BOUNDARY, y)
            if weight == .56:
                loss = loss + .12*F.smooth_l1_loss(correction, torch.zeros_like(correction))
        loss.backward()
        return loss
    optimizer.step(closure)
    weight = w.detach()/scale
    bias = b.detach()-mean @ weight
    if not torch.isfinite(weight).all() or not torch.isfinite(bias):
        raise ValueError("Nonfinite residual classifier")
    return dict(weight=weight, bias=bias, two_views=two_views,
                fit=quality(fit, weight, bias, two_views), calibration=quality(cal, weight, bias, two_views))


def quality(rows, weight, bias, two_views):
    x, full, y = arrays(rows, two_views)
    variants = {"base": full, "candidate": full + x @ weight + bias}
    return {name: dict(positive=int(y.sum()), negative=int((y==0).sum()),
                       positive_hits=int(((s>=BOUNDARY)&(y==1)).sum()),
                       false_hits=int(((s>=BOUNDARY)&(y==0)).sum()))
            for name,s in variants.items()}


@torch.inference_mode()
def score_video(path, r, net, original, device, heads):
    cap = cv2.VideoCapture(str(path))
    alt = cv2.VideoCapture(str(path))
    try:
        layout = initial_layout(alt, r["span"])
        alt.set(cv2.CAP_PROP_POS_FRAMES, 0)
        full_batches = video.normalized_batches(cap, r["starts"], r["span"], device)
        trim_batches = (video.normalized_batches(CroppedCapture(alt, layout), r["starts"], r["span"], device)
                        if layout else (None for _ in range((len(r["starts"])+5)//6)))
        scores = {name: [] for name in heads}
        baseline = []
        for full_batch, trim_batch in zip(full_batches, trim_batches, strict=True):
            features = net(full_batch)
            full = original(features).flatten()
            trim = original(net(trim_batch)).flatten() if trim_batch is not None else full
            baseline.extend(full.sigmoid().tolist())
            for name, model in heads.items():
                values = inputs(features,full,trim,model["two_views"])
                logits = full + values @ model["weight"] + model["bias"]
                scores[name].extend(logits.sigmoid().tolist())
        if not np.allclose(baseline,r["scores"],atol=.001,rtol=0):
            raise ValueError(f"Archived baseline does not match rescored source: {path}")
        return scores
    finally:
        cap.release()
        alt.release()


@torch.inference_mode()
def score_cached(row, sha, original, device, heads, full_cache, crop_cache):
    features = np.load(full_cache/(sha+".npy"),allow_pickle=False)
    caches = list(crop_cache.glob("*-"+sha+".json"))
    if features.shape != (len(row["starts"]),512) or len(caches) != 1 or not np.isfinite(features).all():
        raise ValueError(f"Unexpected cached features: {row['id']}")
    features = torch.from_numpy(features).to(device)
    full = original(features).flatten()
    if not np.allclose(full.sigmoid().cpu().numpy(),row["scores"],atol=.001,rtol=0):
        raise ValueError(f"Cached features differ from archived predictions: {row['id']}")
    trimmed = read(caches[0])["scores"]
    if len(trimmed) != len(row["starts"]) or not np.isfinite(trimmed).all() or not all(0<p<1 for p in trimmed):
        raise ValueError(f"Unexpected cached crop scores: {row['id']}")
    trim = torch.tensor(trimmed,device=device).logit()
    scores = {}
    for name, model in heads.items():
        values = inputs(features,full,trim,model["two_views"])
        scores[name] = (full+values@model["weight"]+model["bias"]).sigmoid().tolist()
    return scores, trimmed


def compare(args, bundle, candidates):
    index = {r["id"]: r for r in lines(DATA/"egitim_ayrimi_v1.jsonl") if r["source"]=="UBI"}
    original_rows = [r for r in read(args.validation)["records"] if r["split"]=="dogrulama"]
    expected = {r["id"] for r in index.values() if r["split"]=="dogrulama" and r["indoor_fixed"]}
    if {r["id"] for r in original_rows} != expected or len(original_rows)!=len(expected):
        raise ValueError("Unexpected indoor validation population")
    trained = bundle["hard_pos"]+bundle["hard_neg"]+bundle["replay"]+bundle["calibration"]
    for field in ("sha","group"):
        if {r[field] for r in trained} & {index[name][field] for name in expected}:
            raise ValueError(f"Training and validation share {field}")
    net, original, device = setup(args.checkpoint)
    heads={name:dict(model,weight=model["weight"].to(device),bias=model["bias"].to(device))
           for name,model in candidates.items()}
    comparisons={"base":original_rows,**{name:[] for name in heads}}
    cached_crops, audits = [], []
    for i,r in enumerate(original_rows,1):
        entry=index[r["id"]]
        path=args.root/entry["path"]
        if not matches(path,entry["sha"]):
            raise ValueError(f"Checksum mismatch: {path}")
        if args.full_cache is None:
            scores_by_model=score_video(path,r,net,original,device,heads)
        else:
            scores_by_model, cropped=score_cached(r,entry["sha"],original,device,heads,args.full_cache,args.crop_cache)
            cached_crops.append(dict(r,scores=cropped))
            if path.stem.startswith(("F_163_","F_170_","N_105_")):
                actual=score_video(path,r,net,original,device,heads)
                max_difference=max(float(np.max(np.abs(np.array(s)-scores_by_model[name]))) for name,s in actual.items())
                if max_difference > .001:
                    raise ValueError(f"Cached comparison differs from rescoring: {path}")
                audits.append(dict(id=r["id"],windows=len(r["starts"]),max_score_difference=max_difference))
        for name,scores in scores_by_model.items():
            comparisons[name].append(dict(r,scores=scores))
        if i%10==0 or i==len(original_rows):
            print("Paired dense validation",i,"/",len(original_rows),flush=True)
    normal_hours=sum(r["frames"]/r["fps"] for r in original_rows if not r["truth"])/3600
    if cached_crops:
        earlier=read(DATA/"bos_kenar_deneyi.json")
        if earlier["checkpoint"] != bundle["base_sha"] or metrics(cached_crops) != earlier["after"]:
            raise ValueError("Cached cropped videos do not reproduce the earlier crop study")
    result={}
    for name,rows in comparisons.items():
        report=metrics(rows)
        report["false_alarm_seconds_per_normal_camera_hour"]=round(report["normal_alarm_seconds"]/normal_hours,3)
        result[name]=report
    return result,normal_hours,audits


def experiment(args):
    bundle = torch.load(args.examples, map_location="cpu", weights_only=True)
    if (bundle["base_sha"] != digest(args.checkpoint) or
            len(bundle["hard_pos"]) != 38 or len(bundle["hard_neg"]) != 38):
        raise ValueError("Expected 38 verified examples per hard class on the original model")
    candidates = {name:train_head(bundle,two) for name,two in (("full",False),("two_views",True))}
    # Training and selection use no rows from the existing dense development validation.
    def ranking(candidate):
        stats=candidate["calibration"]["candidate"]
        return stats["positive_hits"]-stats["false_hits"],stats["positive_hits"],-stats["false_hits"]
    selected=max(candidates,key=lambda name:ranking(candidates[name]))
    args.output.mkdir(parents=True,exist_ok=True)
    atomic_save(dict(base_sha=bundle["base_sha"],threshold=THRESHOLD,heads=candidates,
                     selected_on_calibration=selected),args.output/"aday_basliklari.pt")
    print("Calibration (positive hits / false hits)", {name:model["calibration"] for name,model in candidates.items()},
          "selected",selected,flush=True)
    validation,normal_hours,audits=compare(args,bundle,candidates)
    baseline,candidate=validation["base"],validation[selected]
    passed=(candidate["intervals_with_completed_alarm"]>baseline["intervals_with_completed_alarm"] and
            candidate["normal_videos_with_alarm"]<=baseline["normal_videos_with_alarm"] and
            candidate["normal_alarm_seconds"]<=baseline["normal_alarm_seconds"] and
            candidate["positive_videos_with_alarm"]>=baseline["positive_videos_with_alarm"] and
            candidate["matches_iou50"]>=baseline["matches_iou50"])
    examples={name:[{key:value for key,value in e.items() if key!="feature"} for e in bundle[name]]
              for name in ("hard_pos","hard_neg")}
    report=dict(checkpoint=bundle["base_sha"],threshold=THRESHOLD,hard_examples=examples,
                replay_windows=len(bundle["replay"]),calibration_windows=len(bundle["calibration"]),
                calibration={name:model["calibration"] for name,model in candidates.items()},
                selected_on_calibration=selected,development_validation=validation,
                normal_camera_hours=normal_hours,selected_passes_comparison=passed,
                cached_score_video_rechecks=audits,
                action="independent_camera_confirmation" if passed else "use_frozen_baseline")
    args.report.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print("Validation",validation,"candidate passes",passed,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("examples", type=Path)
    parser.add_argument("--reviews", type=Path, nargs="+", required=True)
    parser.add_argument("--reuse-examples", action="store_true")
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--full-cache", type=Path)
    parser.add_argument("--crop-cache", type=Path)
    args = parser.parse_args()
    args.examples.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if not args.reuse_examples:
        gather(args)
    if args.validation is not None:
        if args.output is None or args.report is None:
            parser.error("--validation requires --output and --report")
        if (args.full_cache is None) != (args.crop_cache is None):
            parser.error("provide both caches for the cached comparison")
        experiment(args)


if __name__ == "__main__":
    main()
