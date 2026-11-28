"""Set the full-view candidate threshold on separate recordings using an alarm-duration budget."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from alarm_esigi_kontrolu import evaluate
from esik_ilk_uyari import event_peaks
from ilk_egitim import matches
from zaman_olcumu import video
from zor_kesit_egitimi import DATA, digest, lines, read, setup


BASE_THRESHOLD = .82
SECONDS_PER_HOUR = 13.53


def verify_separation(bundle, index, calibration, validation):
    fit = bundle["hard_pos"] + bundle["hard_neg"] + bundle["replay"]
    for field in ("group", "sha"):
        groups = [{row[field] for row in rows} for rows in (fit, calibration, validation)]
        if any(groups[a] & groups[b] for a, b in ((0, 1), (0, 2), (1, 2))):
            raise ValueError(f"Overlapping {field} across training, calibration, and validation")
        if any(row[field] != index[row["id"]][field] for row in fit + bundle["calibration"]):
            raise ValueError(f"Training bundle {field} differs from manifest")


def calibration_grid(row, metadata):
    frames, fps = metadata["video_kare"], metadata["fps"]
    span, starts = video.starts_for_video(frames, fps)
    return dict(id=row["id"], fps=fps, frames=frames, span=span, starts=starts, truth=row["intervals"])


@torch.inference_mode()
def score_features(features, original, candidate, device):
    x = torch.as_tensor(features, device=device)
    logits = original(x).flatten()
    weight = candidate["weight"].to(device)
    bias = candidate["bias"].to(device)
    return logits.sigmoid().tolist(), (logits + x @ weight + bias).sigmoid().tolist()


def load_features(path, windows):
    x = np.load(path, allow_pickle=False)
    if x.dtype != np.float32 or x.shape != (windows,512) or not np.isfinite(x).all():
        raise ValueError(f"Unexpected cached features: {path}")
    return x


def rescore_prefix(row, path, x, net, original, candidate, device):
    # The first six clips use the same batch shape as cached inference.
    cap = cv2.VideoCapture(str(path))
    count = min(6, len(row["starts"]))
    try:
        with torch.inference_mode():
            y = next(video.normalized_batches(cap, row["starts"][:count], row["span"], device))
            live = score_features(net(y), original, candidate, device)
    finally:
        cap.release()
    cached = score_features(x[:count], original, candidate, device)
    delta = max(np.max(np.abs(np.asarray(a)-b)) for a,b in zip(cached, live, strict=True))
    if delta > .001:
        raise ValueError(f"Cached scores do not reproduce on source video: {path}")
    return dict(id=row["id"], windows=count, max_difference=float(delta))


def false_seconds(rows, threshold):
    return sum(alarm["end_s"]-alarm["start_s"] for r in rows if not r["truth"]
               for alarm in video.alarm_intervals(r["starts"],r["scores"],r["span"],r["fps"],threshold))


def normal_hours(rows):
    return sum(r["frames"]/r["fps"] for r in rows if not r["truth"])/3600


def select_threshold(rows, hourly_limit):
    budget = normal_hours(rows)*hourly_limit
    normal_scores = sorted({score for r in rows if not r["truth"] for score in r["scores"]})
    if not normal_scores or budget <= 0:
        raise ValueError("Calibration requires normal footage")
    # An alarm uses >=, so the decision changes at the next float above each score.
    cuts = [0.] + [float(np.nextafter(p, np.inf)) for p in normal_scores]
    lo, hi = 0, len(cuts)-1
    while lo < hi:
        mid = (lo+hi)//2
        if false_seconds(rows,cuts[mid]) <= budget+1e-9:
            hi = mid
        else:
            lo = mid+1
    if cuts[lo] >= 1:
        raise ValueError("Saturated scores prevent a usable threshold under the budget")
    return cuts[lo], budget


def measure(rows, threshold):
    result = evaluate(rows, threshold)
    events = event_peaks(rows)["events"]
    result["intervals_with_completed_alarm"] = sum(
        e["peak_score"] is not None and e["peak_score"] >= threshold for e in events)
    result["normal_hours"] = normal_hours(rows)
    result["false_alarm_seconds_per_hour"] = result["normal_alarm_seconds"]/result["normal_hours"]
    return result


def case_detail(row, threshold):
    alarms = video.alarm_intervals(row["starts"],row["scores"],row["span"],row["fps"],threshold)
    return dict(threshold=threshold, score_max=max(row["scores"]), alarms=alarms,
                events=event_peaks([row])["events"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","checkpoint","trained_heads","examples","validation","full_cache","calibration_cache",
                 "output","case_scores"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    base_sha=digest(args.checkpoint)
    heads=torch.load(args.trained_heads,map_location="cpu",weights_only=True)
    bundle=torch.load(args.examples,map_location="cpu",weights_only=True)
    if heads["base_sha"] != base_sha or bundle["base_sha"] != base_sha or heads["selected_on_calibration"] != "full":
        raise ValueError("Expected the previously selected full-view candidate on this checkpoint")
    candidate=heads["heads"]["full"]
    if candidate["two_views"] or not args.calibration_cache.name.endswith(base_sha):
        raise ValueError("Expected single-view head and matching calibration cache")
    index={r["id"]:r for r in lines(DATA/"egitim_ayrimi_v1.jsonl") if r["source"]=="UBI"}
    metadata={r["dosya"]:r for r in lines(DATA/"ubi_adaylar.jsonl")}
    calibration=[index[name] for name in sorted({r["id"] for r in bundle["calibration"]})]
    known=[r for r in read(args.validation)["records"] if r["split"]=="dogrulama"]
    if {r["id"] for r in known} != {r["id"] for r in index.values()
                                   if r["split"]=="dogrulama" and r["indoor_fixed"]}:
        raise ValueError("Unexpected development validation population")
    verify_separation(bundle,index,calibration,[index[r["id"]] for r in known])
    net, original, device=setup(args.checkpoint)
    c_base,c_new,audits=[],[],[]
    for entry in calibration:
        row=calibration_grid(entry,metadata[entry["id"]])
        path=args.root/entry["path"]
        if not matches(path,entry["sha"]):
            raise ValueError(f"Video checksum differs: {path}")
        x=load_features(args.calibration_cache/("calibration-"+entry["sha"]+".npy"),len(row["starts"]))
        b,n=score_features(x,original,candidate,device)
        c_base.append(dict(row,scores=b))
        c_new.append(dict(row,scores=n))
        audits.append(rescore_prefix(row,path,x,net,original,candidate,device))
    threshold, budget=select_threshold(c_new,SECONDS_PER_HOUR)
    trials=dict(base=measure(c_base,BASE_THRESHOLD), candidate_original_threshold=measure(c_new,BASE_THRESHOLD),
                candidate_calibrated=measure(c_new,threshold))
    print("Calibration", threshold,"budget",round(budget,3),
          "alarms",trials["candidate_calibrated"]["normal_alarm_seconds"],flush=True)
    d_new=[]
    for r in known:
        entry=index[r["id"]]
        x=load_features(args.full_cache/(entry["sha"]+".npy"),len(r["starts"]))
        b,n=score_features(x,original,candidate,device)
        if not np.allclose(b,r["scores"],atol=.001,rtol=0):
            raise ValueError(f"Cached base score mismatch: {r['id']}")
        d_new.append(dict(r,scores=n))
    results=dict(base=measure(known,BASE_THRESHOLD),candidate_original_threshold=measure(d_new,BASE_THRESHOLD),
                 candidate_calibrated=measure(d_new,threshold))
    prior=read(DATA/"zor_kesit_egitimi.json")["development_validation"]
    for name,old in (("base","base"),("candidate_original_threshold","full")):
        if any(results[name][key]!=value for key,value in prior[old].items() if key in results[name]):
            raise ValueError(f"Original comparison no longer reproduces: {name}")
    selected=results["candidate_calibrated"]
    base=results["base"]
    retrospective_threshold, _ = select_threshold(d_new,base["false_alarm_seconds_per_hour"])
    retrospective=measure(d_new,retrospective_threshold)
    checks=dict(more_events=selected["intervals_with_completed_alarm"]>base["intervals_with_completed_alarm"],
                preserves_positive_videos=selected["positive_videos_with_alarm"]>=base["positive_videos_with_alarm"],
                preserves_false_alarm_load=selected["false_alarm_seconds_per_hour"]<=base["false_alarm_seconds_per_hour"],
                preserves_iou50=selected["matches_iou50"]>=base["matches_iou50"])
    key={"F_163","F_164","N_253"}
    cases={}
    samples=[]
    for b,n in zip(known,d_new,strict=True):
        name="_".join(Path(b["id"]).stem.split("_")[:2])
        if name in key:
            cases[name]=dict(id=b["id"],fps=b["fps"],truth=b["truth"],
                             base=case_detail(b,BASE_THRESHOLD),candidate=case_detail(n,BASE_THRESHOLD),
                             calibrated=case_detail(n,threshold),
                             same_validation_load=case_detail(n,retrospective_threshold))
            samples.append(dict(b,candidate_scores=n["scores"]))
    if set(cases)!=key:
        raise ValueError("Missing key review cases")
    report=dict(checkpoint=base_sha,candidate_sha=digest(args.trained_heads),
                threshold_selection="Lowest cut within 13.53 seconds per normal camera hour on calibration only.",
                target_seconds_per_hour=SECONDS_PER_HOUR, calibration_budget_seconds=budget,
                calibration_videos=[r["id"] for r in c_new], calibration=trials, calibration_video_rechecks=audits,
                development_validation=results, checks=checks, candidate_passed=all(checks.values()),cases=cases)
    report["same_validation_load_diagnostic"]=dict(
        scope="Retrospective: the development recordings also determine this cutoff. "
              "Descriptive upper bound on coverage for the fixed scores under the observed load cap.",
        results=retrospective)
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    args.case_scores.write_text(json.dumps(dict(threshold=threshold,records=samples),indent=2)+"\n",encoding="utf8")
    print("Validation",results,checks,flush=True)
    print("Retrospective matched-load result",retrospective,flush=True)


if __name__=="__main__":
    main()
