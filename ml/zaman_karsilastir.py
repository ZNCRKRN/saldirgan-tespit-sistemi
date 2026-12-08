"""One-to-one temporal evaluation of calibrated estimates versus raw alarm windows."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.ml.indoor_video import alarm_intervals
from app.ml.olay_zamani import estimate


def boundaries(r, threshold, rule):
    fps = r["fps"]
    if rule is None:
        alarms = alarm_intervals(r["starts"], r["scores"], r["span"], fps, threshold)
        return [(round(x["start_s"] * fps), round(x["end_s"] * fps)) for x in alarms]
    return [(a, b) for a, b, _, _ in estimate(r["starts"], r["scores"], r["span"],
            r["frames"], threshold, rule["support"], rule["gap_s"] * fps)]


def match_events(pred, truth, minimum):
    if not pred or not truth:
        return []
    p, t = np.array(pred)[:, None, :], np.array(truth)[None, :, :]
    overlap = np.maximum(0, np.minimum(p[:, :, 1], t[:, :, 1]) - np.maximum(p[:, :, 0], t[:, :, 0]))
    union = p[:, :, 1] - p[:, :, 0] + t[:, :, 1] - t[:, :, 0] - overlap
    iou = overlap / union
    # Maximize count above the cutoff first. Among ties prefer greater overlap.
    valid = iou >= minimum
    cost = np.where(valid, min(iou.shape) + 1 + iou, 0)
    left, right = linear_sum_assignment(cost, maximize=True)
    return [(int(i), int(j), float(iou[i, j])) for i, j in zip(left, right) if valid[i, j]]


def within_one_second(pred, truth, fps):
    if not pred or not truth:
        return 0
    p, t = np.array(pred)[:, None, :], np.array(truth)[None, :, :]
    overlap = np.minimum(p[:, :, 1], t[:, :, 1]) > np.maximum(p[:, :, 0], t[:, :, 0])
    valid = overlap & (np.abs(p-t) <= fps).all(axis=2)
    left, right = linear_sum_assignment(valid.astype(int), maximize=True)
    return int(valid[left, right].sum())


def summarize(rows, threshold, rule, *, predict=boundaries):
    per_video = []
    intersection = union = tagged = predicted = 0.
    for r in rows:
        fps = r["fps"]
        pred, truth = predict(r, threshold, rule), r["truth"]
        gt = np.zeros(r["frames"], dtype=bool)
        mask = np.zeros_like(gt)
        for a, b in pred:
            mask[a:b] = True
        for a, b in truth:
            gt[a:b] = True
        intersection += (gt & mask).sum() / fps
        union += (gt | mask).sum() / fps
        tagged += gt.sum() / fps
        predicted += mask.sum() / fps
        hits = match_events(pred, truth, 0.3)
        errors = [dict(event=j, prediction=i, iou=iou, start_s=(pred[i][0]-truth[j][0])/fps,
                       end_s=(pred[i][1]-truth[j][1])/fps) for i, j, iou in hits]
        per_video.append(dict(id=r["id"], fps=fps, frames=r["frames"], truth=truth, predicted=pred, errors=errors,
                              both_within_1s=within_one_second(pred, truth, fps),
                              hits50=len(match_events(pred, truth, 0.5))))
    total = sum(len(v["truth"]) for v in per_video)
    proposed = sum(len(v["predicted"]) for v in per_video)
    errors = [e for v in per_video for e in v["errors"]]
    false = [v for v in per_video if not v["truth"] and v["predicted"]]
    summary = dict(events=total, proposals=proposed, hits30=len(errors), hits50=sum(v["hits50"] for v in per_video),
                   overlapping_both_ends_within_1s=sum(v["both_within_1s"] for v in per_video),
                   event_f1_30=2*len(errors)/(total+proposed), time_iou=intersection/union,
                   time_recall=intersection/tagged, time_precision=intersection/predicted if predicted else 0.,
                   false_videos=len(false), normal_ranges=sum(len(v["predicted"]) for v in false),
                   normal_seconds=sum((b-a)/v["fps"] for v in false for a,b in v["predicted"]))
    for key in ("start_s", "end_s"):
        summary["mean_abs_"+key] = np.mean([abs(e[key]) for e in errors]).item() if errors else None
    return summary, per_video


def compare(scores, output):
    saved = json.loads(scores.read_text(encoding="utf8"))
    threshold = saved["threshold"]
    train = [r for r in saved["records"] if r["split"] == "egitim"]
    val = [r for r in saved["records"] if r["split"] == "dogrulama"]
    raw_train, _ = summarize(train, threshold, None)
    grid = []
    for support in (0.2, 0.35, 0.5, 0.65, threshold):
        for gap in (0., 0.8, 1.6):
            rule = dict(support=support, gap_s=gap)
            summary, _ = summarize(train, threshold, rule)
            grid.append(dict(rule=rule, metrics=summary))
    eligible = [v for v in grid if v["metrics"]["normal_ranges"] <= raw_train["normal_ranges"]]
    best = max(eligible, key=lambda v: (v["metrics"]["event_f1_30"], v["metrics"]["time_iou"])) if eligible else None
    report = dict(threshold=threshold, calibration_ids=[r["id"] for r in train], calibration_raw=raw_train,
                  grid=grid, rule=best["rule"] if best else None, windows=sum(len(r["starts"]) for r in val),
                  calibration_choice="Constrain normal alarm count, maximize event F1 at IoU 0.3, break ties by time IoU.")
    for name, rule in (("raw", None), ("estimated", report["rule"])):
        summary, details = summarize(val, threshold, rule)
        report[name] = dict(summary=summary, videos=details)
    maps = [{(v["id"],e["event"]):e for v in report[k]["videos"] for e in v["errors"]} for k in ("raw","estimated")]
    keys = maps[0].keys() & maps[1].keys()
    report["same_matched_events"] = dict(n=len(keys))
    for name, m in zip(("raw","estimated"), maps):
        report["same_matched_events"][name] = {k:float(np.mean([abs(m[key][k]) for key in sorted(keys)]))
                                               if keys else None for k in ("start_s","end_s")}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    print(report["rule"], report["raw"]["summary"], report["estimated"]["summary"],
          report["same_matched_events"], flush=True)
