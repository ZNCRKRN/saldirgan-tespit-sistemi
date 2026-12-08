"""Select an onset rule on training clips and audit frozen outputs on separate recordings."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from zaman_karsilastir import summarize
from app.ml.olay_zamani import estimate


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def intervals(r, threshold, config):
    args = r["starts"], r["scores"], r["span"]
    events = estimate(*args, r["frames"], threshold, .35, 0)
    if config is None:
        return [(a, b) for a, b, _, _ in events]
    strong = np.asarray(r["starts"])[np.asarray(r["scores"]) >= threshold]
    centers = strong + r["span"] / 2
    result = []
    for start, end, _, _ in events:
        times = strong[(centers >= start) & (centers < end)]
        if len(times):
            # Nearly identical windows can occur on the mixed sampling grid.
            # Require two high scores separated by at least half a window.
            later = np.searchsorted(times, times + r["span"] / 2)
            possible = np.flatnonzero(later < len(times))
            separation = times[later[possible]] - times[possible]
            pairs = possible[separation <= round(config["horizon_s"] * r["fps"])]
            anchor = times[pairs[0]] if len(pairs) else times[0]
            start = max(start, int(anchor) - round(config["lead_s"] * r["fps"]))
        result.append((start, end))
    return result


def measure(rows, config):
    summary, videos = summarize(rows, .82, config, predict=intervals)
    signed = []
    censored = missing = true_videos = 0
    for r in videos:
        if not r["truth"]:
            continue
        true_videos += 1
        if not r["predicted"]:
            missing += 1
        if r["truth"][0][0] == 0:
            censored += 1
        elif r["predicted"]:
            signed.append((r["predicted"][0][0]-r["truth"][0][0])/r["fps"])
    summary.update(positive_videos=true_videos, positive_videos_without_estimate=missing,
                   reference_onset_at_frame_zero=censored, observable_onsets_evaluated=len(signed),
                   first_onset_mae_s=mean(map(abs,signed)) if signed else None,
                   first_onset_signed_mean_s=mean(signed) if signed else None)
    return dict(summary=summary, videos=videos)


def gate(before, after):
    baseline, candidate = before["first_onset_mae_s"], after["first_onset_mae_s"]
    return dict(onset_error_decreased=baseline is not None and candidate is not None and candidate < baseline,
                same_onset_sample=after["observable_onsets_evaluated"]==before["observable_onsets_evaluated"],
                preserves_positive_videos=after["positive_videos_without_estimate"]<=before["positive_videos_without_estimate"],
                preserves_event_matches_50=after["hits50"]>=before["hits50"],
                preserves_precise_bounds=after["overlapping_both_ends_within_1s"]>=before["overlapping_both_ends_within_1s"],
                no_more_false_seconds=after["normal_seconds"]<=before["normal_seconds"]+1e-6)


def collect_audits(index, review_ids, paths, review_scores, extra_scores):
    from zaman_olcumu import collect
    import cv2
    import torch

    data_dir = Path(__file__).parent / "veri"
    metadata = {r["dosya"]: r for r in map(json.loads, (data_dir / "ubi_adaylar.jsonl").read_text(
        encoding="utf8").splitlines())}
    review = [r for r in index.values() if r["id"] in review_ids]
    outdoor = [r for r in index.values() if r["source"] == "UBI" and r["split"] == "dogrulama"
               and metadata[r["id"]]["ortam"] == "acik" and metadata[r["id"]]["kamera"] == "sabit"]
    selected = [r for label in (1, 0) for r in sorted(
        (r for r in outdoor if r["label"] == label), key=lambda r: r["sha"])[:5]]
    if len(review) != len(review_ids) or len(selected) != 10:
        raise ValueError("Incomplete audit inventory")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    collect(review, *paths, review_scores)
    collect(selected, *paths, extra_scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scores","extra_scores","review_scores","human_reviews","adjudication","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--collect", nargs=3, type=Path, metavar=("VIDEO_ROOT", "CHECKPOINT", "CACHE"),
                        help="regenerate the review and outdoor scores from the source videos")
    args = parser.parse_args()
    manifest = Path(__file__).parent/"veri/egitim_ayrimi_v1.jsonl"
    index={r["id"]:r for r in map(json.loads,manifest.read_text(encoding="utf8").splitlines())}
    human={r["id"]:r for r in read(args.human_reviews)["clips"]}
    if args.collect:
        collect_audits(index, human.keys(), args.collect, args.review_scores, args.extra_scores)
    archive = read(args.scores)
    extra = read(args.extra_scores)
    review = read(args.review_scores)
    if any(r["threshold"]!=.82 for r in (archive,extra,review)):
        raise ValueError("Score files must use the original alarm threshold.")
    review_ids={r["id"] for r in review["records"]}
    if review_ids != human.keys():
        raise ValueError("The recorded reviews and the scored clips differ")
    train=[r for r in archive["records"] if r["split"]=="egitim" and r["id"] not in review_ids]
    sets = {"indoor_validation":[r for r in archive["records"] if r["split"]=="dogrulama"],
            "outdoor_fixed_validation":extra["records"]}
    for field in ("group","sha"):
        seen=set()
        for rows in (train,review["records"],*sets.values()):
            keys={index[r["id"]][field] for r in rows}
            if seen & keys:
                raise ValueError(f"Overlapping evaluation {field}")
            seen |= keys

    baseline=measure(train,None)["summary"]
    grid=[]
    for horizon in (2.4,3.2,4.8):
        for lead in (0.,.8,1.6):
            config=dict(horizon_s=horizon,lead_s=lead)
            result=measure(train,config)["summary"]
            grid.append(dict(config=config,summary=result,checks=gate(baseline,result)))
    # Pick once before reading any validation or human timing outcomes. Keep the best
    # diagnostic candidate even if none qualifies for application use.
    choice=min(grid,key=lambda item:(not all(item["checks"].values()),item["summary"]["first_onset_mae_s"],
                                     -item["summary"]["hits50"],item["summary"]["normal_seconds"]))
    config=choice["config"]
    report=dict(training_ids=[r["id"] for r in train], selection=choice,training_baseline=baseline,
                grid=grid, datasets={}, reviews=[])
    for name,rows in sets.items():
        before,after=measure(rows,None),measure(rows,config)
        report["datasets"][name]=dict(before=before,after=after,
                                      checks=gate(before["summary"],after["summary"]))
    adjudication=read(args.adjudication)
    for r in review["records"]:
        fps=r["fps"]
        hits=[(s/fps,p) for s,p in zip(r["starts"],r["scores"]) if p>=.82]
        first=hits[0][0] if hits else None
        def seconds(rule):
            return [[a/fps,b/fps] for a,b in intervals(r,.82,rule)]
        report["reviews"].append(dict(id=r["id"], A=human[r["id"]]["first_last_s"]["A"],
            B=human[r["id"]]["first_last_s"]["B"], first_window_s=first,
            first_window_end_s=(first+r["span"]/fps) if first is not None else None,
            before=seconds(None),after=seconds(config),
            adjudicated_end=adjudication["adjudication"] if r["id"]==adjudication["clip"] else None))
    report["candidate_passed_all_checks"] = all(choice["checks"].values()) and all(
        all(dataset["checks"].values()) for dataset in report["datasets"].values())
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print("rule",config,"train",choice["checks"])
    for name,data in report["datasets"].items():
        print(name,data["checks"],[(d,data[d]["summary"]["first_onset_mae_s"],data[d]["summary"]["normal_seconds"],
              data[d]["summary"]["hits50"]) for d in ("before","after")])
    for r in report["reviews"]:
        if "F_140_" in r["id"] or "F_173_" in r["id"]:
            print(r)


if __name__=="__main__":
    main()
