"""Fit and validate a precision gate for alarms added by the local R3D view."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from deney import BASE_SHA, FLOOR, HERE, THRESHOLD, digest, read, rescore, write
from dogrula import LOCKED_THRESHOLD, metrics


def logit(value):
    p = np.clip(value, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def inputs(full, fused):
    a = logit(full)
    return [float(a), float(2 * logit(fused) - a)]


def rescue(full, fused):
    return FLOOR <= full < THRESHOLD and fused >= LOCKED_THRESHOLD


def stable_key(value):
    return hashlib.sha256(("local-rescue-v1/" + value).encode()).digest()


def training_groups(bundle, index, excluded):
    stages = {"fit": defaultdict(dict), "calibration": defaultdict(dict)}
    for stage, tags in (("fit", ("hard_pos", "hard_neg", "replay")),
                        ("calibration", ("calibration",))):
        for tag in tags:
            for example in bundle[tag]:
                row = index[example["id"]]
                if row["split"] != "egitim" or row["group"] != example["group"] or row["sha"] != example["sha"]:
                    raise ValueError("Archived labelled window differs from its training manifest.")
                if row["id"] in excluded or example["full"] < 0 or example["full"] >= 3.0:
                    continue
                previous = stages[stage][row["id"]].get(example["start"])
                if previous is not None and previous["label"] != example["label"]:
                    raise ValueError(f"Conflicting training targets: {row['id']}")
                stages[stage][row["id"]][example["start"]] = example
    # Cap repeated windows from a video before any scoring by the new view.
    out = {}
    for stage, groups in stages.items():
        out[stage] = {}
        for clip_id, entries in groups.items():
            selected = []
            for label in (0, 1):
                options = [r for r in entries.values() if r["label"] == label]
                options.sort(key=lambda r: (abs(r["full"]-1.25), r["start"]))
                selected.extend(options[:3])
            out[stage][clip_id] = sorted(selected, key=lambda r: r["start"])
    return out


def split_external_negatives(index):
    stages = {"fit": [], "calibration": []}
    for source in ("AIRTLab", "SCFD"):
        by_group = defaultdict(list)
        for r in index.values():
            if r["source"] == source and r["split"] == "egitim" and not r["label"]:
                by_group[r["group"]].append(r)
        ordered = sorted(by_group, key=stable_key)
        calibrate = set(ordered[::3])
        for group, rows in by_group.items():
            stage = "calibration" if group in calibrate else "fit"
            stages[stage].extend(sorted(rows, key=lambda r: r["id"]))
    return stages


def train(examples):
    x = torch.tensor([inputs(e["full"], e["fused"]) for e in examples], dtype=torch.float64)
    y = torch.tensor([e["label"] for e in examples], dtype=torch.float64)
    counts = Counter((e["group"], e["label"]) for e in examples)
    group_totals = Counter(label for _, label in counts)
    if min(group_totals[0], group_totals[1]) < 10:
        raise ValueError(f"Too few independently grouped labelled ROI examples: {group_totals}")
    weights = torch.tensor([0.5 / (counts[e["group"], e["label"]] * group_totals[e["label"]])
                            for e in examples], dtype=torch.float64)
    center = x.mean(0)
    scale = x.std(0).clamp_min(0.2)
    scaled = (x - center) / scale
    params = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([params], max_iter=45, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        z = scaled @ params[:2] + params[2]
        loss = (F.binary_cross_entropy_with_logits(z, y, reduction="none") * weights).sum()
        loss = loss + .06 * params[:2].square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    if not torch.isfinite(params).all():
        raise ValueError("Nonfinite verifier weights.")
    coef = params[:2].detach() / scale
    bias = params[2].detach() - center @ coef
    return dict(coef=coef.tolist(), bias=bias.item(), labeled_groups=dict(group_totals))


def gate_score(full, fused, model):
    x = inputs(full, fused)
    return sum(a*b for a,b in zip(x, model["coef"], strict=True)) + model["bias"]


def apply_gate(row, model, cutoff):
    scores = row["fused"]
    return [0.0 if rescue(full, fused) and gate_score(full, fused, model) < cutoff else fused
            for full, fused in zip(row["scores"], scores, strict=True)]


def calibrate(sparse, normal, model, alarm_intervals):
    candidates = [gate_score(e["full"], e["fused"], model)
                  for e in sparse if rescue(e["full"], e["fused"])]
    candidates.extend(
        gate_score(full, fused, model)
        for r in normal for full, fused in zip(r["scores"], r["fused"], strict=True)
        if rescue(full, fused)
    )
    # A strict cut above a rejected score prevents ties reappearing as alarms.
    cutoffs = [-100.0] + [float(np.nextafter(z, np.inf)) for z in sorted(set(candidates))]
    base_sparse = sum(not e["label"] and e["full"] >= THRESHOLD for e in sparse)
    cohorts = {name: [r for r in normal if r["source"] == name] for name in ("AIRTLab", "SCFD")}
    original = {name: metrics(rows, "scores", THRESHOLD, alarm_intervals) for name, rows in cohorts.items()}
    for cutoff in cutoffs:
        sparse_kept = [e for e in sparse if e["fused"] >= LOCKED_THRESHOLD
                       and (not rescue(e["full"], e["fused"])
                            or gate_score(e["full"], e["fused"], model) >= cutoff)]
        stats = {
            name: metrics([dict(r, gated=apply_gate(r, model, cutoff)) for r in rows],
                          "gated", LOCKED_THRESHOLD, alarm_intervals)
            for name, rows in cohorts.items()
        }
        normal_count = sum(not e["label"] for e in sparse_kept)
        if normal_count > base_sparse:
            continue
        if any(stats[name][k] > original[name][k] for name in cohorts for k in ("fp", "false_alarm_seconds")):
            continue
        return cutoff, dict(sparse_UBI=dict(baseline_negative_alarms=base_sparse,
                            gated_negative_alarms=normal_count, gated_positive_alarms=len(sparse_kept)-normal_count),
                            sources={name: dict(base=original[name], gated=stats[name]) for name in cohorts})
    raise ValueError("Could not preserve calibration false-alarm budgets.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_workspace", type=Path)
    args = parser.parse_args()
    root = args.source_workspace
    work = root / "work"
    repo = root / "kumulatif-ogrenme"
    sys.path.insert(0, str(repo / "ml"))
    from esit_yanlis_alarm import measure
    from ortak_alarm_deneyi import source_grid
    from zaman_olcumu import video
    from app.ml.person_detector import KeypointRCNNDetector

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    checkpoint = repo / "backend/models/ubi_r3d18.pt"
    manifest_path = repo / "ml/veri/egitim_ayrimi_v1.jsonl"
    bundle_path = work / "ubi_alarm_deneyi/kamera_ici/zor_ornekler.pt"
    report_path = HERE / "sabit-esik-dogrulama.json"
    if digest(checkpoint) != BASE_SHA or read(report_path)["checkpoint"] != BASE_SHA:
        raise ValueError("Expected original ROI and R3D-18 score archives.")
    index = {r["id"]: r for r in map(json.loads, manifest_path.read_text(encoding="utf-8").splitlines())}
    exclusions = {r["id"] for r in read(repo / "ml/veri/zaman_egitimi_kalite_kontrolu.json")["fit_exclusions"]}
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    if bundle["base_sha"] != BASE_SHA:
        raise ValueError("Archived windows belong to a different model.")
    u_stages = training_groups(bundle, index, exclusions)
    e_stages = split_external_negatives(index)
    for field in ("sha", "group"):
        partitions = [
            {index[i][field] for i in u_stages[stage]} | {r[field] for r in e_stages[stage]}
            for stage in ("fit", "calibration")
        ]
        evaluation = {r[field] for r in index.values() if r["split"] != "egitim"}
        if partitions[0] & partitions[1] or any(part & evaluation for part in partitions):
            raise ValueError(f"Data overlap by {field}")

    cache = HERE / ("dogrulayici-kesitler-" + digest(Path(__file__))[:12])
    cache.mkdir(exist_ok=True)
    ubi_root = work / "veri/ubi-fights"
    net, device, threshold = video.load_model(checkpoint, checkpoint.stat().st_mtime_ns)
    if threshold != THRESHOLD:
        raise ValueError("Unexpected baseline cutoff.")
    detector = KeypointRCNNDetector(score_thr=0.65, max_side=480)

    for stage in ("fit", "calibration"):
        for i, (clip_id, windows) in enumerate(u_stages[stage].items(), 1):
            source = index[clip_id]
            path = ubi_root / source["path"]
            out = cache / (source["sha"] + ".json")
            if not out.exists():
                if digest(path) != source["sha"]:
                    raise ValueError(f"Changed training recording: {path}")
                labels = np.loadtxt(ubi_root / "annotation" / (path.stem + ".csv"), dtype=int)
                intervals = np.flatnonzero(np.diff(labels, prepend=0, append=0)).reshape(-1,2).tolist()
                if intervals != source["intervals"] or not np.isin(labels, [0, 1]).all():
                    raise ValueError(f"Changed annotations: {path}")
                span = windows[0]["end"] - windows[0]["start"]
                for w in windows:
                    if w["end"] - w["start"] != span or w["end"] > len(labels) or not np.all(labels[w["start"]:w["end"]] == w["label"]):
                        raise ValueError(f"Archived clip disagrees with frame labels: {path}")
                row = dict(id=clip_id, starts=[w["start"] for w in windows], span=span,
                           scores=[float(torch.tensor(w["full"]).sigmoid()) for w in windows])
                result = rescore(row, path, net, detector, device, video.frame_rgb)
                local = {r["start"] for r in result["details"]}
                write(out, [dict(group=source["group"], id=clip_id, label=w["label"], source="UBI",
                                 full=full, fused=fused, localized=w["start"] in local)
                            for w,full,fused in zip(windows,row["scores"],result["scores"],strict=True)])
            if i%10 == 0 or i == len(u_stages[stage]):
                print(f"UBI {stage}: {i}/{len(u_stages[stage])}", flush=True)

    sparse = {
        stage: [e for clip_id in rows for e in read(cache / (index[clip_id]["sha"]+".json"))]
        for stage, rows in u_stages.items()
    }
    external = {"fit": [], "calibration": []}
    for stage, rows in e_stages.items():
        for i, item in enumerate(rows,1):
            path = work / item["path"]
            out = cache / (item["sha"] + ".json")
            if not out.exists():
                if digest(path) != item["sha"]:
                    raise ValueError(f"Changed normal recording: {path}")
                grid = source_grid(path)
                capture = cv2.VideoCapture(str(path))
                try:
                    with torch.inference_mode():
                        scores = [p for x in video.normalized_batches(capture,grid["starts"],grid["span"],device)
                                  for p in net(x).sigmoid().flatten().tolist()]
                finally:
                    capture.release()
                row = dict(item, **grid, scores=scores)
                local = rescore(row, path, net, detector, device, video.frame_rgb)
                write(out, dict(row, fused=local["scores"], local_starts=[d["start"] for d in local["details"]]))
            external[stage].append(read(out))
            if i%10 == 0 or i == len(rows):
                print(f"Normal source {stage}: {i}/{len(rows)}", flush=True)
    examples = [e for e in sparse["fit"] if e["localized"]]
    for row in external["fit"]:
        needed = set(row["local_starts"])
        pairs = [(a,b) for game_start,a,b in zip(row["starts"],row["scores"],row["fused"],strict=True)
                 if game_start in needed]
        pairs.sort(key=lambda pair: abs((pair[0]+pair[1])/2 - LOCKED_THRESHOLD))
        examples.extend(dict(group=row["group"], id=row["id"], label=0, source=row["source"], full=a,fused=b)
                        for a,b in pairs[:4])
    model = train(examples)
    cutoff, calibration = calibrate(sparse["calibration"], external["calibration"], model, video.alarm_intervals)
    print("Locked verifier", model, "cutoff", cutoff, "calibration", calibration, flush=True)

    # Sealed evaluation occurs after fitting and cutoff selection.
    holdout = read(report_path)
    previous = HERE / ("skorlar-" + digest(HERE / "deney.py")[:12])
    local_by_id = {r["id"]: r for r in (read(p) for p in previous.glob("*.json"))}
    archive = read(work/"ubi_alarm_deneyi/zaman_skorlari.json")["records"]
    ubi_rows = [dict(r,fused=local_by_id[r["id"]]["scores"]) for r in archive if r["split"]=="dogrulama"]
    ubi = dict(
        base=measure(ubi_rows, THRESHOLD),
        local=measure([dict(r,scores=r["fused"]) for r in ubi_rows], LOCKED_THRESHOLD),
        gated=measure([dict(r,scores=apply_gate(r,model,cutoff)) for r in ubi_rows], LOCKED_THRESHOLD),
    )
    evaluated = {}
    for name, cohort in holdout["evaluations"].items():
        rows = [dict(r, fused=r["local"]) for r in cohort["records"]]
        gated = metrics([dict(r,gated=apply_gate(r,model,cutoff)) for r in rows],
                        "gated", LOCKED_THRESHOLD, video.alarm_intervals)
        evaluated[name] = dict(base=cohort["base"], local=cohort["candidate"], gated=gated)
    new, base = ubi["gated"], ubi["base"]
    gates = dict(
        more_timed_events=new["intervals_with_completed_alarm"] > base["intervals_with_completed_alarm"],
        preserves_positive_videos=new["positive_videos_with_alarm"] >= base["positive_videos_with_alarm"],
        preserves_normal_seconds=new["normal_alarm_seconds"] <= base["normal_alarm_seconds"],
        preserves_normal_intervals=new["normal_ranges"] <= base["normal_ranges"],
        other_sources_preserved=all(v["gated"]["tp"] >= v["base"]["tp"] and v["gated"]["fp"] <= v["base"]["fp"]
                                    and v["gated"]["false_alarm_seconds"] <= v["base"]["false_alarm_seconds"]
                                    for v in evaluated.values())
    )
    write(HERE/"dogrulayici-sonuclar.json", dict(
        scope="Camera/source groups separate for the fitted verifier. Previously measured UBI and external "
              "cohorts replayed after training; no choices use their labels here. The base R3D model predates this split.",
        checkpoint=BASE_SHA, training_inputs=digest(bundle_path), manifest=digest(manifest_path),
        fitted=dict(model, cutoff=cutoff,
                    examples={f"{source}_{label}":count for (source,label),count in
                              Counter((r["source"],r["label"]) for r in examples).items()}),
        calibration=calibration, ubi=ubi, other_sources=evaluated, gates=gates,
        action="new_camera_confirmation" if all(gates.values()) else "retain_original",
    ))
    print("Final comparison", ubi, evaluated, gates, flush=True)


if __name__ == "__main__":
    main()
