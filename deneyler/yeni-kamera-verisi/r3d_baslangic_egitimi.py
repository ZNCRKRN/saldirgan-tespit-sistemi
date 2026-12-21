"""Fine-tune the R3D-18 classification head on labelled fight starts."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from canli_alarm_zamani import HERE, cases, sha
from r3d_alarm_zamani import CHECKPOINT
from r3d_alarm_filtre_deneyi import measure, summary

BASE_CUT = 0.82
EARLY_TIMES = (0.8, 1.4)


def read(path):
    return json.loads(path.read_bytes())


def paired_windows(labels, intervals, fps, span):
    """Use causal windows ending before and shortly after the labelled onset."""
    options = []
    guard = round(0.2 * fps)
    for onset, end in intervals:
        pre_end = onset - guard
        pre = pre_end - span
        if pre < 0 or labels[pre:pre_end].any():
            continue
        pairs = []
        for offset in EARLY_TIMES:
            post_end = onset + round(offset * fps)
            post = post_end - span
            if post >= 0 and post_end <= end and not labels[post:onset].any():
                pairs.append((pre, post, onset))
        if pairs:
            options.append(pairs)
    # Limit the contribution from a single source with many annotated events.
    take = np.linspace(0, len(options) - 1, min(6, len(options))).round().astype(int)
    return [pair for i in take for pair in options[i]]


def collect_fit(fit, root, cache, held_groups, modules):
    training_grid, read_clip, video, net, device = modules
    examples, targets, groups, pairs, audit = [], [], [], [], []
    for row in fit:
        path = root / row["path"]
        if sha(path) != row["sha"]:
            raise ValueError(f"Training video changed: {path}")
        labels = np.loadtxt(root / "annotation" / (path.stem + ".csv"), dtype=np.int64)
        edges = np.flatnonzero(np.diff(labels, prepend=0, append=0)).reshape(-1, 2).tolist()
        if not np.isin(labels, (0, 1)).all() or edges != row["intervals"]:
            raise ValueError(f"Annotation mismatch: {path}")
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0 or len(labels) != int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
                raise ValueError(f"Video time base mismatch: {path}")
            span, starts = video.starts_for_video(len(labels), fps)
            sampled = training_grid(starts, span, labels, row)
            features = np.load(cache / f"fit-{row['sha']}.npy", allow_pickle=False)
            if features.dtype != np.float32 or features.shape != (len(sampled), 512):
                raise ValueError(f"Invalid cached features: {path}")
            # Reuse a small balanced replay of clean windows from the prior pool.
            continuous = [i for i, s in enumerate(sampled) if (labels[s:s+span] == row["label"]).all()]
            take = min(len(continuous), 6 if row["label"] else 12)
            indices = [continuous[i] for i in np.linspace(0, len(continuous) - 1, take).round().astype(int)]
            selected_pairs = paired_windows(labels, row["intervals"], fps, span)
            status = {
                "id": row["id"], "group": row["group"], "sha": row["sha"], "frames": len(labels),
                "fps": fps, "span": span, "replay_starts": [sampled[i] for i in indices],
                "replay_label": row["label"], "pairs": selected_pairs,
            }
            for i in indices:
                examples.append(features[i])
                targets.append(row["label"])
                groups.append(row["group"])
            fresh = sorted({s for pre, post, _ in selected_pairs for s in (pre, post)})
            starts_to_index = {}
            with torch.inference_mode():
                for offset in range(0, len(fresh), 6):
                    part = fresh[offset:offset+6]
                    clips = torch.stack([read_clip(cap, s, s + span, False) for s in part]).to(device)
                    embeddings = net(clips).cpu().numpy()
                    for s, x in zip(part, embeddings, strict=True):
                        starts_to_index[s] = len(examples)
                        examples.append(x)
                        targets.append(int(labels[s+span-1]))
                        groups.append(row["group"])
            pairs.extend((starts_to_index[pre], starts_to_index[post], row["group"])
                         for pre, post, _ in selected_pairs)
            audit.append(status)
        finally:
            cap.release()
        if len(audit) % 10 == 0:
            print(f"Training sources prepared {len(audit)}/{len(fit)}, onset pairs {len(pairs)}", flush=True)
    if set(groups) & held_groups or len({g for _, _, g in pairs}) < 20:
        raise ValueError("Insufficient independent training pairs.")
    return np.stack(examples), np.asarray(targets), groups, pairs, audit


@torch.inference_mode()
def extend_fit(corpus, inventory, project, net, device, read_clip):
    x, y, groups, pairs, audit = corpus
    features = list(x)
    targets = y.tolist()
    extension = []
    for i, row in enumerate(inventory, 1):
        source = (project if row["root"] == "project" else HERE) / row["path"]
        if sha(source) != row["sha"]:
            raise ValueError(f"Additional training footage changed: {source}")
        requested = dict.fromkeys(row["replay_starts"], row["label"])
        for pre, post, _ in row["pairs"]:
            for start, label in ((pre, 0), (post, 1)):
                if start in requested and requested[start] != label:
                    raise ValueError(f"Contradictory labels for {source} at {start}")
                requested[start] = label
        starts = sorted(requested)
        cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        try:
            if (not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - row["fps"]) > .001
                    or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != row["frames"]):
                raise ValueError(f"Additional training video time base changed: {source}")
            index = {}
            for offset in range(0, len(starts), 8):
                batch = starts[offset:offset+8]
                clips = torch.stack([read_clip(cap, s, s + row["span"], False) for s in batch]).to(device)
                for s, feature in zip(batch, net(clips).cpu().numpy(), strict=True):
                    index[s] = len(features)
                    features.append(feature)
                    targets.append(requested[s])
                    groups.append(row["group"])
            pairs.extend((index[pre], index[post], row["group"]) for pre, post, _ in row["pairs"])
            extension.append(row)
        finally:
            cap.release()
        if i % 20 == 0 or i == len(inventory):
            print(f"Added camera sources prepared {i}/{len(inventory)}", flush=True)
    return np.stack(features), np.asarray(targets), groups, pairs, audit, extension


def fit_head(examples, labels, groups, pairs, original, pair_factors=None):
    x, y = torch.from_numpy(examples), torch.from_numpy(labels).float()
    count = Counter(groups)
    weights = torch.tensor([1.0 / count[g] for g in groups])
    for label in (0, 1):
        where = y == label
        weights[where] /= 2 * weights[where].sum()
    prior = original(x).flatten().detach()
    center = (weights[:, None] * x).sum(0)
    scale = (weights[:, None] * (x - center).square()).sum(0).sqrt().clamp_min(0.1)
    normalized = (x - center) / scale
    u = torch.nn.Parameter(torch.zeros(x.shape[1]))
    intercept = torch.nn.Parameter(torch.zeros(()))
    pre = torch.tensor([a for a, _, _ in pairs])
    post = torch.tensor([b for _, b, _ in pairs])
    pair_counts = Counter(g for _, _, g in pairs)
    pair_weights = torch.tensor([1.0 / pair_counts[g] for _, _, g in pairs])
    if pair_factors is not None:
        pair_weights *= torch.as_tensor(pair_factors, dtype=pair_weights.dtype)
    pair_weights /= pair_weights.sum()
    optimizer = torch.optim.LBFGS([u, intercept], max_iter=90, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        logits = prior + normalized @ u + intercept
        classify = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * weights).sum()
        rank = (F.softplus(1.0 + logits[pre] - logits[post]) * pair_weights).sum()
        loss = classify + 0.5 * rank + 0.15 * u.square().sum() + 0.05 * intercept.square()
        loss.backward()
        return loss

    optimizer.step(closure)
    coef = u.detach() / scale
    return coef, intercept.detach() - center @ coef


def focus_factors(inventory, training):
    selected = {(r["id"], r["onset_frame"]) for r in inventory["focus_onsets"]}
    audited = [(r["id"], t) for r in training for _, _, t in r["pairs"]]
    if not selected or len(selected) != len(inventory["focus_onsets"]) or not selected <= set(audited):
        raise ValueError("Focused onsets must be unique prior training annotations.")
    weight = inventory["focused_pair_weight"]
    return [weight if key in selected else 1.0 for key in audited]


def cached_ubi(rows, role, project, video, occupancy_cache):
    bank = project / "work/ubi_alarm_deneyi"
    cached = next((bank / "kamera_ozellikleri").glob("*/"))
    references = {r["id"]: r for r in read(bank / "zaman_skorlari.json")["records"]}
    for row in rows:
        if role == "validation":
            record = references[row["id"]]
            if record["truth"] != row["intervals"]:
                raise ValueError("Archived evaluation annotations differ.")
            fps, frames, span, starts = (record[k] for k in ("fps", "frames", "span", "starts"))
            path = cached / f"{row['sha']}.npy"
        else:
            path = occupancy_cache / f"calibration-{row['sha']}.npy"
            source = project / "work/veri/ubi-fights" / row["path"]
            cap = cv2.VideoCapture(str(source))
            try:
                fps, frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            finally:
                cap.release()
            span, starts = video.starts_for_video(frames, fps)
            record = None
        features = np.load(path, allow_pickle=False)
        if features.shape != (len(starts), 512) or features.dtype != np.float32:
            raise ValueError(f"Invalid cached features: {path}")
        keep = [i for i, s in enumerate(starts) if s % max(1, round(0.8 * fps)) == 0]
        if [starts[i] for i in keep] != list(range(0, frames-span+1, max(1, round(0.8*fps)))):
            raise ValueError(f"Missing causal grid windows: {path}")
        yield {
            "id": row["id"], "label": row["label"], "group": row["group"], "sha": row["sha"],
            "duration": frames / fps, "times": [(starts[i] + span) / fps for i in keep],
            "events": [[a / fps, b / fps] for a, b in row["intervals"]],
            "features": torch.from_numpy(features[keep]),
            "reference": [record["scores"][i] for i in keep] if record else None,
        }


@torch.inference_mode()
def external_rows(video, net, device):
    previous = read(HERE / "r3d-alarm-zamani-sonuclari.json")["runs"]
    for case, ref in zip(cases(), previous, strict=True):
        path = case["path"]
        if sha(path) != case["sha256"] or ref["source_sha256"] != case["sha256"]:
            raise ValueError(f"External video changed: {path}")
        fps, first, stop = (case[k] for k in ("fps", "first", "stop"))
        span = round(1.6 * fps)
        starts = list(range(0, stop-first-span+1, max(1, round(0.8 * fps))))
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        try:
            if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
                raise ValueError(f"Unable to open external test video: {path}")
            features = torch.cat([net(batch).cpu() for batch in
                                  video.normalized_batches(cap, starts, span, device)])
        finally:
            cap.release()
        truth = case["truth"]
        print("External source scored", path.name, flush=True)
        yield {
            "id": path.name, "sha": case["sha256"], "label": int(truth is not None),
            "duration": (stop - first) / fps, "times": [(s + span) / fps for s in starts],
            "events": [[(a - first) / fps for a in truth]] if truth else [],
            "features": features, "reference": [r["score"] for r in ref["observations"]],
        }


@torch.inference_mode()
def predictions(rows, original, coef, bias, strength):
    result = []
    weight = original.weight.detach() + strength * coef[None, :]
    offset = original.bias.detach() + strength * bias
    for row in rows:
        x = row["features"]
        base = original(x).flatten().detach().double()
        baseline = base.sigmoid().numpy()
        if row["reference"] is not None and not np.allclose(baseline, row["reference"], rtol=0, atol=.001):
            raise ValueError(f"Original model does not reproduce scoring for {row['id']}")
        candidate = F.linear(x, weight, offset).flatten().double().sigmoid().numpy()
        result.append((row, baseline, candidate))
    return result


def scorecard(rows, threshold):
    results = []
    for row, base, candidate in rows:
        result = {k: v for k, v in row.items() if k not in ("reference", "features")}
        result["rules"] = {}
        for name, scores, cut in (("base", base, BASE_CUT), ("candidate", candidate, threshold)):
            # The decision helper consumes confidence at a fixed cutoff. The
            # equivalent binary sequence preserves the exact threshold decision.
            decisions = [{"time_s": t, "score": float(p >= cut), "cadences": [2]}
                         for t, p in zip(row["times"], scores, strict=True)]
            result["rules"][name] = measure(row, decisions, (2, False, 1))
        results.append(result)
    return {"summary": {name: summary(results, name) for name in ("base", "candidate")}, "records": results}


def calibrate(rows):
    # Choose a cutoff using only independent-in-this-experiment calibration
    # normals. Keep both the number of affected clips and exposure duration.
    baseline = scorecard(rows, 1.0)["summary"]["base"]
    normal = [(r, p) for r, _, p in rows if not r["label"]]
    cuts = np.unique(np.concatenate([p for _, p in normal]))
    limits = np.r_[BASE_CUT, np.nextafter(cuts[cuts >= BASE_CUT], np.inf)]
    low, high = 0, len(limits) - 1
    while low < high:
        i = (low + high) // 2
        active = [(p >= limits[i], np.diff(r["times"] + [r["duration"]])) for r, p in normal]
        clips = sum(a.any() for a, _ in active)
        seconds = sum(w[a].sum() for a, w in active)
        if clips <= baseline["normals_with_alarm"] and seconds <= baseline["normal_alarm_seconds"] + 1e-8:
            high = i
        else:
            low = i + 1
    return float(limits[low])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--extensions", type=Path, help="Verified additions to the original training windows.")
    parser.add_argument("--compare-control", type=Path, help="Previous local-camera result for a fixed-settings comparison.")
    parser.add_argument("--focus", action="store_true", help="Emphasize the checked training onsets and add reviewed normal windows.")
    args = parser.parse_args()
    if args.compare_control and not args.extensions:
        parser.error("--compare-control requires --extensions")
    if args.focus and not args.compare_control:
        parser.error("--focus requires a fixed control")
    repo = args.repo.resolve()
    project = repo.parent
    data = repo / "ml/veri"
    checkpoint = repo / "backend/models/ubi_r3d18.pt"
    if sha(checkpoint) != CHECKPOINT:
        raise ValueError("Pretrained checkpoint changed.")
    sys.path.insert(0, str(repo / "ml"))
    from ilk_egitim import atomic_save, read_clip
    from kare_etiketli_zaman import roles, training_grid
    from zor_kesit_egitimi import setup, video

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    records = [json.loads(line) for line in (data / "egitim_ayrimi_v1.jsonl").read_text(encoding="utf-8").splitlines()]
    selected = roles([r for r in records if r["source"] == "UBI" and r["indoor_fixed"]])
    exclusions = read(data / "zaman_egitimi_kalite_kontrolu.json")["fit_exclusions"]
    excluded = {r["id"] for r in exclusions}
    fit = [r for r in selected["fit"] if r["id"] not in excluded]
    training_sha = {r["sha"] for r in fit}
    if training_sha & {r["sha256"] for r in cases()}:
        raise ValueError("External recording leaked into training.")
    held = {r["group"] for split in ("calibration", "validation") for r in selected[split]}
    inventory = read(args.extensions) if args.extensions else {}
    added = inventory.get("records", [])
    control = read(args.compare_control) if args.compare_control else None
    if control is not None:
        old_training = control["training"]
        common = old_training["additional_sources"]
        same_base = control["weights_sha256"] == CHECKPOINT and {
            (r["id"], r["sha"]) for r in old_training["sources"]
        } == {(r["id"], r["sha"]) for r in fit}
        tail = added[len(common):]
        valid_addition = [r["source"] == "UBI-Fights" and not r["label"] if args.focus
                          else r["source"] == "ADNet/UCF-Crime V2" for r in tail]
        if (not same_base or old_training["additional_manifest_sha256"] != inventory.get("local_inventory_sha256")
                or not tail or added[:len(common)] != common or not all(valid_addition)):
            raise ValueError("The shared training inventory or the verified extension differs.")
    if added:
        forbidden = training_sha | {r["sha256"] for r in cases()} | {
            r["sha"] for split in ("calibration", "validation") for r in selected[split]
        }
        if (len({r["sha"] for r in added}) != len(added) or any(
            r["sha"] in forbidden or r["group"] in held for r in added
        )):
            raise ValueError("An added recording overlaps with fitting, calibration, or testing.")
    net, original_gpu, device = setup(checkpoint)
    original = original_gpu.to("cpu")
    root = project / "work/veri/ubi-fights"
    cache = project / "work/ubi_alarm_deneyi/kare_etiketli" / f"occupancy-v1-{CHECKPOINT}"
    x, y, group, pairs, audit = collect_fit(fit, root, cache, held,
                                          (training_grid, read_clip, video, net, device))
    if control is not None and json.loads(json.dumps(audit)) != control["training"]["sources"]:
        raise ValueError("The original training windows differ from the control.")
    factors = focus_factors(inventory, audit) if args.focus else None
    extension = []
    if added:
        x, y, group, pairs, audit, extension = extend_fit(
            (x, y, group, pairs, audit), added, project, net, device, read_clip,
        )
    if factors is not None:
        factors.extend([1.0] * (len(pairs) - len(factors)))
    coef, bias = fit_head(x, y, group, pairs, original, factors)
    print("Fitted", len(x), "examples and", len(pairs), "onset pairs", flush=True)
    calib = list(cached_ubi(selected["calibration"], "calibration", project, video, cache))
    trials = []
    if control is not None:
        strength, cut = (control["selected"][k] for k in ("strength", "threshold"))
        scores = predictions(calib, original, coef, bias, strength)
        trials.append((strength, cut, scorecard(scores, cut)["summary"]))
    else:
        for strength in (0.25, 0.5, 1.0):
            scores = predictions(calib, original, coef, bias, strength)
            cut = calibrate(scores)
            card = scorecard(scores, cut)["summary"]
            trials.append((strength, cut, card))
        strength, cut, _ = max(trials, key=lambda t: (
            t[2]["candidate"]["events_within_5s"], t[2]["candidate"]["events_within_2s"],
            t[2]["candidate"]["events_with_timely_alarm"], -t[0],
        ))
    print(f"Locked candidate strength={strength}, threshold={cut:.6f}", flush=True)
    experiment_name = "r3d-baslangic-cok-kamera" if args.extensions else "r3d-baslangic"
    if control is not None:
        experiment_name = "r3d-baslangic-hedefli" if args.focus else "r3d-baslangic-adnet"
    head = HERE / f"{experiment_name}-aday-katmani.pth"
    atomic_save({
        "base_sha256": CHECKPOINT, "threshold": cut, "residual_strength": strength,
        "fc.weight": original.weight.detach() + strength * coef[None, :],
        "fc.bias": original.bias.detach() + strength * bias,
    }, head)
    u = list(cached_ubi(selected["validation"], "validation", project, video, cache))
    ubi = scorecard(predictions(u, original, coef, bias, strength), cut)
    ext = list(external_rows(video, net, device))
    external = scorecard(predictions(ext, original, coef, bias, strength), cut)
    checks = {}
    for name, suite in (("ubi", ubi), ("external", external)):
        base, new = (suite["summary"][k] for k in ("base", "candidate"))
        checks[name] = {
            "first_5s_improved": new["events_within_5s"] > base["events_within_5s"],
            "first_5s_kept": new["events_within_5s"] >= base["events_within_5s"],
            "event_recall_kept": new["events_with_timely_alarm"] >= base["events_with_timely_alarm"],
            "false_clips_not_increased": new["normals_with_alarm"] <= base["normals_with_alarm"],
            "false_seconds_not_increased": new["normal_alarm_seconds"] <= base["normal_alarm_seconds"] + 1e-8,
        }
    accepted = (
        any(c["first_5s_improved"] for c in checks.values())
        and all(v for c in checks.values() for k, v in c.items() if k != "first_5s_improved")
    )
    output = {
        "method": "Frozen R3D-18 feature extractor, fine-tuned residual classification head. Train paired 1.6 s windows just before and 0.8/1.4 s after labelled onset. Preserve clean replay examples. Threshold and head strength locked on calibration before held-out scoring.",
        "timing": "Causal 0.8 s grid. A new alarm onset must fall within the labelled event. Window-end source time, excluding hardware and alert delivery overhead.",
        "scope": "Prior UBI development split and previously examined external pilot, both excluded from candidate training and calibration.",
        "weights_sha256": CHECKPOINT, "head_sha256": sha(head),
        "training": {
            "examples": len(y), "positive": int(y.sum()), "negative": int(len(y) - y.sum()),
            "pairs": len(pairs), "groups_with_pairs": len({g for _, _, g in pairs}),
            "sources": audit, "excluded_sources": exclusions,
        },
        "calibration_trials": [{"strength": s, "threshold": t, "summary": a} for s, t, a in trials],
        "selected": {"strength": strength, "threshold": cut},
        "ubi": ubi, "external": external, "checks": checks, "accepted": accepted,
    }
    if args.extensions:
        output["training"]["additional_sources"] = extension
        output["training"]["additional_manifest_sha256"] = sha(args.extensions)
    if control is not None:
        comparison = {}
        before, after = ("without_focus", "with_focus") if args.focus else ("without_adnet", "with_adnet")
        for name, suite in (("ubi", ubi), ("external", external)):
            previous = control[name]
            if len(previous["records"]) != len(suite["records"]) or any(
                old["sha"] != new["sha"] or old["events"] != new["events"] or old["times"] != new["times"]
                or old["rules"]["base"] != new["rules"]["base"]
                for old, new in zip(previous["records"], suite["records"], strict=True)
            ):
                raise ValueError(f"Control evaluation footage or decision grid differs: {name}")
            comparison[name] = {before: previous["summary"]["candidate"],
                                after: suite["summary"]["candidate"]}
        output["method"] += " The head strength and threshold were copied from the local-camera control."
        key = "focused_comparison" if args.focus else "adnet_comparison"
        output[key] = {
            "control_report": args.compare_control.name,
            "control_sha256": sha(args.compare_control),
            "added_records": len(added) - len(control["training"]["additional_sources"]),
            "by_test_set": comparison,
        }
    if args.focus:
        output["training"]["focus_onsets"] = inventory["focus_onsets"]
        output["training"]["focused_pair_weight"] = inventory["focused_pair_weight"]
        output["method"] += " The reviewed onset pairs receive extra weight in the ranking loss; new normal windows are included in classification."
    (HERE / f"{experiment_name}-egitimi-sonuclari.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(json.dumps({"ubi": ubi["summary"], "external": external["summary"],
                      "checks": checks, "accepted": accepted}, indent=2), flush=True)


if __name__ == "__main__":
    main()
