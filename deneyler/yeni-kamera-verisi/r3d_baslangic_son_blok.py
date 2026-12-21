"""Train R3D-18 layer4 and fc on paired onset clips and test a locked candidate."""

import argparse
import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from r3d_baslangic_egitimi import (
    BASE_CUT, CHECKPOINT, HERE, cached_ubi, cases, paired_windows, read, scorecard, sha,
)

SEED = 22091201
EPOCHS = 2
LR_BLOCK = 3e-6
LR_HEAD = 3e-5
PREFIX_BATCH = 10
EVAL_BATCH = 16
DECODE_WORKERS = 3
TRAIN_REPORT = HERE / "r3d-baslangic-egitimi-sonuclari.json"
# The initial evaluator required a different decode grid. Its training
# code and settings are identical, so those fitted weights can be reused.
INITIAL_TRAINING_CODE = "c92127af5c66e8dc559850b944a7e2af59010464e286a367235496cbf7be26e7"


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def open_video(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video {path}")
    return cap


@torch.no_grad()
def train_embeddings(report, sources, root, prefix, device, read_clip):
    features, targets, groups, replay, pairs = [], [], [], [], []
    for position, audit in enumerate(report, 1):
        source = sources[audit["id"]]
        path = root / source["path"]
        if any(source[key] != audit[key] for key in ("group", "sha")) or source["label"] != audit["replay_label"]:
            raise ValueError(f"Training inventory differs for {path}")
        if sha(path) != audit["sha"]:
            raise ValueError(f"Training recording changed: {path}")
        labels = np.loadtxt(root / "annotation" / f"{path.stem}.csv", dtype=np.int64)
        edges = np.flatnonzero(np.diff(labels, prepend=0, append=0)).reshape(-1, 2).tolist()
        if len(labels) != audit["frames"] or not np.isin(labels, (0, 1)).all() or edges != source["intervals"]:
            raise ValueError(f"Training annotations changed: {path}")
        span = audit["span"]
        if paired_windows(labels, edges, audit["fps"], span) != [tuple(p) for p in audit["pairs"]]:
            raise ValueError(f"Onset pairs differ: {path}")
        clean = audit["replay_starts"]
        for start in clean:
            if not (0 <= start <= len(labels) - span and
                    (labels[start:start + span] == audit["replay_label"]).all()):
                raise ValueError(f"Invalid replay label at {path}:{start}")

        early = {s for pre, post, _ in audit["pairs"] for s in (pre, post)}
        starts = sorted(set(clean) | early)
        locations = {}
        cap = open_video(path)
        try:
            for offset in range(0, len(starts), PREFIX_BATCH):
                part = starts[offset:offset + PREFIX_BATCH]
                clips = torch.stack([read_clip(cap, s, s + span, False) for s in part]).to(device)
                batch = prefix(clips).to(device="cpu", dtype=torch.float16)
                for start, item in zip(part, batch, strict=True):
                    locations[start] = len(features)
                    features.append(item.clone())
                    targets.append(int(labels[start + span - 1]))
                    groups.append(audit["group"])
        finally:
            cap.release()
        replay.extend(locations[s] for s in clean)
        pairs.extend((locations[pre], locations[post], audit["group"]) for pre, post, _ in audit["pairs"])
        if position % 15 == 0 or position == len(report):
            print(f"Prepared frozen features {position}/{len(report)} sources", flush=True)
    if any(targets[pre] != 0 or targets[post] != 1 for pre, post, _ in pairs):
        raise ValueError("Incorrect target order in onset pairs.")
    return torch.stack(features), torch.tensor(targets, dtype=torch.float32), groups, replay, pairs


def fit(tail, base, corpus, device, atomic_save, folder):
    features, targets, groups, replay, pairs = corpus
    optimizer = torch.optim.AdamW([
        {"params": tail[0].parameters(), "lr": LR_BLOCK},
        {"params": tail[-1].parameters(), "lr": LR_HEAD},
    ], weight_decay=0.001)
    group_sizes = Counter(group for _, _, group in pairs)
    pair_weights = torch.tensor([1 / group_sizes[g] for _, _, g in pairs])
    replay_labels = targets[replay]
    replay_groups = Counter(groups[i] for i in replay)
    replay_weights = torch.tensor([1 / replay_groups[groups[i]] for i in replay])
    for label in (0, 1):
        keep = replay_labels == label
        replay_weights[keep] *= len(replay) / (2 * replay_weights[keep].sum())
    # Running normalization statistics are kept at their original values for
    # both small-batch passes; affine weights in layer4 still receive gradients.
    tail.eval()
    logs = []
    for epoch in range(1, EPOCHS + 1):
        rng = torch.Generator().manual_seed(SEED + epoch)
        pair_order = torch.randperm(len(pairs), generator=rng).split(4)
        replay_order = torch.randperm(len(replay), generator=rng).tensor_split(len(pair_order))
        losses = []
        for pair_indices, replay_positions in zip(pair_order, replay_order, strict=True):
            pre = [pairs[i][0] for i in pair_indices]
            post = [pairs[i][1] for i in pair_indices]
            replay_batch = [replay[i] for i in replay_positions]
            count = len(pre)
            batch = features[pre + post + replay_batch].to(device=device, dtype=torch.float32)
            y = targets[pre + post + replay_batch].to(device)
            pre_w = pair_weights[pair_indices].to(device)
            replay_w = replay_weights[replay_positions].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = tail(batch).flatten()
            negative, positive = logits[:count], logits[count:2 * count]
            onset_bce = (F.softplus(negative) + F.softplus(-positive)) / 2
            rank = F.softplus(1 + negative - positive)
            onset_loss = ((onset_bce + 0.35 * rank) * pre_w).sum() / pre_w.sum()
            labels = y[2 * count:]
            replay_logits = logits[2 * count:]
            with torch.no_grad():
                original = base(batch[2 * count:]).flatten().sigmoid()
            replay_loss = (
                (F.binary_cross_entropy_with_logits(replay_logits, labels, reduction="none") +
                 F.binary_cross_entropy_with_logits(replay_logits, original, reduction="none")) *
                replay_w
            ).sum() / (2 * replay_w.sum())
            loss = onset_loss + 0.65 * replay_loss
            loss.backward()
            nn.utils.clip_grad_norm_(tail.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        state = {key: value.detach().cpu() for key, value in tail.state_dict().items()}
        atomic_save(state, folder / f"epoch-{epoch}.pt")
        logs.append({"epoch": epoch, "updates": len(losses), "mean_loss": float(np.mean(losses))})
        print(f"Epoch {epoch}/{EPOCHS}: {len(losses)} updates, mean loss {np.mean(losses):.4f}", flush=True)
    return logs


def clip_batches(cap, starts, span, first, frame_rgb):
    # Reuse resized sample frames shared by adjacent windows. Skipped frames
    # decode without BGR conversion or resizing.
    indices = np.linspace(0, span - 1, 16).round().astype(int)
    required = {start + int(i) for start in starts for i in indices}
    if first and not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
        raise ValueError(f"Unable to seek to frame {first}")
    last = -1
    cache, batch = {}, []
    for start in starts:
        cache = {i: frame for i, frame in cache.items() if i >= start}
        targets = [start + int(i) for i in indices]
        while last < targets[-1]:
            if not cap.grab():
                raise ValueError(f"Missing source frame {first + last + 1}")
            last += 1
            if last in required:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Unreadable source frame {first + last}")
                cache[last] = frame_rgb(frame)
        batch.append(np.stack([cache[i] for i in targets]))
        if len(batch) == EVAL_BATCH:
            yield np.stack(batch)
            batch.clear()
    if batch:
        yield np.stack(batch)


def source_ubi(selected, role, project, video, occupancy_cache, base):
    """Attach the locked reference scores and exact source frame grid."""
    with torch.inference_mode():
        for source, row in zip(selected, cached_ubi(selected, role, project, video, occupancy_cache), strict=True):
            path = project / "work/veri/ubi-fights" / source["path"]
            cap = open_video(path)
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            finally:
                cap.release()
            span = round(1.6 * fps)
            starts = list(range(0, frames - span + 1, max(1, round(0.8 * fps))))
            if not np.allclose([(s + span) / fps for s in starts], row["times"], atol=1e-8, rtol=0):
                raise ValueError(f"Evaluation grid differs for {path}")
            baseline = base(row["features"]).flatten().sigmoid().cpu().numpy()
            reference = row.pop("reference")
            if reference is not None and not np.allclose(baseline, reference, atol=0.001, rtol=0):
                raise ValueError(f"Archived base predictions differ for {path}")
            del row["features"]
            yield dict(row, path=path, first=0, starts=starts, span=span,
                       baseline=np.asarray(reference) if reference is not None else baseline)


def source_external():
    previous = read(HERE / "r3d-alarm-zamani-sonuclari.json")["runs"]
    for case, ref in zip(cases(), previous, strict=True):
        if ref["source_sha256"] != case["sha256"] or ref["replay_source_frames"] != [case["first"], case["stop"]]:
            raise ValueError("Unexpected external evaluation source.")
        fps, first, stop = (case[key] for key in ("fps", "first", "stop"))
        span = round(1.6 * fps)
        starts = list(range(0, stop - first - span + 1, max(1, round(0.8 * fps))))
        truth = case["truth"]
        yield {
            "id": case["path"].name, "path": case["path"], "sha": case["sha256"],
            "label": int(truth is not None), "duration": (stop - first) / fps,
            "times": [(s + span) / fps for s in starts],
            "events": [[(a - first) / fps for a in truth]] if truth else [],
            "first": first, "span": span, "starts": starts,
            "baseline": np.asarray([r["score"] for r in ref["observations"]]),
        }


def evaluation_inputs(rows, frame_rgb, phase, folder):
    def prepare(row):
        path = row["path"]
        if sha(path) != row["sha"]:
            raise ValueError(f"Test video changed: {path}")
        stored = folder / f"{phase}-{row['sha']}.json"
        if stored.is_file():
            return stored, None
        cap = open_video(path)
        try:
            return stored, list(clip_batches(cap, row["starts"], row["span"], row["first"], frame_rgb))
        finally:
            cap.release()

    # Decode a bounded number of recordings concurrently. GPU inference
    # remains serial and scores are persisted after each recording.
    iterator = iter(rows)
    with ThreadPoolExecutor(max_workers=DECODE_WORKERS) as workers:
        while block := list(islice(iterator, DECODE_WORKERS)):
            futures = [workers.submit(prepare, row) for row in block]
            for row, future in zip(block, futures, strict=True):
                yield row, *future.result()


@torch.inference_mode()
def evaluate(rows, prefix, base, tails, device, video, phase, folder):
    mean = torch.tensor([0.43216, 0.394666, 0.37645], device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor([0.22803, 0.22145, 0.216989], device=device).view(1, 3, 1, 1, 1)
    results = []
    inputs = evaluation_inputs(rows, video.frame_rgb, phase, folder)
    for i, (row, stored, batches) in enumerate(inputs, 1):
        if batches is None:
            candidate = read(stored)
        else:
            candidate = [[] for _ in tails]
            for offset, batch in enumerate(batches):
                x = torch.from_numpy(batch).to(device).permute(0, 4, 1, 2, 3).contiguous().float() / 255
                features = prefix((x - mean) / std)
                if offset == 0:
                    baseline = base(features).flatten().sigmoid().cpu().numpy()
                    if not np.allclose(baseline, row["baseline"][:len(baseline)], atol=0.002, rtol=0):
                        raise ValueError(f"Decoded baseline differs for {row['path']}")
                for tail, scores in zip(tails, candidate, strict=True):
                    scores.extend(tail(features).flatten().sigmoid().cpu().tolist())
            write_json(stored, candidate)
        if len(candidate) != len(tails) or any(len(s) != len(row["times"]) or not np.isfinite(s).all()
                                               for s in candidate):
            raise ValueError(f"Invalid score file: {stored}")
        clean = {key: v for key, v in row.items() if key not in ("path", "first", "span", "starts", "baseline")}
        results.append((clean, row["baseline"], [np.asarray(s) for s in candidate]))
        if i % 4 == 0 or phase == "external":
            print(f"{phase} scored {i}: {row['id']}", flush=True)
    return results


def select_threshold(rows):
    normal = [(r, b, c) for r, b, c in rows if not r["label"]]
    budgets = scorecard(normal, 1.0)["summary"]["base"]
    scores = np.unique(np.concatenate([p for _, _, p in normal])).astype(np.float32)
    choices = np.r_[BASE_CUT, np.nextafter(scores[scores >= BASE_CUT], np.float32(np.inf))]
    exposures = [(np.diff(r["times"] + [r["duration"]]), p) for r, _, p in normal]
    low, high = 0, len(choices) - 1
    while low < high:
        mid = (low + high) // 2
        masks = [(w, p >= choices[mid]) for w, p in exposures]
        if (sum(a.any() for _, a in masks) <= budgets["normals_with_alarm"] and
                sum(w[a].sum() for w, a in masks) <= budgets["normal_alarm_seconds"] + 1e-8):
            high = mid
        else:
            low = mid + 1
    cut = float(choices[low])
    if not 0 < cut < 1:
        raise ValueError("No usable threshold at the calibration false-alarm budget.")
    return cut


def suite_checks(card):
    b, c = (card["summary"][name] for name in ("base", "candidate"))
    return {
        "first_5s_improved": c["events_within_5s"] > b["events_within_5s"],
        "first_5s_kept": c["events_within_5s"] >= b["events_within_5s"],
        "event_recall_kept": c["events_with_timely_alarm"] >= b["events_with_timely_alarm"],
        "false_clips_not_increased": c["normals_with_alarm"] <= b["normals_with_alarm"],
        "false_seconds_not_increased": c["normal_alarm_seconds"] <= b["normal_alarm_seconds"] + 1e-8,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    project = repo.parent
    checkpoint = repo / "backend/models/ubi_r3d18.pt"
    if sha(checkpoint) != CHECKPOINT:
        raise ValueError("Unexpected original checkpoint.")
    report = read(TRAIN_REPORT)
    if report["weights_sha256"] != CHECKPOINT:
        raise ValueError("Training windows were defined for a different checkpoint.")
    data = repo / "ml/veri"
    sys.path.insert(0, str(repo / "ml"))
    from ilk_egitim import atomic_save, read_clip
    from kare_etiketli_zaman import roles
    from zaman_olcumu import video

    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires the local CUDA device.")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    rows = [json.loads(line) for line in (data / "egitim_ayrimi_v1.jsonl").read_text(encoding="utf-8").splitlines()]
    selected = roles([r for r in rows if r["source"] == "UBI" and r["indoor_fixed"]])
    audited = report["training"]["sources"]
    train = {r["id"]: r for r in selected["fit"]}
    exclusions = {r["id"] for r in report["training"]["excluded_sources"]}
    if {r["id"] for r in audited} != set(train) - exclusions:
        raise ValueError("The verified training cohort changed.")
    if {r["sha"] for r in audited} & {r["sha256"] for r in cases()}:
        raise ValueError("External test recording leaked into fitting.")
    model, device, threshold = video.load_model(checkpoint, checkpoint.stat().st_mtime_ns)
    if threshold != BASE_CUT:
        raise ValueError("Base threshold changed.")
    prefix = nn.Sequential(model.stem, model.layer1, model.layer2, model.layer3).eval().requires_grad_(False)
    base = nn.Sequential(model.layer4, model.avgpool, nn.Flatten(1), model.fc).eval().requires_grad_(False)
    tail = deepcopy(base).requires_grad_(True)
    head = deepcopy(model.fc).cpu()
    folder = HERE / "r3d-son-blok-calisma"
    folder.mkdir(exist_ok=True)
    fingerprint = {"training_report": sha(TRAIN_REPORT), "code": sha(Path(__file__)),
                   "base": CHECKPOINT, "arch": sha(Path(video.__file__))}
    state_path = folder / "training.json"
    if state_path.is_file():
        training = read(state_path)
        if training["fingerprint"] not in (fingerprint, dict(fingerprint, code=INITIAL_TRAINING_CODE)):
            raise ValueError(f"Run directory contains a different experiment: {folder}")
    else:
        start = time.monotonic()
        corpus = train_embeddings(audited, train, project / "work/veri/ubi-fights", prefix, device, read_clip)
        training = {"fingerprint": fingerprint, "examples": len(corpus[0]),
                    "labels": dict(Counter(int(x) for x in corpus[1])), "replay": len(corpus[3]),
                    "pairs": len(corpus[4]), "records": len(audited),
                    "epochs": fit(tail, base, corpus, device, atomic_save, folder),
                    "seconds": time.monotonic() - start}
        del corpus
        write_json(state_path, training)

    tails = []
    for log in training["epochs"]:
        candidate = deepcopy(base)
        state = torch.load(folder / f"epoch-{log['epoch']}.pt", weights_only=True, map_location="cpu")
        candidate.load_state_dict(state)
        if any(not any(not torch.equal(x, y) for x, y in zip(candidate[i].parameters(), base[i].parameters()))
               for i in (0, -1)):
            raise ValueError("Both the last feature block and the head must update.")
        tails.append(candidate)
    del tail
    cache = project / "work/ubi_alarm_deneyi/kare_etiketli" / f"occupancy-v1-{CHECKPOINT}"
    cal = evaluate(source_ubi(selected["calibration"], "calibration", project, video, cache, head),
                   prefix, base, tails, device, video, "calibration", folder)
    trials = []
    for i in range(len(tails)):
        scores = [(row, b, candidates[i]) for row, b, candidates in cal]
        cut = select_threshold(scores)
        trials.append({"epoch": i + 1, "threshold": cut, "summary": scorecard(scores, cut)["summary"]})
    best = max(trials, key=lambda t: (
        t["summary"]["candidate"]["events_within_5s"], t["summary"]["candidate"]["events_within_2s"],
        t["summary"]["candidate"]["events_with_timely_alarm"], -t["epoch"],
    ))
    chosen = tails[best["epoch"] - 1]
    print(f"Locked epoch {best['epoch']} threshold {best['threshold']:.6f}", flush=True)
    write_json(folder / "locked.json", {"selected": best, "trials": trials})
    results = {}
    for name, corpus in (
        ("ubi", source_ubi(selected["validation"], "validation", project, video, cache, head)),
        ("external", source_external()),
    ):
        scored = evaluate(corpus, prefix, base, [chosen], device, video, name, folder)
        card = scorecard([(r, b, c[0]) for r, b, c in scored], best["threshold"])
        results[name] = card
        print(name, json.dumps(card["summary"]), flush=True)
    checks = {name: suite_checks(card) for name, card in results.items()}
    accepted = (
        any(c["first_5s_improved"] for c in checks.values())
        and all(v for c in checks.values() for k, v in c.items() if k != "first_5s_improved")
    )
    trained = folder / f"epoch-{best['epoch']}.pt"
    output = {
        "method": "R3D-18 layer4 and fc jointly fine-tuned on verified pre-onset and early fight windows. "
                  "Stem and layers 1–3 frozen. Replay classification and original-model soft targets used to limit drift.",
        "timing": "Identical causal 1.6 s windows every 0.8 s, at video window-end time. "
                  "The score must rise above threshold during the annotated event. Excludes live system latency.",
        "scope": "UBI development and previously evaluated external pilot, held apart from fitting and calibration.",
        "base_sha256": CHECKPOINT, "trained_tail_sha256": sha(trained),
        "training": training, "calibration_trials": trials, "selected": best,
        "checks": checks, "accepted": accepted, **results,
    }
    if accepted:
        model.layer4.load_state_dict(chosen[0].state_dict())
        model.fc.load_state_dict(chosen[-1].state_dict())
        exported = HERE / "ubi_r3d18_onset_candidate.pt"
        atomic_save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                     "threshold": best["threshold"]}, exported)
        output["candidate_sha256"] = sha(exported)
    write_json(HERE / "r3d-baslangic-son-blok-sonuclari.json", output)
    print("Accepted:", accepted, json.dumps(checks), flush=True)


if __name__ == "__main__":
    main()
