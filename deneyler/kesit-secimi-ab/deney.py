"""Paired ablation of positive-window selection in the offline R3D-18 model."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SEED = 22091129
EPOCHS = 2
BATCH = 6
THRESHOLD = 0.82
BASE_SHA = "45fd0386888fb0385dc3973539a51171921558915678918a8238fe3b6fcfd40f"
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, report):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def clip_pair(row, frames, span, rng):
    random_start = rng.randint(0, frames - span)
    # A positive target ends while the event is active. Permit context for
    # sub-window events with at least half the clip marked positive.
    choices = []
    for start, end in row["intervals"]:
        if end - start >= span + 1:
            choices.append((start, end - span - 1))
        elif end >= span + 1 and (end - max(start, end - span - 1) - 1) * 2 >= span:
            choices.append((end - span - 1, end - span - 1))
    if row["label"] and not choices:
        return None
    aligned_start = rng.randint(*rng.choice(choices)) if choices else random_start
    return random_start, aligned_start


def train_rows(rows, metadata, root, excluded, read_clip):
    rng = random.Random(SEED)
    positives = [
        row for row in rows if row["label"] and row["id"] not in excluded
        and clip_pair(row, metadata[row["id"]]["video_kare"],
                      round(1.6 * metadata[row["id"]]["fps"]), rng) is not None
    ]
    neg_pool = [row for row in rows if not row["label"] and row["id"] not in excluded]
    negatives = []
    for indoor in (False, True):
        count = sum(row["indoor_fixed"] == indoor for row in positives)
        negatives.extend(rng.sample([row for row in neg_pool if row["indoor_fixed"] == indoor], count))
    selected = sorted(positives + negatives, key=lambda row: row["id"])
    records = []
    for row in selected:
        path = root / row["path"]
        info = metadata[row["id"]]
        labels = root / "annotation" / (path.stem + ".csv")
        if digest(path) != row["sha"] or digest(labels) != info["etiket_sha256"]:
            raise ValueError(f"Training data differs from the inventory: {path}")
        annotation = np.loadtxt(labels, dtype=np.uint8)
        intervals = np.flatnonzero(np.diff(annotation, prepend=0, append=0)).reshape(-1, 2).tolist()
        if intervals != row["intervals"] or len(annotation) != info["video_kare"]:
            raise ValueError(f"Training interval differs: {path}")
    print(f"Verified {len(positives)} matched positive and {len(negatives)} negative training videos.", flush=True)
    for epoch in range(1, EPOCHS + 1):
        rng = random.Random(SEED + epoch)
        order = selected.copy()
        rng.shuffle(order)
        clips = []
        epoch_rows = []
        for row in order:
            path = root / row["path"]
            info = metadata[row["id"]]
            span = min(info["video_kare"], max(1, round(info["fps"] * 1.6)))
            starts = clip_pair(row, info["video_kare"], span, rng)
            flip = rng.random() < 0.5

            def decode(start):
                cap = cv2.VideoCapture(str(path))
                try:
                    return read_clip(cap, start, start + span, flip)
                except (OSError, cv2.error):
                    cap.release()
                    cap = cv2.VideoCapture(str(path))
                    return read_clip(cap, start, start + span, flip, sequential=True)
                finally:
                    cap.release()

            random_start, aligned_start = starts
            a = decode(random_start)
            b = a if aligned_start == random_start else decode(aligned_start)
            clips.append((a, b, row["label"]))
            occupancies = [
                sum(max(0, min(end, start + span) - max(begin, start)) for begin, end in row["intervals"]) / span
                for start in starts
            ]
            epoch_rows.append(dict(id=row["id"], label=row["label"], indoor_fixed=row["indoor_fixed"],
                                   starts=starts, span=span, flip=flip, event_occupancies=occupancies))
            if len(clips) == BATCH:
                yield clips
                clips = []
        if clips:
            yield clips
        records.append(epoch_rows)
        write(HERE / "egitim-pencereleri.json", dict(seed=SEED, completed_epochs=records))


def fit(tails, prefix, batches, device):
    optimizers = [
        torch.optim.AdamW([dict(params=tail[0].parameters(), lr=3e-6),
                           dict(params=tail[-1].parameters(), lr=1e-5)], weight_decay=0.001)
        for tail in tails
    ]
    updates = 0
    losses = [[], []]
    for batch in batches:
        targets = torch.tensor([y for _, _, y in batch], device=device, dtype=torch.float32)
        for side, (tail, optimizer) in enumerate(zip(tails, optimizers, strict=True)):
            with torch.no_grad():
                features = prefix(torch.stack([row[side] for row in batch]).to(device))
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(tail(features).flatten(), targets)
            loss.backward()
            nn.utils.clip_grad_norm_(tail.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses[side].append(loss.item())
        updates += 1
        if updates % 20 == 0:
            print(f"Training updates per arm: {updates}", flush=True)
    if not updates or all(torch.equal(a, b) for a, b in zip(tails[0].parameters(), tails[1].parameters())):
        raise ValueError("The two training arms did not diverge.")
    return dict(updates_per_arm=updates, mean_bce=[float(np.mean(values)) for values in losses])


@torch.inference_mode()
def score(rows, manifest, root, prefix, tails, device, video, output):
    output.mkdir(exist_ok=True)
    cache = []
    for i, row in enumerate(rows, 1):
        source = manifest[row["id"]]
        path = root / source["path"]
        if digest(path) != source["sha"] or video.starts_for_video(row["frames"], row["fps"]) != (row["span"], row["starts"]):
            raise ValueError(f"Validation input differs: {path}")
        path_out = output / (source["sha"] + ".json")
        if path_out.is_file():
            record = read(path_out)
        else:
            values = [[] for _ in tails]
            cap = cv2.VideoCapture(str(path))
            try:
                for batch in video.normalized_batches(cap, row["starts"], row["span"], device):
                    features = prefix(batch)
                    for scores, tail in zip(values, tails, strict=True):
                        scores.extend(tail(features).sigmoid().flatten().tolist())
            finally:
                cap.release()
            if any(len(scores) != len(row["starts"]) or not np.isfinite(scores).all() for scores in values):
                raise ValueError(f"Invalid score vector: {path}")
            delta = max(abs(a - b) for a, b in zip(row["scores"], values[0], strict=True))
            if delta > 0.001:
                raise ValueError(f"Baseline did not reproduce on {path}: {delta}")
            record = dict(id=row["id"], scores=values, baseline_max_score_delta=delta)
            write(path_out, record)
        cache.append(record)
        if i % 5 == 0 or i == len(rows):
            print(f"Validation videos scored: {i}/{len(rows)}", flush=True)
    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_workspace", type=Path)
    args = parser.parse_args()
    work = args.source_workspace / "work"
    repo = args.source_workspace / "kumulatif-ogrenme"
    data = repo / "ml/veri"
    root = work / "veri/ubi-fights"
    sys.path.insert(0, str(repo / "ml"))
    from esit_yanlis_alarm import measure, select_threshold
    from ilk_egitim import atomic_save, read_clip
    from zaman_olcumu import video

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    cv2.setNumThreads(1)
    checkpoint = repo / "backend/models/ubi_r3d18.pt"
    if digest(checkpoint) != BASE_SHA or not torch.cuda.is_available():
        raise ValueError("Expected the original R3D-18 checkpoint and local CUDA.")
    model, device, threshold = video.load_model(checkpoint, checkpoint.stat().st_mtime_ns)
    if threshold != THRESHOLD:
        raise ValueError(f"Unexpected baseline threshold {threshold}")
    prefix = nn.Sequential(model.stem, model.layer1, model.layer2, model.layer3).eval().requires_grad_(False)
    base = nn.Sequential(model.layer4, model.avgpool, nn.Flatten(1), model.fc).eval().requires_grad_(False)
    tails = [deepcopy(base).requires_grad_(True) for _ in range(2)]
    manifest_path = data / "egitim_ayrimi_v1.jsonl"
    manifest = {r["id"]: r for r in map(json.loads, manifest_path.read_text(encoding="utf-8").splitlines())}
    meta_path = data / "ubi_adaylar.jsonl"
    meta = {r["dosya"]: r for r in map(json.loads, meta_path.read_text(encoding="utf-8").splitlines())}
    excluded = {r["id"] for r in read(data / "zaman_egitimi_kalite_kontrolu.json")["fit_exclusions"]}
    fit_set = [r for r in manifest.values() if r["source"] == "UBI" and r["split"] == "egitim"]
    dev = [r for r in read(work / "ubi_alarm_deneyi/zaman_skorlari.json")["records"] if r["split"] == "dogrulama"]
    dev_ids = {r["id"] for r in manifest.values() if r["source"] == "UBI" and r["split"] == "dogrulama" and r["indoor_fixed"]}
    if len(dev) != 59 or {r["id"] for r in dev} != dev_ids:
        raise ValueError("Expected exactly the archived UBI indoor development cohort.")
    for field in ("sha", "group"):
        if {r[field] for r in fit_set} & {manifest[i][field] for i in dev_ids}:
            raise ValueError(f"Training and development overlap by {field}.")
    run_signature = dict(script=digest(Path(__file__)), base=BASE_SHA, manifest=digest(manifest_path),
                         metadata=digest(meta_path))
    saved = HERE / "aday-katmanlari.pth"
    if saved.is_file():
        trained = torch.load(saved, weights_only=True, map_location="cpu")
        if trained["signature"] != run_signature:
            raise ValueError("Stored model belongs to another protocol.")
        for tail, state in zip(tails, trained["tails"], strict=True):
            tail.load_state_dict(state)
        training = trained["training"]
    else:
        training = fit(tails, prefix, train_rows(fit_set, meta, root, excluded, read_clip), device)
        atomic_save(dict(signature=run_signature, training=training,
                         tails=[t.state_dict() for t in tails]), saved)
    candidate_sha = digest(saved)
    scores = score(dev, manifest, root, prefix, [base, *tails], device, video,
                   HERE / ("skorlar-" + candidate_sha[:16]))
    names = ("base", "A_random", "B_aligned")
    by_arm = {name: [dict(row, scores=record["scores"][side]) for row, record in zip(dev, scores, strict=True)]
              for side, name in enumerate(names)}
    fixed = {name: measure(rows, THRESHOLD) for name, rows in by_arm.items()}
    original = fixed["base"]
    if (original["intervals_with_completed_alarm"], original["positive_videos_with_alarm"],
            original["normal_alarm_seconds"]) != (8, 6, 41.6):
        raise ValueError(f"Baseline alarm metrics did not reproduce: {original}")
    cap = original["false_alarm_seconds_per_hour"]
    matched = {}
    for name in names[1:]:
        rows = by_arm[name]
        cut, _ = select_threshold(rows, cap)
        matched[name] = measure(rows, cut)
    aligned = fixed["B_aligned"]
    event_key = "intervals_with_completed_alarm"
    gates = dict(beats_base=aligned[event_key] > original[event_key],
                 beats_random=aligned[event_key] > fixed["A_random"][event_key],
                 retains_positive_videos=aligned["positive_videos_with_alarm"] == original["positive_videos_with_alarm"],
                 retains_false_alarm_budget=aligned["false_alarm_seconds_per_hour"] <= cap)
    write(HERE / "sonuclar.json", dict(signature=run_signature, candidate_sha=candidate_sha, training=training,
          fixed_threshold=THRESHOLD, fixed=fixed,
          retrospective_matched_load=matched, development_only=True, gates=gates,
          action="independent_confirmation" if all(gates.values()) else "retain_original",
          base_max_score_delta=max(row["baseline_max_score_delta"] for row in scores),
          development_windows=sum(len(row["starts"]) for row in dev)))
    print(json.dumps(dict(fixed=fixed, retrospective_matched_load=matched, gates=gates)), flush=True)


if __name__ == "__main__":
    main()
