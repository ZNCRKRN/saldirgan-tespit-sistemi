"""Train the R3D-18 classifier on hard windows from the previous development clips."""

import argparse
import json
from pathlib import Path
import random
import tempfile

import cv2
import torch
from torch.nn import functional as F

from karsilastir import WEIGHTS, load_reference
from kaynak import HERE, SEED, digest, recording_id, write_json


HISTORY = HERE.parent
RWF = HISTORY / "bagimsiz-100-kamera"
ARCHIVE = HISTORY / "ortak-100-alarm"
TRAIN_STEPS = 64
LEARNING_RATE = .0007


def load(path):
    return json.loads(path.read_bytes())


def sources(ubi):
    short = load(RWF / "kapanis-100-manifest.json")["records"]
    long = load(ARCHIVE / "alarm-100-manifest.json")["records"]
    normal = load(RWF / "ucf-normal-alarm-sonuclari.json")["rows"]
    fix = load(ARCHIVE / "alarm-100-etiket-denetimi-F192.json")["f192_corrected_sample"]
    rows = {("rwf_100", row["id"]): row for row in short}
    for row in long:
        if row["id"] == fix["id"]:
            row = dict(row, frames=fix["corrected_test_frames"], events=fix["corrected_event_bounds"])
        rows[("archive_100", row["id"])] = row
    rows.update({("ucf_70_normal", row["id"]): dict(row, label=0, root="ucf_recent") for row in normal})
    roots = {"rwf": HISTORY.parent / "ortam-testi", "ubi_archive": ubi,
             "project_ucf": HISTORY / "ucf-fighting", "ucf_recent": RWF / "videolar"}
    return rows, roots


def trusted_positive(when, events):
    return any(min(when, end) - max(when - 1.6, start) >= .96 for start, end in events)


def windows(trace, row):
    positive = row["label"]
    choices = [(stamp, score) for stamp, score in trace["window_scores"]
               if not positive or trusted_positive(stamp, row["events"])]
    if not choices:
        return []
    severity = (lambda pair: pair[1]) if positive else (lambda pair: -pair[1])
    ranked = sorted(choices, key=severity)
    hard = [ranked[0]]
    hard.extend([entry for entry in ranked[1:] if abs(entry[0] - ranked[0][0]) >= .70][:1])
    guard = ranked[-1]
    if guard not in hard:
        hard.append(guard)
    return hard


def samples(ubi, benchmark):
    rows, roots = sources(ubi)
    traces = load(RWF / "r3d-pencere-sonuclari.json")["records"]
    test_hashes = {row["sha256"] for row in benchmark["records"]}
    test_groups = {row.get("source_group") for row in benchmark["records"] if row.get("source_group")}
    test_ids = {recording_id(row["id"]) for row in benchmark["records"]} - {None}
    positive, negative, seen = [], [], set()
    for trace in traces:
        row = rows.get((trace["cohort"], trace["id"]))
        if row is None or row["sha256"] in seen:
            continue
        if (row["sha256"] in test_hashes or row.get("source_group") in test_groups
                or recording_id(row["id"]) in test_ids):
            raise ValueError(f"Fresh evaluation source overlaps training: {row['id']}")
        if not (roots[row["root"]] / row["path"]).is_file():
            continue
        assert row["sha256"] == trace["source_sha256"] and row["events"] == trace["events_s"]
        selection = windows(trace, row)
        if selection:
            entry = dict(row, selected=selection, cohort=trace["cohort"])
            (positive if row["label"] else negative).append(entry)
            seen.add(row["sha256"])
    negative.sort(key=lambda row: (-row["selected"][0][1], row["id"]))
    hard = negative[:42]
    guard = random.Random(SEED).sample(negative[42:], min(20, len(negative[42:])))
    if min(len(positive), len(hard)) < 15:
        raise ValueError("Too few independently reviewed development videos for a comparison.")
    return positive + hard + guard, roots


def gather(base, sources_to_read):
    features, targets, anchors, groups = [], [], [], []
    for index, row in enumerate(sources_to_read, 1):
        scorer = base.IndoorLiveScorer(WEIGHTS / "ubi_r3d18.pt")
        selected = dict(row["selected"])
        vector = None

        def capture(_module, arguments):
            nonlocal vector
            vector = arguments[0].detach().flatten().cpu()

        hook = scorer.net.fc.register_forward_pre_hook(capture)
        try:
            for _, stamp, frame in base.frames(row):
                if stamp not in selected:
                    scorer.update(frame, stamp)
                    continue
                vector = None
                output = scorer.update(frame, stamp)
                if vector is None or abs(output.scene_threat - selected[stamp]) > .003:
                    raise ValueError(f"The reference training score changed: {row['id']} at {stamp}")
                features.append(vector)
                targets.append(row["label"])
                anchors.append(output.scene_threat)
                groups.append(1 / len(row["selected"]))
                del selected[stamp]
                if not selected:
                    break
        finally:
            hook.remove()
        if selected:
            raise ValueError(f"Missing development window in {row['id']}")
        if index % 15 == 0 or index == len(sources_to_read):
            print(f"Extracted windows for {index}/{len(sources_to_read)} development videos", flush=True)
    return torch.stack(features), torch.tensor(targets, dtype=torch.float32), torch.tensor(anchors), torch.tensor(groups)


def fit(base, tensors, checkpoint):
    features, labels, anchors, weights = tensors
    scorer = base.IndoorLiveScorer(checkpoint)
    head = torch.nn.Linear(features.shape[1], 1)
    head.load_state_dict(scorer.net.fc.state_dict())
    for label in (0, 1):
        mask = labels == label
        weights[mask] /= 2 * weights[mask].sum()
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=.01)
    with torch.no_grad():
        before = F.binary_cross_entropy_with_logits(head(features).flatten(), labels, weight=weights, reduction="sum").item()
    teacher = .75 * labels + .25 * anchors
    for _ in range(TRAIN_STEPS):
        optimizer.zero_grad(set_to_none=True)
        logits = head(features).flatten()
        loss = F.binary_cross_entropy_with_logits(logits, teacher, weight=weights, reduction="sum")
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        after = F.binary_cross_entropy_with_logits(head(features).flatten(), labels, weight=weights, reduction="sum").item()
    output = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for key, value in head.state_dict().items():
        output["model"][f"fc.{key}"] = value
    candidate = HERE / "r3d18-hedefli-head.pt"
    pending = candidate.with_suffix(".tmp")
    torch.save(dict(model=output["model"], threshold=output["threshold"]), pending)
    pending.replace(candidate)
    return candidate, before, after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ubi", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    cv2.setNumThreads(1)
    manifest_path = HERE / "test-manifest.json"
    chosen, roots = samples(args.ubi, load(manifest_path))
    path = WEIGHTS / "ubi_r3d18.pt"
    with tempfile.TemporaryDirectory(prefix="r3d-trained-reference-") as folder:
        base = load_reference(Path(folder))
        if digest(path) != base.EXPECTED[path.name]:
            raise ValueError("The original R3D-18 checkpoint changed.")
        base.SOURCES.update(roots)
        tensors = gather(base, chosen)
        model, before, after = fit(base, tensors, path)
    write_json(HERE / "egitim-kaydi.json", dict(checkpoint=model.name, sha256=digest(model),
                                               reference_sha256=digest(path), test_manifest_sha256=digest(manifest_path),
                                               positive_videos=sum(row["label"] for row in chosen),
                                               normal_videos=sum(not row["label"] for row in chosen),
                                               windows=len(tensors[0]), seed=SEED, steps=TRAIN_STEPS,
                                               learning_rate=LEARNING_RATE, weighted_bce_before=before,
                                               weighted_bce_after=after, records=chosen))
    print(f"Fitted {model.name} on {len(tensors[0])} windows: {before:.4f} -> {after:.4f}", flush=True)


if __name__ == "__main__":
    main()
