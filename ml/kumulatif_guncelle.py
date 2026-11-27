"""One supervised incremental update with replay and a frozen R3D-18 backbone."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import cv2
import torch
from torch import nn
from torchvision.models.video import r3d_18

from ilk_egitim import Videos, atomic_save, matches, metrics, read_clip


def replay_sample(rows):
    strata = defaultdict(list)
    for r in rows:
        if r["split"] == "egitim":
            strata[r["source"], r["label"]].append(r)
    rng = random.Random(2209)
    return [r for key in sorted(strata)
            for r in rng.sample(strata[key], min(24, len(strata[key])))]


def extract(rows, roots, work, net, device, train=False):
    features = []
    for index, row in enumerate(rows):
        path = roots.get(row["source"], work) / row["path"]
        if not path.is_file() or not matches(path, row["sha"]):
            raise ValueError(f"Video bulunamadı veya içeriği değişmiş: {path}")
        data = Videos([dict(row, local=str(path))], False)
        clips, _ = data[0]
        # Keep an annotated positive example for UBI replay alongside the blind scan.
        if train and row.get("intervals") and row["label"]:
            tagged, _ = Videos(data.rows, True, seed=index+2209)[0]
            clips = torch.cat((clips, tagged))
        with torch.no_grad():
            features.append(torch.cat([net(x.to(device)).cpu() for x in clips.split(6)]))
        if (index+1) % 100 == 0:
            print("Özellik çıkarımı", index+1, "/", len(rows), flush=True)
    return features


def train_head(head, features, rows):
    # Each video has one vote. Max pooling matches the original video-level target.
    # Replay logits anchor the update to the previously deployed classification head.
    base = [head(f).detach().flatten() for f in features]
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0003, weight_decay=0)
    labels = torch.tensor([r["label"] for r in rows], dtype=torch.float32)
    replay = [i for i, r in enumerate(rows) if r["split"] == "egitim"]
    new = [i for i, r in enumerate(rows) if r["split"] == "guncelleme_provasi"]
    for _ in range(60):
        scores = [head(f).flatten() for f in features]
        video = torch.stack([s.max() for s in scores])
        bce = nn.functional.binary_cross_entropy_with_logits
        drift = torch.stack([(scores[i] - base[i]).square().mean() for i in replay]).mean()
        loss = 0.5*bce(video[new], labels[new]) + 0.5*bce(video[replay], labels[replay]) + 0.1*drift
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def hard_features(path, rows, roots, work, net, device, threshold):
    report = json.loads(path.read_text(encoding="utf8"))
    if report["split"] != "egitim" or report["threshold"] != threshold:
        raise ValueError("Mining split or threshold does not match the base model.")
    allowed = {r["id"]: r for r in rows if r["split"] == "egitim"}
    reserved = [r for r in rows if r["split"] != "egitim"]
    reserved_groups = {r["group"] for r in reserved}
    reserved_hashes = {r["sha"] for r in reserved}
    vectors, labels, ids = [], [], []
    for clip in report["candidates"]:
        row = allowed[clip["id"]]
        if row["group"] in reserved_groups or row["sha"] in reserved_hashes:
            raise ValueError(f"Training example overlaps a reserved split: {row['id']}")
        video = roots.get(row["source"], work) / row["path"]
        if any(row[k] != clip[k] for k in ("label", "sha", "group")) or not matches(video, row["sha"]):
            raise ValueError(f"Mining record does not match video: {row['id']}")
        cap = cv2.VideoCapture(str(video))
        try:
            start, end = clip["start_frame"], clip["end_frame_exclusive"]
            if not 0 <= start < end <= int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
                raise ValueError(f"Invalid frame range: {row['id']}")
            if row.get("intervals") and not any(a <= start < end <= b for a, b in row["intervals"]):
                raise ValueError(f"Positive clip outside annotation: {row['id']}")
            with torch.no_grad():
                tensor = read_clip(cap, start, end, False)
                vectors.append(net(tensor.unsqueeze(0).to(device)).cpu()[0])
        finally:
            cap.release()
        labels.append(row["label"])
        ids.append(row["id"])
    if len(ids) != len(set(ids)) or set(labels) != {0, 1}:
        raise ValueError("Expected unique labelled training videos from both classes.")
    return torch.stack(vectors), torch.tensor(labels, dtype=torch.float32), ids


def train_targeted(head, features, rows, hard, threshold):
    """Correct training mistakes near the alarm boundary and preserve replay logits."""
    vectors, hard_labels, _ = hard
    all_windows = torch.cat(features)
    with torch.no_grad():
        teacher = head(all_windows).flatten()
    boundary = torch.logit(torch.tensor(threshold))
    lengths = [len(f) for f in features]
    labels = torch.tensor([r["label"] for r in rows], dtype=torch.float32)
    new = [i for i, r in enumerate(rows) if r["split"] == "guncelleme_provasi"]
    replay = [i for i, r in enumerate(rows) if r["split"] == "egitim"]
    # Near-threshold decisions are most likely to flip during an update.
    anchor_weights = 1 + 3 * torch.exp(-torch.abs(teacher - boundary))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.00015, weight_decay=0)
    bce = nn.functional.binary_cross_entropy_with_logits
    for _ in range(60):
        scores = head(all_windows).flatten()
        video = torch.stack([part.max() for part in scores.split(lengths)])
        hard_logits = head(vectors).flatten() - boundary
        loss = (0.25 * bce(video[new] - boundary, labels[new])
                + 0.25 * bce(video[replay] - boundary, labels[replay])
                + 0.25 * bce(hard_logits, hard_labels)
                + (anchor_weights * (scores - teacher).square()).mean())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def hard_case_summary(original, updated, hard, threshold):
    vectors, labels, ids = hard
    before = original(vectors).sigmoid().flatten().tolist()
    after = updated(vectors).sigmoid().flatten().tolist()
    return [dict(id=ident, label=int(label), before_score=old, after_score=new,
                 before_correct=(old >= threshold) == bool(label),
                 after_correct=(new >= threshold) == bool(label))
            for ident, label, old, new in zip(ids, labels.tolist(), before, after)]


@torch.no_grad()
def train_residual(head, features, rows, hard, threshold):
    """Fit a regularized logit correction on the training split, then fold it into fc."""
    vectors, hard_labels, _ = hard
    replay = [f for f, r in zip(features, rows) if r["split"] == "egitim"]
    anchors = torch.cat(replay)
    mean = anchors.double().mean(0)
    scale = anchors.double().std(0).clamp_min(0.1)
    boundary = torch.logit(torch.tensor(threshold))

    def target_delta(inputs, labels):
        logits = head(inputs).flatten()
        direction = 2 * labels - 1
        return direction * torch.relu(0.5 - direction * (logits - boundary))

    # Preserve prior logits at all replay windows. For video-labelled examples,
    # apply supervision at the window responsible for the original video verdict.
    video_features = torch.stack([f[head(f).flatten().argmax()] for f in features])
    video_labels = torch.tensor([r["label"] for r in rows], dtype=torch.float32)
    anchor_weights = torch.cat([torch.full((len(f),), 1 / (len(replay) * len(f))) for f in replay])
    examples = torch.cat([anchors, video_features, vectors])
    targets = torch.cat([torch.zeros(len(anchors)), target_delta(video_features, video_labels),
                         target_delta(vectors, hard_labels)]).double()
    weights = torch.cat([anchor_weights, torch.full((len(rows),), 1 / len(rows)),
                         torch.full((len(vectors),), 1 / len(vectors))]).double()
    normalized = (examples.double() - mean) / scale
    design = torch.cat([normalized, torch.ones((len(examples), 1), dtype=torch.float64)], dim=1)
    weighted = design.T * weights
    # Unit ridge penalty fixed before evaluation. No external-camera labels are used.
    delta = torch.linalg.solve(weighted @ design + torch.eye(design.shape[1], dtype=torch.float64),
                               weighted @ targets)
    weight_delta = delta[:-1] / scale
    head.weight.add_(weight_delta.float())
    head.bias.add_((delta[-1] - weight_delta @ mean).float())


def evaluate(rows, features, heads, threshold):
    report = {}
    with torch.no_grad():
        for name, head in heads.items():
            pred = [dict(id=r["id"], source=r["source"], label=r["label"],
                         score=head(x).sigmoid().max().item()) for r, x in zip(rows, features)]
            report[name] = dict(overall=metrics(pred, threshold), predictions=pred,
                                by_source={s:metrics([p for p in pred if p["source"] == s], threshold)
                                           for s in sorted({r["source"] for r in rows})})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "work", "ubi_root", "rlvs_root", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--hard-examples", type=Path, help="Training-only output from egitim_hatalari.py")
    parser.add_argument("--residual", action="store_true", help="Fit a closed-form correction on the hard examples")
    args = parser.parse_args()
    if args.residual and args.hard_examples is None:
        parser.error("--residual requires --hard-examples")
    manifest = Path(__file__).parent / "veri/egitim_ayrimi_v1.jsonl"
    rows = list(map(json.loads, manifest.read_text(encoding="utf8").splitlines()))
    new = [r for r in rows if r["split"] == "guncelleme_provasi"]
    replay = replay_sample(rows)
    fit = new + replay
    val = [r for r in rows if r["split"] == "dogrulama"]
    history = [r for r in rows if r["split"] == "gecmis_karsilastirma"]
    reserved = val + history + [r for r in rows if r["split"] == "son_test"]
    for field in ("group", "sha"):
        assert not {r[field] for r in fit} & {r[field] for r in reserved}
        assert not {r[field] for r in new} & {r[field] for r in rows if r["split"] == "egitim"}
    assert len(new) == 63 and len(val) == 413 and len(history) == 227
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved["split_id"] != "87b7456c0ed323732621685284b9f8fd8abbcbf92d320e820668e6db8421a1a3" or saved["epoch"] != 4 or saved.get("update"):
        raise ValueError("Bu deney ilk eğitimde seçilen dördüncü turdan başlamalı.")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(2209)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = r3d_18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 1)
    net.load_state_dict(saved["model"])
    original = net.fc.eval()
    candidate = nn.Linear(original.in_features, 1)
    candidate.load_state_dict(original.state_dict())
    net.fc = nn.Identity()
    net.to(device).eval()
    roots = {"UBI":args.ubi_root, "RLVS":args.rlvs_root}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    print("Güncelleme", len(new), "tekrar", len(replay), "cihaz", device, flush=True)
    features = extract(fit, roots, args.work, net, device, train=True)
    hard_ids = []
    if args.hard_examples:
        hard = hard_features(args.hard_examples, rows, roots, args.work, net, device, saved["threshold"])
        hard_ids = hard[2]
        update = train_residual if args.residual else train_targeted
        update(candidate, features, fit, hard, saved["threshold"])
        review = hard_case_summary(original, candidate, hard, saved["threshold"])
        (out/"egitim_kesitleri.json").write_text(json.dumps(review, indent=2), encoding="utf8")
        print("Zor eğitim kesitleri", len(hard_ids), flush=True)
    else:
        train_head(candidate, features, fit)
    state = dict(saved["model"])
    state.update({"fc."+k:v for k,v in candidate.state_dict().items()})
    atomic_save(dict(model=state, threshold=saved["threshold"], split_id=saved["split_id"],
                     epoch=saved["epoch"], update=1, update_ids=[r["id"] for r in new],
                     replay_ids=[r["id"] for r in replay], hard_ids=hard_ids), out/"aday.pt")
    for name, group in (("dogrulama", val), ("gecmis", history)):
        features = extract(group, roots, args.work, net, device)
        result = evaluate(group, features, {"once":original, "sonra":candidate}, saved["threshold"])
        (out/(name+".json")).write_text(json.dumps(result, indent=2), encoding="utf8")
        print(name, {k:v["overall"] for k,v in result.items()}, flush=True)


if __name__ == "__main__":
    main()
