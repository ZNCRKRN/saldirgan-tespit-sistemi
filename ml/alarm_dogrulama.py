"""Train and evaluate a second-stage classifier for indoor fixed-camera alarms."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torchvision.models.video import R3D_18_Weights, r3d_18

from ilk_egitim import matches, read_clip


def indoor_rows(manifest):
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf8").splitlines()]
    rows = [r for r in rows if r["source"] == "UBI" and r["indoor_fixed"]]
    train = [r for r in rows if r["split"] == "egitim"]
    val = [r for r in rows if r["split"] == "dogrulama"]
    for field in ("sha", "group", "id"):
        if {r[field] for r in train} & {r[field] for r in val}:
            raise ValueError(f"Training/validation overlap in {field}")
    return train, val


def training_starts(row, n, span):
    # Use real-time, full-length clips. Pick at most four across distinct ranges.
    ranges = row["intervals"] if row["label"] else [(0, n)]
    ranges = [(a, b) for a, b in ranges if b - a >= span]
    if not ranges:
        return []
    rng = np.random.default_rng(int(row["sha"][:16], 16))
    order = rng.permutation(len(ranges))
    starts = set()
    for j in range(4):
        a, b = ranges[order[j % len(order)]]
        # Spread samples across the duration for videos with a single interval.
        if len(order) == 1:
            boundaries = np.linspace(a, b-span+1, 5).astype(int)
            start, stop = boundaries[j:j+2]
            starts.add(min(b-span, int(rng.integers(start, max(start+1, stop)))))
        else:
            starts.add(int(rng.integers(a, b-span+1)))
    return sorted(starts)


def extract(root, row, backbone, device, starts=None):
    path = root / row["path"]
    if not matches(path, row["sha"]):
        raise ValueError(f"Video hash mismatch: {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if n < 1 or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid video: {path}")
        span = min(n, max(1, round(fps * 1.6)))
        starts = training_starts(row, n, span) if starts is None else starts
        features = []
        with torch.inference_mode():
            for i in range(0, len(starts), 6):
                clips = [read_clip(cap, s, s+span, False) for s in starts[i:i+6]]
                features.extend(backbone(torch.stack(clips).to(device)).cpu().numpy())
        return np.asarray(features), starts, span
    finally:
        cap.release()


def train_head(rows, root, backbone, device):
    features, labels, weights = [], [], []
    used = [0, 0]
    for index, row in enumerate(rows):
        vec, starts, _ = extract(root, row, backbone, device)
        if len(starts):
            label = row["label"]
            used[label] += 1
            features.extend(vec)
            labels.extend([label] * len(vec))
            weights.extend([1 / len(vec)] * len(vec))
        if (index+1) % 50 == 0:
            print("Training videos", index+1, "/", len(rows), flush=True)
    labels = np.asarray(labels)
    weights = np.asarray(weights) / np.asarray(used)[labels]
    weights *= len(weights) / weights.sum()
    scaler = StandardScaler().fit(features, sample_weight=weights)
    head = LogisticRegression(C=0.1, max_iter=1500, random_state=2209)
    head.fit(scaler.transform(features), labels, sample_weight=weights)
    coef = head.coef_[0] / scaler.scale_
    bias = head.intercept_[0] - coef @ scaler.mean_
    return dict(coef=coef, bias=bias, used=used, clips=np.bincount(labels).tolist())


def load_candidates(path, val):
    # Empty lists represent videos with no first-stage alarm.
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    candidates = {}
    for r in rows:
        if "windows" in r:
            starts = [w["start"] for w in r["windows"] if w["score"] >= 0.82]
        else:
            if r["threshold"] != 0.82:
                raise ValueError("Unexpected first-stage threshold")
            starts = r["alarm_starts"]
        if starts != sorted(set(starts)) or any(not isinstance(s, int) or s < 0 for s in starts):
            raise ValueError(f"Invalid window starts: {r['id']}")
        candidates[r["id"]] = starts
    if len(rows) != len(candidates) or set(candidates) != {r["id"] for r in val}:
        raise ValueError("Score file must cover exactly the fixed validation split")
    return candidates


def evaluate(rows, root, candidates, backbone, device, head):
    videos = []
    for row in rows:
        starts = candidates[row["id"]]
        windows = []
        if starts:
            vec, _, span = extract(root, row, backbone, device, starts)
            logits = vec @ head["coef"] + head["bias"]
            for start, logit in zip(starts, logits):
                frames = np.rint(np.linspace(start, start+span-1, 16)).astype(int)
                intervals = row.get("intervals", [])
                event_frames = sum(any(a <= t < b for a, b in intervals) for t in frames)
                windows.append(dict(start=start, frames=int(event_frames),
                                    probability=float(1 / (1 + np.exp(-np.clip(logit, -60, 60))))))
        videos.append(dict(id=row["id"], label=row["label"], windows=windows))
    summary = {}
    for mode in ("first_stage", "verified"):
        tp = fp = event = accepted = 0
        for video in videos:
            alarms = [w for w in video["windows"] if mode == "first_stage" or w["probability"] >= 0.5]
            accepted += len(alarms)
            if alarms:
                tp += video["label"]
                fp += 1 - video["label"]
                event += any(w["frames"] >= 8 for w in alarms)
        summary[mode] = dict(tp=tp, fp=fp, event_hits=event, alarm_windows=accepted)
    return dict(summary=summary, videos=videos)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ubi_root", type=Path)
    parser.add_argument("scores", type=Path, help="Kaggle pencere_puanlari.jsonl")
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).parent/"veri/egitim_ayrimi_v1.jsonl")
    args = parser.parse_args()
    train, val = indoor_rows(args.manifest)
    candidates = load_candidates(args.scores, val)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
    net.fc = torch.nn.Identity()
    net.to(device).eval()
    head = train_head(train, args.ubi_root, net, device)
    args.output.mkdir(parents=True, exist_ok=True)
    head_file = args.output/"alarm_head.npz"
    np.savez(head_file, coef=head["coef"], bias=head["bias"])
    report = evaluate(val, args.ubi_root, candidates, net, device, head)
    report.update(train_videos=head["used"], train_clips=head["clips"],
                  manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    (args.output/"validation.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps({k:v for k,v in report.items() if k != "videos"}), flush=True)


if __name__ == "__main__":
    main()
