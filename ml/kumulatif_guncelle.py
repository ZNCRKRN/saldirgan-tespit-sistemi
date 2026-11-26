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

from ilk_egitim import Videos, atomic_save, matches, metrics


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
    args = parser.parse_args()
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
    print("Güncelleme", len(new), "tekrar", len(replay), "cihaz", device, flush=True)
    features = extract(fit, roots, args.work, net, device, train=True)
    train_head(candidate, features, fit)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    state = dict(saved["model"])
    state.update({"fc."+k:v for k,v in candidate.state_dict().items()})
    atomic_save(dict(model=state, threshold=saved["threshold"], split_id=saved["split_id"],
                     epoch=saved["epoch"], update=1, update_ids=[r["id"] for r in new],
                     replay_ids=[r["id"] for r in replay]), out/"aday.pt")
    for name, group in (("dogrulama", val), ("gecmis", history)):
        features = extract(group, roots, args.work, net, device)
        result = evaluate(group, features, {"once":original, "sonra":candidate}, saved["threshold"])
        (out/(name+".json")).write_text(json.dumps(result, indent=2), encoding="utf8")
        print(name, {k:v["overall"] for k,v in result.items()}, flush=True)


if __name__ == "__main__":
    main()
