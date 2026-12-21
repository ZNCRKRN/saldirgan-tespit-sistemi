"""Score locked R3D-18 models on source-disjoint RWF/UCA environment clips."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from r3d_baslangic_egitimi import BASE_CUT, CHECKPOINT, HERE, read, scorecard, sha
from r3d_baslangic_son_blok import open_video, write_json


MANIFESTS = [HERE.parent / "ortam-testi/ortam-manifest.json",
             HERE.parent / "ortam-testi/ek-ortamlar/yeme_icme_servis-manifest.json"]


def inventory(repo, training):
    split = repo / "ml/veri/egitim_ayrimi_v1.jsonl"
    historical = [json.loads(line) for line in split.read_bytes().splitlines()]
    reserved = {r["sha"] for r in historical}
    reserved.update(r["sha"] for r in training["audited_sources"])
    reserved.update(r["sha"] for r in read(HERE / "baslangic-verisi-manifest.json")["records"])
    recent = [r for suite in ("ubi", "external") for r in training[suite]["reviewed_window_labels"]["records"]]
    reserved.update(r["sha"] for r in recent)
    recent_names = {Path(r["id"]).name for r in recent}
    groups, identifiers = set(), set()
    rows = []
    for manifest in MANIFESTS:
        for item in read(manifest)["records"]:
            if item["source"] not in {"RWF-2000", "UCA"}:
                continue
            if item["source_split"] not in {"publisher_validation", "publisher_train_external_to_r3d18", "external_to_r3d18"}:
                raise ValueError("Unexpected source partition.")
            hashes = {item["sha256"], item["source_sha256"]}
            if (hashes & (reserved | identifiers) or item["source_group"] in groups
                    or item["source_video"] in recent_names):
                raise ValueError(f"Evaluation source overlap: {item['id']}")
            groups.add(item["source_group"])
            identifiers.update(hashes)
            rows.append((manifest.parent / item["path"], item))
    if len(rows) != 132:
        raise ValueError("The external inventory changed.")
    return rows


@torch.inference_mode()
def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    repo = parser.parse_args().repo.resolve()
    sys.path.insert(0, str(repo / "ml"))
    from zor_kesit_egitimi import setup, video

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model_path = repo / "backend/models/ubi_r3d18.pt"
    reviewed_path = HERE / "denetimli-etiket-aday-katmani.pth"
    training = read(HERE / "denetimli-etiket-deneyi-sonuclari.json")
    if sha(model_path) != CHECKPOINT or training["head_sha256"] != sha(reviewed_path):
        raise ValueError("R3D-18 weights have changed.")
    reviewed = torch.load(reviewed_path, map_location="cpu", weights_only=True)
    if reviewed["base_sha256"] != CHECKPOINT or reviewed["threshold"] != BASE_CUT:
        raise ValueError("Unexpected reviewed head.")
    inputs = inventory(repo, training)
    features, original, device = setup(model_path)
    coef, bias = reviewed["fc.weight"].to(device), reviewed["fc.bias"].to(device)
    scored = []
    for i, (path, item) in enumerate(inputs, 1):
        if sha(path) != item["sha256"]:
            raise ValueError(f"External clip changed: {path}")
        capture = open_video(path)
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            n = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if n != item["decoded_frames"] or abs(fps - item["fps"]) > 0.001:
                raise ValueError(f"Source time base changed: {path}")
            span, step = round(1.6 * fps), max(1, round(0.8 * fps))
            starts = list(range(0, n - span + 1, step))
            if not starts:
                raise ValueError(f"No causal window: {path}")
            embedding = torch.cat([features(x) for x in video.normalized_batches(capture, starts, span, device)])
        finally:
            capture.release()
        base = original(embedding).flatten().double().sigmoid().cpu().numpy()
        candidate = F.linear(embedding, coef, bias).flatten().double().sigmoid().cpu().numpy()
        if not np.isfinite([base, candidate]).all() or len(base) != len(starts):
            raise ValueError(f"Invalid scores: {path}")
        row = dict(id=item["id"], group=item["source_group"], source=item["source"], source_sha=item["source_sha256"],
                   sha=item["sha256"], environment=item["environment"], label=item["label"], duration=n/fps,
                   events=item["events_s"], times=[(s + span)/fps for s in starts])
        scored.append((row, base, candidate))
        if i % 30 == 0:
            print(f"Scored {i}/{len(inputs)}", flush=True)
    # Untimed positive clips participate only in video-level classification.
    timed = [r for r in scored if not r[0]["label"] or r[0]["events"]]
    temporal = scorecard(timed, BASE_CUT)["summary"]
    clip_level = {}
    for index, key in enumerate(("base", "candidate"), 1):
        confusion = dict(tp=0, fn=0, tn=0, fp=0)
        for item in scored:
            positive = bool(item[index].max() >= BASE_CUT)
            decision = ("tp" if positive else "fn") if item[0]["label"] else ("fp" if positive else "tn")
            confusion[decision] += 1
        clip_level[key] = dict(confusion, correct=confusion["tp"] + confusion["tn"], n=len(scored))
    records = [dict(r, base_scores=b.tolist(), candidate_scores=c.tolist()) for r, b, c in scored]
    write_json(HERE / "denetimli_dis_kontrol_sonuclari.json", {
        "scope": "Locked corrected head and baseline; all RWF/UCA clips in the two previously examined environment manifests. "
                 "These curated excerpts are development evidence. UCA timing covers reviewed event subintervals in the excerpts. "
                 "RWF supplies video classes only. Score time excludes hardware and transport latency.",
        "base_sha256": CHECKPOINT, "head_sha256": sha(reviewed_path), "threshold": BASE_CUT,
        "manifest_sha256": {p.name: sha(p) for p in MANIFESTS}, "temporal": temporal,
        "clip_level": clip_level, "records": records,
    })
    print(json.dumps(dict(temporal=temporal, clip_level=clip_level), indent=2), flush=True)


if __name__ == "__main__":
    run()
