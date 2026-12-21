"""Verify an audited clip-label correction with a paired R3D-18 head experiment."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from baslangic_verisi_hazirla import excluded, protected
from r3d_baslangic_egitimi import (
    CHECKPOINT, HERE, cached_ubi, collect_fit, external_rows, extend_fit, fit_head, predictions, read, scorecard, sha,
)
from r3d_baslangic_son_blok import open_video, suite_checks, write_json


AUDIT_PATH = HERE / "egitim-kesiti-etiket-denetimi.json"
CONTROL_PATH = HERE / "r3d-baslangic-cok-kamera-egitimi-sonuclari.json"
LOCAL_PATH = HERE / "baslangic-verisi-manifest.json"


@torch.inference_mode()
def audited_examples(audited, all_rows, project, rlvs, net, device, read_clip):
    catalogue = {r["id"]: r for r in all_rows}
    reserved = {r["group"] for r in all_rows if r["split"] != "egitim"}
    hashes, names = protected()
    features, groups, labels, sources = [], [], [], []
    for item in audited:
        if item["review_label"] == "unclear" or item["regulated_combat_sport"]:
            continue
        if item["review_label"] not in {"visible", "absent"}:
            raise ValueError(f"Unexpected review label: {item['id']}")
        row = catalogue[item["video_id"]]
        if (row["split"] != "egitim" or not row["label"] or row.get("intervals")
                or row["source"] != item["source"] or row["sha"] != item["source_sha256"]
                or row["group"] != item["source_group"] or row["group"] in reserved
                or excluded(row, hashes, names)):
            raise ValueError(f"Invalid or held-out review source: {item['id']}")
        path = (rlvs if row["source"] == "RLVS" else project / "work") / row["path"]
        if sha(path) != row["sha"]:
            raise ValueError(f"Reviewed source changed: {item['id']}")
        cap = open_video(path)
        try:
            start, end = item["start_frame"], item["end_frame_exclusive"]
            if (cap.get(cv2.CAP_PROP_FPS) != item["source_fps"]
                    or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != item["source_frame_count"]
                    or np.linspace(start, end - 1, 16).round().astype(int).tolist() != item["sample_frames"]):
                raise ValueError(f"Reviewed window changed: {item['id']}")
            clip = read_clip(cap, start, end, item["flipped"], sequential=True)
            features.append(net(clip.unsqueeze(0).to(device)).cpu().numpy()[0])
        finally:
            cap.release()
        groups.append(row["group"])
        labels.append(int(item["review_label"] == "visible"))
        sources.append(dict(id=row["id"], group=row["group"], sha=row["sha"], audit_id=item["id"],
                            start_frame=start, end_frame_exclusive=end, corrected_label=labels[-1]))
    if len({r["sha"] for r in sources}) != len(sources) or set(labels) != {0, 1}:
        raise ValueError("Reviewed windows must be distinct and contain both classes.")
    return np.stack(features), groups, np.asarray(labels), sources


def check_reference(card, reference):
    for current, old in zip(card["records"], reference["records"], strict=True):
        if any(current[k] != old[k] for k in ("id", "sha", "events", "times")):
            raise ValueError(f"The benchmark recordings or event grid differ: {current['id']}")
        if current["rules"]["base"] != old["rules"]["base"]:
            raise ValueError(f"The existing model result changed: {current['id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("rlvs", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    project = repo.parent
    sys.path.insert(0, str(repo / "ml"))
    from ilk_egitim import atomic_save, read_clip
    from kare_etiketli_zaman import roles, training_grid
    from zor_kesit_egitimi import setup, video

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    review, control, local = (read(path) for path in (AUDIT_PATH, CONTROL_PATH, LOCAL_PATH))
    data = repo / "ml/veri"
    split_path = data / "egitim_ayrimi_v1.jsonl"
    checkpoint = repo / "backend/models/ubi_r3d18.pt"
    if (sha(split_path) != review["split_sha256"] or sha(checkpoint) != CHECKPOINT
            or control["weights_sha256"] != CHECKPOINT
            or sha(LOCAL_PATH) != control["training"]["additional_manifest_sha256"]
            or local["records"] != control["training"]["additional_sources"]):
        raise ValueError("Original audit data or the fixed replay control changed.")
    all_rows = [json.loads(line) for line in split_path.read_bytes().splitlines()]
    selected = roles([r for r in all_rows if r["source"] == "UBI" and r["indoor_fixed"]])
    exclusions = {r["id"] for r in read(data / "zaman_egitimi_kalite_kontrolu.json")["fit_exclusions"]}
    fit = [r for r in selected["fit"] if r["id"] not in exclusions]
    held = {r["group"] for key in ("calibration", "validation") for r in selected[key]}
    cache = project / "work/ubi_alarm_deneyi/kare_etiketli" / f"occupancy-v1-{CHECKPOINT}"
    net, head, device = setup(checkpoint)
    original = head.cpu()
    replay = collect_fit(fit, project / "work/veri/ubi-fights", cache, held,
                         (training_grid, read_clip, video, net, device))
    if json.loads(json.dumps(replay[4])) != control["training"]["sources"]:
        raise ValueError("Original shared training windows changed.")
    x, y, group, pairs, _, _ = extend_fit(replay, local["records"], project, net, device, read_clip)
    extra, extra_groups, corrected_labels, sources = audited_examples(
        review["records"], all_rows, project, args.rlvs.resolve(), net, device, read_clip,
    )
    if set(extra_groups) & (set(group) | held):
        raise ValueError("An audited clip overlaps the replay or UBI holdout groups.")
    x = np.concatenate((x, extra))
    group += extra_groups
    targets = {"original_window_labels": np.ones_like(corrected_labels), "reviewed_window_labels": corrected_labels}
    heads = {name: fit_head(x, np.r_[y, labels], group, pairs, original) for name, labels in targets.items()}
    strength, cutoff = (control["selected"][key] for key in ("strength", "threshold"))
    print(f"Both heads fitted on {len(x)} windows, including {len(sources)} paired audit examples.", flush=True)
    suites = {
        "ubi": list(cached_ubi(selected["validation"], "validation", project, video, cache)),
        "external": list(external_rows(video, net, device)),
    }
    results, checks = {}, {}
    for suite, rows in suites.items():
        cards = {name: scorecard(predictions(rows, original, coef, bias, strength), cutoff)
                 for name, (coef, bias) in heads.items()}
        for card in cards.values():
            check_reference(card, control[suite])
        results[suite] = {"replay_control": control[suite]["summary"]["candidate"], **cards}
        checks[suite] = suite_checks(cards["reviewed_window_labels"])
    accepted = (any(c["first_5s_improved"] for c in checks.values())
                and all(value for c in checks.values() for name, value in c.items() if name != "first_5s_improved"))
    coef, bias = heads["reviewed_window_labels"]
    out = HERE / "denetimli-etiket-aday-katmani.pth"
    atomic_save({"base_sha256": CHECKPOINT, "threshold": cutoff, "residual_strength": strength,
                 "fc.weight": original.weight.detach() + strength * coef[None, :],
                 "fc.bias": original.bias.detach() + strength * bias}, out)
    write_json(HERE / "denetimli-etiket-deneyi-sonuclari.json", {
        "scope": "Paired heads start from the unchanged R3D-18 checkpoint. The original checkpoint may already have "
                 "seen the audited videos. Only the reviewed labels differ between arms. Unclear footage and regulated "
                 "combat matches are omitted in both arms. Onset ranking examples and the threshold are shared.",
        "timing": control["timing"], "base_sha256": CHECKPOINT, "head_sha256": sha(out),
        "audit_sha256": sha(AUDIT_PATH), "control_sha256": sha(CONTROL_PATH),
        "training_windows": len(x), "onset_pairs": len(pairs), "audited_sources": sources,
        "labels_changed": int((corrected_labels == 0).sum()),
        "selected": {"strength": strength, "threshold": cutoff}, "checks": checks, "accepted": accepted,
        **results,
    })
    for suite, cards in results.items():
        print(suite, json.dumps({k: v["summary"] for k, v in cards.items() if k != "replay_control"}), flush=True)
    print(f"Passed: {accepted}", flush=True)


if __name__ == "__main__":
    main()
