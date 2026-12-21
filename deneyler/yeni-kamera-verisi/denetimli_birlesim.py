"""Calibrate a shared R3D-18 decision for the original and label-reviewed heads."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.nn.functional import linear

from denetimli_etiket_deneyi import check_reference
from r3d_baslangic_egitimi import BASE_CUT, CHECKPOINT, HERE, cached_ubi, external_rows, read, scorecard, sha
from r3d_baslangic_son_blok import suite_checks, write_json


HEAD = HERE / "denetimli-etiket-aday-katmani.pth"
REFERENCE = HERE / "denetimli-etiket-deneyi-sonuclari.json"
STRENGTHS = (0.25, 0.5, 0.75, 1.0)
CUTOFFS = (0.50, 0.60, 0.70, 0.75, 0.80, BASE_CUT, 0.85, 0.90, 0.95, 0.98)


@torch.inference_mode()
def logits(rows, original, reviewed):
    for row in rows:
        features = row["features"]
        base = original(features).flatten().double()
        raw = base.sigmoid().numpy()
        if row["reference"] is not None and not np.allclose(raw, row["reference"], atol=0.001, rtol=0):
            raise ValueError(f"Unreproducible baseline: {row['id']}")
        clean = {k: v for k, v in row.items() if k not in ("reference", "features")}
        candidate = linear(features, reviewed["fc.weight"], reviewed["fc.bias"]).flatten().double()
        yield clean, raw, base.numpy(), candidate.numpy()


def decisions(rows, family, strength, cut):
    for row, baseline, base, revised in rows:
        if family == "baseline":
            active = baseline >= BASE_CUT
        else:
            logit = (1 - strength) * base + strength * revised
            active = logit >= np.log(cut / (1 - cut))
            if family == "preserve_baseline":
                active |= baseline >= BASE_CUT
        yield row, baseline, active.astype(float)


def tune(rows):
    options = [("baseline", 0.0, BASE_CUT)]
    options.extend((f, s, c) for f in ("blend", "preserve_baseline") for s in STRENGTHS for c in CUTOFFS)
    candidates = []
    summaries = []
    for family, strength, cut in options:
        scores = list(decisions(rows, family, strength, cut))
        card = scorecard(scores, 0.5)
        checks = suite_checks(card)
        quality = card["summary"]["candidate"]
        rule = {"family": family, "strength": strength, "cut": cut}
        summaries.append({"rule": rule, "metrics": quality})
        if not all(v for k, v in checks.items() if k != "first_5s_improved"):
            continue
        changed = sum(np.count_nonzero((p >= BASE_CUT) != (q >= .5)) for _, p, q in scores)
        rank = (quality["events_within_5s"], quality["events_with_timely_alarm"], quality["events_within_2s"],
                -quality["normal_alarm_seconds"], -quality["normals_with_alarm"], -quality["pre_event_alarm_onsets"],
                -changed, -abs(BASE_CUT - cut), -strength)
        candidates.append((rank, rule))
    return max(candidates, key=lambda pair: pair[0])[1], summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    repo = parser.parse_args().repo.resolve()
    sys.path.insert(0, str(repo / "ml"))
    from kare_etiketli_zaman import roles
    from zor_kesit_egitimi import setup, video

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    reference = read(REFERENCE)
    checkpoint = repo / "backend/models/ubi_r3d18.pt"
    reviewed = torch.load(HEAD, map_location="cpu", weights_only=True)
    if (sha(checkpoint) != CHECKPOINT or reviewed["base_sha256"] != CHECKPOINT or sha(HEAD) != reference["head_sha256"]):
        raise ValueError("Model identity changed")
    model, original, device = setup(checkpoint)
    original = original.cpu().eval()
    manifest = repo / "ml/veri/egitim_ayrimi_v1.jsonl"
    all_rows = map(json.loads, manifest.read_bytes().splitlines())
    groups = roles([r for r in all_rows if r["source"] == "UBI" and r["indoor_fixed"]])
    project = repo.parent
    cache = project / "work/ubi_alarm_deneyi/kare_etiketli" / f"occupancy-v1-{CHECKPOINT}"
    calibration = list(logits(cached_ubi(groups["calibration"], "calibration", project, video, cache), original, reviewed))
    if len(calibration) != 24 or sum(row["label"] for row, *_ in calibration) != 12:
        raise ValueError("Unexpected calibration cohort")
    rule, trials = tune(calibration)
    print(f"Calibration locked {rule}", flush=True)
    suites = {"ubi": cached_ubi(groups["validation"], "validation", project, video, cache),
              "external": external_rows(video, model, device)}
    checks, results = {}, {}
    for name, sources in suites.items():
        scored = list(logits(sources, original, reviewed))
        ref = reference[name]["reviewed_window_labels"]
        direct = scorecard(decisions(scored, "blend", 1.0, BASE_CUT), 0.5)
        check_reference(direct, ref)
        if direct["summary"] != ref["summary"] or any(a["rules"] != b["rules"] for a, b in zip(direct["records"], ref["records"], strict=True)):
            raise ValueError(f"Reviewed-head replication failed in {name}")
        card = scorecard(decisions(scored, **rule), 0.5)
        checks[name] = suite_checks(card)
        results[name] = card
        print(name, json.dumps(card["summary"]), flush=True)
    ok = (any(c["first_5s_improved"] for c in checks.values()) and
          all(v for c in checks.values() for k, v in c.items() if k != "first_5s_improved"))
    write_json(HERE / "denetimli_birlesim_sonuclari.json", {
        "selected": rule, "calibration_trials": trials, "calibration_sha256s": [r["sha"] for r, *_ in calibration],
        "base_sha256": CHECKPOINT, "head_sha256": sha(HEAD), "reference_sha256": sha(REFERENCE),
        "scope": "Decision-level calibration from 24 UBI recordings, followed by fixed 59-record UBI development and 7-record external pilot. Both have been used for prior comparisons.",
        "timing": reference["timing"], "accepted": ok, "checks": checks, **results,
    })


if __name__ == "__main__":
    main()
