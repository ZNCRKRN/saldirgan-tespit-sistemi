"""Evaluate the saved R3D-18 clip-selection candidates on the onset benchmark."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torch import nn

from r3d_baslangic_egitimi import BASE_CUT, CHECKPOINT, HERE, read, scorecard, sha
from r3d_baslangic_son_blok import evaluate, select_threshold, source_external, suite_checks, write_json


CANDIDATES = ("random_windows", "event_aligned_windows")
ABLATION = HERE.parent / "kesit-secimi-ab"
REFERENCE = HERE / "r3d-baslangic-hedefli-egitimi-sonuclari.json"


def ubi_scores(repo, archive, reference, folder):
    manifest = {
        r["id"]: r for r in map(json.loads, (repo / "ml/veri/egitim_ayrimi_v1.jsonl").read_bytes().splitlines())
    }
    history = {r["id"]: r for r in read(archive)["records"] if r["split"] == "dogrulama"}
    if set(history) != {r["id"] for r in reference}:
        raise ValueError("The UBI development inventory differs from the onset benchmark.")
    for row in reference:
        identity = row["id"]
        source = manifest[identity]
        previous = history[identity]
        fps, span = previous["fps"], previous["span"]
        step = max(1, round(0.8 * fps))
        indices = [i for i, start in enumerate(previous["starts"]) if start % step == 0]
        starts = [previous["starts"][i] for i in indices]
        saved = read(folder / f"{row['sha']}.json")
        values = np.asarray(saved["scores"], dtype=np.float64)
        if (source["sha"] != row["sha"] or previous["truth"] != source["intervals"]
                or [[a / fps, b / fps] for a, b in previous["truth"]] != row["events"]
                or starts != list(range(0, previous["frames"] - span + 1, step))
                or [(start + span) / fps for start in starts] != row["times"]
                or saved["id"] != identity or values.shape != (3, len(previous["starts"]))
                or not np.isfinite(values).all()
                or not np.allclose(values[0], previous["scores"], rtol=0, atol=0.001)):
            raise ValueError(f"Cached scores do not match the evaluation recording: {identity}")
        clean = {key: value for key, value in row.items() if key != "rules"}
        yield clean, values[0, indices], values[1:, indices]


def compare(scored, reference, name):
    report = {}
    for i, label in enumerate(CANDIDATES):
        scores = [(row, base, candidates[i]) for row, base, candidates in scored]
        fixed = scorecard(scores, BASE_CUT)
        for actual, expected in zip(fixed["records"], reference, strict=True):
            if any(actual[k] != expected[k] for k in ("id", "sha", "events", "times")):
                raise ValueError(f"Evaluation differs from the benchmark: {actual['id']}")
            if actual["rules"]["base"] != expected["rules"]["base"]:
                raise ValueError(f"Baseline alarm timing differs: {actual['id']}")
        report[label] = {"fixed": fixed, "checks": suite_checks(fixed)}
        if name == "ubi":
            matched = select_threshold(scores)
            report[label]["matched_on_development_normals"] = {
                "threshold": matched, "summary": scorecard(scores, matched)["summary"],
            }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    repo = parser.parse_args().repo.resolve()
    sys.path.insert(0, str(repo / "ml"))
    from zaman_olcumu import video

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    original = read(ABLATION / "sonuclar.json")
    benchmark = read(REFERENCE)
    checkpoint = repo / "backend/models/ubi_r3d18.pt"
    weights = ABLATION / "aday-katmanlari.pth"
    source_sha = sha(weights)
    if source_sha != original["candidate_sha"] or sha(checkpoint) != CHECKPOINT:
        raise ValueError("Unexpected candidate or baseline checkpoint.")
    archive = repo.parent / "work/ubi_alarm_deneyi/zaman_skorlari.json"
    folder = ABLATION / f"skorlar-{source_sha[:16]}"
    ubi = list(ubi_scores(repo, archive, benchmark["ubi"]["records"], folder))
    result = {"ubi": compare(ubi, benchmark["ubi"]["records"], "ubi")}
    print(f"UBI causal alarm measurements complete ({len(ubi)} recordings).", flush=True)

    trained = torch.load(weights, weights_only=True, map_location="cpu")
    if trained["signature"] != original["signature"] or len(trained["tails"]) != len(CANDIDATES):
        raise ValueError("The saved tails do not belong to the archived experiment.")
    model, device, threshold = video.load_model(checkpoint, checkpoint.stat().st_mtime_ns)
    if threshold != BASE_CUT:
        raise ValueError("Unexpected baseline threshold.")
    prefix = nn.Sequential(model.stem, model.layer1, model.layer2, model.layer3).eval()
    base = nn.Sequential(model.layer4, model.avgpool, nn.Flatten(1), model.fc).eval()
    tails = [deepcopy(base) for _ in CANDIDATES]
    for tail, state in zip(tails, trained["tails"], strict=True):
        tail.load_state_dict(state)
    with TemporaryDirectory(prefix="r3d-saved-candidate-test-") as temporary:
        external = evaluate(source_external(), prefix, base, tails, device, video, "external", Path(temporary))
    result["external"] = compare(external, benchmark["external"]["records"], "external")

    accepted = {}
    for label in CANDIDATES:
        checks = [suite[label]["checks"] for suite in result.values()]
        accepted[label] = (any(check["first_5s_improved"] for check in checks)
                           and all(value for check in checks for key, value in check.items()
                                   if key != "first_5s_improved"))
    output = {
        "scope": "Same UBI development cohort and external pilot as the focused-onset experiment. "
                 "Matched UBI budget uses those development normals retrospectively.",
        "timing": benchmark["timing"], "threshold": BASE_CUT,
        "baseline_sha256": CHECKPOINT, "candidate_file_sha256": source_sha,
        "benchmark_sha256": sha(REFERENCE), "accepted": accepted,
        **result,
    }
    write_json(ABLATION / "erken-alarm-aday-karsilastirmasi.json", output)
    print(json.dumps({suite: {label: card["fixed"]["summary"] for label, card in results.items()}
                      for suite, results in result.items()}, indent=2), flush=True)
    print(f"Passed: {accepted}", flush=True)


if __name__ == "__main__":
    main()
