"""Test a causal, camera-relative alarm on the existing R3D-18 scores."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from r3d_baslangic_egitimi import BASE_CUT, CHECKPOINT, HERE, cached_ubi, read, scorecard, sha
from r3d_baslangic_son_blok import select_threshold, source_external, suite_checks, write_json


REFERENCE = HERE / "r3d-baslangic-hedefli-egitimi-sonuclari.json"
CONTEXT_WINDOWS = 15
MIN_CONTEXT = 5
RECENT_RANGE = (2, 3)
CONTEXT_WEIGHTS = (0.25, 0.5, 1.0)


def context_scores(scores, recent_windows, weight):
    """Pool short evidence and compare it with the earlier context of the same camera."""
    eps = np.finfo(np.float64).eps
    p = np.clip(np.asarray(scores, dtype=np.float64), eps, 1 - eps)
    logits = np.log(p) - np.log1p(-p)
    decision = logits.copy()
    for i in range(recent_windows + MIN_CONTEXT - 1, len(logits)):
        start = i + 1 - recent_windows
        earlier = logits[max(0, start - CONTEXT_WINDOWS):start]
        recent = logits[start:i + 1]
        pooled = (logits[i] + recent.mean()) / 2
        change = np.clip(pooled - np.median(earlier), -2.0, 2.0)
        decision[i] = pooled + weight * change
    return 1.0 / (1.0 + np.exp(-decision))


@torch.inference_mode()
def calibration_rows(sources, project, video, cache, head):
    for row in cached_ubi(sources, "calibration", project, video, cache):
        scores = head(row.pop("features")).flatten().double().sigmoid().numpy()
        if not np.isfinite(scores).all():
            raise ValueError(f"Invalid calibration scores: {row['id']}")
        del row["reference"]
        yield row, scores


def validation_rows(sources, archive, expected):
    catalog = {r["id"]: r for r in sources}
    archived = {r["id"]: r for r in read(archive)["records"] if r["split"] == "dogrulama"}
    if set(catalog) != set(archived) or set(catalog) != {r["id"] for r in expected}:
        raise ValueError("UBI development sources changed.")
    for row in expected:
        identity = row["id"]
        saved = archived[identity]
        fps, span = saved["fps"], saved["span"]
        step = max(1, round(0.8 * fps))
        keep = [i for i, start in enumerate(saved["starts"]) if start % step == 0]
        starts = [saved["starts"][i] for i in keep]
        if (row["sha"] != catalog[identity]["sha"] or saved["truth"] != catalog[identity]["intervals"]
                or [[a / fps, b / fps] for a, b in saved["truth"]] != row["events"]
                or starts != list(range(0, saved["frames"] - span + 1, step))
                or [(s + span) / fps for s in starts] != row["times"]):
            raise ValueError(f"Archived test recording does not match: {identity}")
        yield {key: value for key, value in row.items() if key != "rules"}, np.asarray(saved["scores"])[keep]


def external_rows():
    for row in source_external():
        if sha(row["path"]) != row["sha"]:
            raise ValueError(f"External recording changed: {row['id']}")
        scores = row.pop("baseline")
        if scores.shape != (len(row["times"]),) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid external scores: {row['id']}")
        yield {k: v for k, v in row.items() if k not in ("path", "first", "span", "starts")}, scores


def predictions(rows, recent, weight):
    return [(row, base, context_scores(base, recent, weight)) for row, base in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    repo = parser.parse_args().repo.resolve()
    sys.path.insert(0, str(repo / "ml"))
    from kare_etiketli_zaman import roles
    from zaman_olcumu import video

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    project = repo.parent
    checkpoint = repo / "backend/models/ubi_r3d18.pt"
    if sha(checkpoint) != CHECKPOINT:
        raise ValueError("Unexpected R3D-18 checkpoint.")
    model, _, threshold = video.load_model(checkpoint, checkpoint.stat().st_mtime_ns)
    if threshold != BASE_CUT:
        raise ValueError("Unexpected baseline threshold.")
    split_path = repo / "ml/veri/egitim_ayrimi_v1.jsonl"
    manifest = [json.loads(line) for line in split_path.read_bytes().splitlines()]
    split = roles([r for r in manifest if r["source"] == "UBI" and r["indoor_fixed"]])
    work = project / "work/ubi_alarm_deneyi"
    archive = work / "zaman_skorlari.json"
    cache = work / "kare_etiketli" / f"occupancy-v1-{CHECKPOINT}"
    calib = list(calibration_rows(split["calibration"], project, video, cache, model.fc.cpu().eval()))
    trials = []
    for recent in RECENT_RANGE:
        for weight in CONTEXT_WEIGHTS:
            output = predictions(calib, recent, weight)
            cut = select_threshold(output)
            summary = scorecard(output, cut)["summary"]
            trials.append(dict(recent=recent, weight=weight, threshold=cut, calibration=summary))

    def calibration_order(trial):
        metrics = trial["calibration"]["candidate"]
        return (metrics["events_within_5s"], metrics["events_within_2s"],
                metrics["events_with_timely_alarm"], -metrics["normal_alarm_seconds"])

    selected = max(trials, key=calibration_order)
    print(f"Locked: {selected['recent']} recent windows, weight={selected['weight']}, "
          f"threshold={selected['threshold']:.6f}", flush=True)
    benchmark = read(REFERENCE)
    suites = {
        "ubi": list(validation_rows(split["validation"], archive, benchmark["ubi"]["records"])),
        "external": list(external_rows()),
    }
    cards, checks = {}, {}
    for name, rows in suites.items():
        current = scorecard(predictions(rows, selected["recent"], selected["weight"]), selected["threshold"])
        for actual, expected in zip(current["records"], benchmark[name]["records"], strict=True):
            if any(actual[k] != expected[k] for k in ("id", "sha", "events", "times")):
                raise ValueError(f"Reference grid does not match: {actual['id']}")
            if actual["rules"]["base"] != expected["rules"]["base"]:
                raise ValueError(f"Reference alarms do not match: {actual['id']}")
        cards[name] = current
        checks[name] = suite_checks(current)
    accepted = (any(c["first_5s_improved"] for c in checks.values())
                and all(value for c in checks.values() for key, value in c.items() if key != "first_5s_improved"))
    write_json(HERE / "kamera-baglamli-alarm-sonuclari.json", {
        "scope": "Unchanged R3D-18. New decision rule uses current and past scores from the same recording. "
                 "Settings locked using the separate 24-record UBI calibration group.",
        "timing": benchmark["timing"], "base_sha256": CHECKPOINT,
        "benchmark_sha256": sha(REFERENCE), "split_sha256": sha(split_path),
        "earlier_windows": CONTEXT_WINDOWS, "minimum_earlier_windows": MIN_CONTEXT,
        "calibration_trials": trials, "selected": selected,
        "checks": checks, "accepted": accepted, **cards,
    })
    print(json.dumps({name: card["summary"] for name, card in cards.items()}, indent=2), flush=True)
    print(f"Passed: {accepted}", flush=True)


if __name__ == "__main__":
    main()
