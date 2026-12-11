"""Compare consecutive R3D-18 inference windows on fixed, already reviewed videos."""

from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).parent / "ortak-100-alarm"))
import test_100 as base


ROOT = base.REPO / "deneyler/yeni-kamera-verisi"
BASELINE = ROOT / "ortak-100-alarm"
TESTS = ROOT / "bagimsiz-100-kamera"
COUNTS = (1, 2, 3, 4, 5)
CHECKPOINT = base.MODELS / "ubi_r3d18.pt"
base.SOURCES.update(rwf=ROOT.parent / "ortam-testi", ucf_new=TESTS / "videolar", project=base.REPO)


def read(path):
    return json.loads(path.read_bytes())


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indexed(rows):
    return {row["id"]: row for row in rows}


def collect_cases():
    short = read(TESTS / "kapanis-100-manifest.json")
    short_reference = indexed(read(TESTS / "kapanis-100-sonuclari.json")["rows"])
    long = read(BASELINE / "alarm-100-manifest.json")
    long_reference = indexed(read(BASELINE / "alarm-100-sonuclar.json")["rows"])
    audit = read(BASELINE / "alarm-100-etiket-denetimi-F192.json")["f192_corrected_sample"]
    normal_reference = read(TESTS / "ucf-normal-alarm-sonuclari.json")
    for row in short["records"]:
        yield "rwf_100", row, short_reference[row["id"]]["indoor"]["onsets"]
    for row in long["records"]:
        if row["id"] == audit["id"]:
            row = dict(row, frames=audit["corrected_test_frames"], events=audit["corrected_event_bounds"])
            expected = audit["corrected"]["indoor"]["onsets"]
        else:
            expected = long_reference[row["id"]]["indoor"]["onsets"]
        yield "archive_100", row, expected
    for row in normal_reference["rows"]:
        yield "ucf_70_normal", dict(row, root="ucf_new", label=0), row["indoor"]["onsets"]
    meva = read(ROOT / "canli-uzun-ortak-test-sonuclari-2026-12-10.json")["camera_records"]
    for camera, row in meva.items():
        yield "meva", {
            "id": camera, "root": "project", "path": row["source"], "label": 0,
            "sha256": row["sha256"], "fps": row["source_fps"], "frames": row["source_frames"], "events": [],
        }, None
    meva_new = read(TESTS / "meva-gorsel-denetim.json")["records"]
    for row in meva_new:
        if row["camera"] == "G330":
            yield "meva", {
                "id": "G330", "root": "ucf_new", "path": row["relative_path"], "label": 0,
                "sha256": row["sha256"], "fps": row["fps"], "frames": row["source_span_frames"], "events": [],
            }, None


def overlaps(first, last, events):
    return any(max(first, start) < min(last, end) for start, end in events)


def consecutive_runs(scores, threshold, duration, events):
    runs = []
    start = None
    for index, (stamp, score) in enumerate(scores):
        if score >= threshold:
            if start is None:
                start = index
        elif start is not None:
            starts = [time for time, _ in scores[start:index]]
            runs.append({"window_times_s": starts, "stop_s": stamp, "windows": len(starts),
                         "overlaps_visible_event": overlaps(starts[0], stamp, events)})
            start = None
    if start is not None:
        starts = [time for time, _ in scores[start:]]
        runs.append({"window_times_s": starts, "stop_s": duration, "windows": len(starts),
                     "overlaps_visible_event": overlaps(starts[0], duration, events)})
    return runs


def decisions(runs, required, events):
    intervals = [[run["window_times_s"][required - 1], run["stop_s"]]
                 for run in runs if run["windows"] >= required]
    first_delays = [next((at - start for at, _ in intervals if start <= at < end), None)
                    for start, end in events]
    return {
        "intervals_s": intervals,
        "onsets_s": [start for start, _ in intervals],
        "event_overlap": [overlaps(start, end, intervals) for start, end in events],
        "new_onset_delay_s": first_delays,
    }


def case(cohort, row, expected):
    scorer = base.IndoorLiveScorer(CHECKPOINT)
    previous = None
    scores = []
    for _, stamp, frame in base.frames(row):
        result = scorer.update(frame, stamp)
        if scorer.next_end != previous and not result.warming:
            scores.append([stamp, result.scene_threat])
        previous = scorer.next_end
    assert scores, row["id"]
    duration = (row["frames"][1] - row["frames"][0]) / row["fps"]
    runs = consecutive_runs(scores, scorer.threshold, duration, row["events"])
    variants = {str(required): decisions(runs, required, row["events"]) for required in COUNTS}
    if expected is not None and variants["1"]["onsets_s"] != expected:
        raise AssertionError((cohort, row["id"], variants["1"]["onsets_s"], expected))
    overlapping = [run["windows"] for run in runs if run["overlaps_visible_event"]]
    return {
        "cohort": cohort, "id": row["id"], "label": row["label"], "source_sha256": row["sha256"],
        "events_s": row["events"], "duration_s": duration, "threshold": scorer.threshold,
        "window_scores": scores, "above_threshold_runs": runs,
        "first_alarm_run_windows": runs[0]["windows"] if runs else None,
        "longest_run_windows": max((run["windows"] for run in runs), default=0),
        "longest_overlapping_run_windows": max(overlapping, default=0),
        "variants": variants,
    }


def longest_summary(values):
    return {"n": len(values), "mean": mean(values) if values else None,
            "median": median(values) if values else None, "histogram": dict(sorted(Counter(values).items()))}


def summarize(rows):
    positive = [row for row in rows if row["label"]]
    normal = [row for row in rows if not row["label"]]
    baseline_alarm = [row for row in positive if row["variants"]["1"]["onsets_s"]]
    baseline_overlap = [row for row in positive if any(row["variants"]["1"]["event_overlap"])]
    result = {
        "count": len(rows), "positive": len(positive), "normal": len(normal),
        "normal_seconds": sum(row["duration_s"] for row in normal),
        "runs_on_positive_baseline_alarms": longest_summary([row["first_alarm_run_windows"] for row in baseline_alarm]),
        "longest_run_on_positive_baseline_alarms": longest_summary([row["longest_run_windows"] for row in baseline_alarm]),
        "longest_event_overlapping_run": longest_summary([row["longest_overlapping_run_windows"] for row in baseline_overlap]),
        "rules": {},
    }
    for required in COUNTS:
        key = str(required)
        tp = sum(bool(row["variants"][key]["onsets_s"]) for row in positive)
        fp = sum(bool(row["variants"][key]["onsets_s"]) for row in normal)
        hits = [d for row in positive for d in row["variants"][key]["new_onset_delay_s"] if d is not None]
        lost_overlap = [row["id"] for row in baseline_overlap if not any(row["variants"][key]["event_overlap"])]
        result["rules"][key] = {
            "positive_clips_with_alarm": tp, "false_alarm_clips": fp,
            "positive_clips_with_overlap": sum(any(row["variants"][key]["event_overlap"]) for row in positive),
            "events_with_overlap": sum(sum(row["variants"][key]["event_overlap"]) for row in positive),
            "positive_clips_with_new_onset_during_event": sum(any(d is not None for d in row["variants"][key]["new_onset_delay_s"]) for row in positive),
            "events_with_new_onset": len(hits),
            "median_onset_from_label_s": median(hits) if hits else None,
            "normal_alarm_onsets": sum(len(row["variants"][key]["onsets_s"]) for row in normal),
            "clip_accuracy": (tp + len(normal) - fp) / len(rows),
            "positive_clips_lost_overlap_vs_one": lost_overlap,
        }
    return result


def main():
    cases = list(collect_cases())
    destination = Path(sys.argv[4])
    prior = read(destination)["records"] if destination.exists() else []
    completed = {(row["cohort"], row["id"]): row for row in prior}
    expected_keys = {str(number) for number in COUNTS}
    if any(set(row["variants"]) != expected_keys for row in prior):
        raise ValueError("Existing rows do not contain all configured confirmation rules.")
    base.cv2.setNumThreads(1)
    base.torch.set_num_threads(2)
    assert base.sha(CHECKPOINT) == base.EXPECTED[CHECKPOINT.name]
    for cohort, row, expected in cases:
        key = cohort, row["id"]
        if key in completed:
            continue
        completed[key] = case(cohort, row, expected)
        records = list(completed.values())
        report = {
            "status": "complete" if len(records) == len(cases) else "in_progress",
            "goal_count": len(cases),
            "weights_sha256": base.EXPECTED[CHECKPOINT.name],
            "baseline_code": "6e5a540b149ec2d91d44e9d13b0550623a17725a",
            "fixed_rwf_manifest_sha256": file_sha(TESTS / "kapanis-100-manifest.json"),
            "definition": "New 1.6 s inference windows, nominal step 0.8 s, one or more consecutive scores above the existing checkpoint threshold. Advance count only on newly inferred windows. Exit immediately when next inferred window is below threshold. No cutoff applied to the archived event durations.",
            "notes": "Every available baseline onset sequence is verified before evaluation. MEVA is replayed on source time and is not a comparison to its previous paced test. The short RWF cohort was trimmed around activity and is not suitable for true event start latency. Some archived event boundaries remain uncertain.",
            "summary": {name: summarize([row for row in records if row["cohort"] == name])
                        for name in dict.fromkeys(row["cohort"] for row in records)},
            "records": records,
        }
        pending = destination.with_suffix(".tmp")
        pending.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(destination)
        if len(records) % 20 == 0 or len(records) == len(cases):
            print(f"{len(records)}/{len(cases)}: {cohort} {row['id']}", flush=True)


if __name__ == "__main__":
    main()
