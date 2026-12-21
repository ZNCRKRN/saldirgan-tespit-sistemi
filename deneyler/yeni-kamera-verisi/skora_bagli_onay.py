"""Evaluate score-dependent alarm confirmation using saved live-inference scores."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
CALIBRATION = ROOT / "bagimsiz-100-kamera"
EXTERNAL = ROOT / "yeni-dis-test"
MODEL_SHA = "45fd0386888fb0385dc3973539a51171921558915678918a8238fe3b6fcfd40f"
THRESHOLD = .82


@dataclass(frozen=True)
class Rule:
    name: str
    immediate: float
    previous: float


BASE = Rule("one", THRESHOLD, THRESHOLD)
STRICT = Rule("strict_two", math.inf, THRESHOLD)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def intervals(scores, duration, rule):
    result = []
    start = None
    previous = 0.0
    previous_at = -math.inf
    for at, score in scores:
        confirmed = previous >= rule.previous and at - previous_at <= 1.0
        if start is None and score >= THRESHOLD and (score >= rule.immediate or confirmed):
            start = at
        elif start is not None and score < THRESHOLD:
            result.append([start, at])
            start = None
        previous, previous_at = score, at
    if start is not None and start < duration:
        result.append([start, duration])
    return result


def event_status(event, alarms):
    start, end = event
    overlaps = [max(start, a) - start for a, b in alarms if max(start, a) < min(end, b)]
    onsets = [a - start for a, _ in alarms if start <= a < end]
    return {"coverage_delay_s": min(overlaps, default=None),
            "new_onset_delay_s": min(onsets, default=None)}


def cases(rows, key, event_key, hash_key):
    prepared = []
    for row in rows:
        scores, duration = row[key], row["duration_s"]
        assert scores and math.isfinite(duration) and duration > 0, row["id"]
        assert all(0 <= stamp < duration and 0 <= value <= 1 for stamp, value in scores), row["id"]
        assert all(a < b for (a, _), (b, _) in zip(scores, scores[1:])), row["id"]
        assert row["label"] in (0, 1) and (row["label"] or not row[event_key])
        assert all(0 <= a < b <= duration + 1e-6 for a, b in row[event_key]), row["id"]
        prepared.append(dict(id=row["id"], cohort=row["cohort"], sha256=row[hash_key],
                             label=row["label"], duration=duration, scores=scores, events=row[event_key]))
    assert len(prepared) == len({row["sha256"] for row in prepared})
    return prepared


def measure(rows, rule):
    out = []
    for row in rows:
        alarms = intervals(row["scores"], row["duration"], rule)
        out.append({k: v for k, v in row.items() if k != "scores"} |
                   {"intervals": alarms, "events": [event_status(event, alarms) for event in row["events"]]})
    return out


def summary(rows):
    positive = [row for row in rows if row["label"]]
    normal = [row for row in rows if not row["label"]]
    events = [event for row in positive for event in row["events"]]
    onsets = [event["new_onset_delay_s"] for event in events if event["new_onset_delay_s"] is not None]
    false_alarms = sum(len(row["intervals"]) for row in normal)
    normal_seconds = sum(row["duration"] for row in normal)
    return dict(videos=len(rows), positives=len(positive), normals=len(normal),
                positive_clips_with_alarm=sum(bool(row["intervals"]) for row in positive),
                normal_clips_with_alarm=sum(bool(row["intervals"]) for row in normal),
                normal_alarm_onsets=false_alarms, normal_seconds=normal_seconds,
                normal_alarms_per_hour=3600 * false_alarms / normal_seconds if normal_seconds else None,
                labeled_events=len(events),
                events_covered=sum(event["coverage_delay_s"] is not None for event in events),
                events_with_new_onset=len(onsets), events_with_new_onset_within_5s=sum(t <= 5 for t in onsets),
                median_new_onset_s=median(onsets) if onsets else None)


def changes(baseline, candidate):
    lost_clips, lost_events, delayed_events, lost_onsets = [], [], [], []
    for ref, new in zip(baseline, candidate, strict=True):
        assert ref["sha256"] == new["sha256"]
        label = f"{ref['cohort']}/{ref['id']}"
        if ref["label"] and ref["intervals"] and not new["intervals"]:
            lost_clips.append(label)
        for i, (before, after) in enumerate(zip(ref["events"], new["events"], strict=True), 1):
            name = f"{label}/{i}"
            a, b = before["coverage_delay_s"], after["coverage_delay_s"]
            if a is not None and b is None:
                lost_events.append(name)
            elif a is not None and b > a + .85:
                delayed_events.append(name)
            if before["new_onset_delay_s"] is not None and after["new_onset_delay_s"] is None:
                lost_onsets.append(name)
    return dict(lost_positive_clips=lost_clips, lost_event_coverage=lost_events,
                extra_event_delay_gt_085s=delayed_events, lost_new_event_onsets=lost_onsets)


def confirm(baseline, candidate):
    delta = changes(baseline, candidate)
    def false_counts(rows):
        counts = {}
        for row in rows:
            if not row["label"]:
                cohort = row["cohort"]
                counts[cohort] = counts.get(cohort, 0) + len(row["intervals"])
        return counts
    old_counts = false_counts(baseline)
    new_counts = false_counts(candidate)
    permitted = not any(delta.values()) and all(new_counts[k] <= v for k, v in old_counts.items())
    return permitted, delta


def verify_source_groups(external_manifest):
    development = read(CALIBRATION / "kapanis-100-manifest.json")["records"]
    groups = {row["source_group"] for row in development}
    probes = [row["source_group"] for row in external_manifest if "source_group" in row]
    assert not groups.intersection(probes)


def self_check():
    adaptive = Rule("example", .95, .82)
    test = [(1.6, .86), (2.4, .84), (3.2, .78), (4, .96), (4.8, .81), (5.6, .82)]
    assert intervals(test, 6, adaptive) == [[2.4, 3.2], [4, 4.8]]
    assert intervals([(1.6, .85), (3.2, .87)], 4, adaptive) == []
    assert event_status([2.5, 3], [[2.4, 3.2]]) == {"coverage_delay_s": 0, "new_onset_delay_s": None}
    assert event_status([3.2, 3.5], [[2.4, 3.2]]) == {"coverage_delay_s": None, "new_onset_delay_s": None}


def compare(rows, rule):
    base = measure(rows, BASE)
    strict = measure(rows, STRICT)
    candidate = measure(rows, rule)
    supported, delta = confirm(base, candidate)
    return dict(baseline=summary(base), strict_two=summary(strict), candidate=summary(candidate),
                losses=delta, passes=supported, by_cohort={
                    scope: {name: summary([row for row in scored if row["cohort"] == scope])
                            for name, scored in (("baseline", base), ("strict_two", strict), ("candidate", candidate))}
                    for scope in dict.fromkeys(row["cohort"] for row in rows)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-regression", type=Path, default=EXTERNAL / "kisa-olay-skorlari.json")
    args = parser.parse_args()
    self_check()
    calibration_path = CALIBRATION / "r3d-pencere-sonuclari.json"
    development = read(calibration_path)
    assert development["status"] == "complete" and development["weights_sha256"] == MODEL_SHA
    assert len(development["records"]) == 274
    assert all(row["threshold"] == THRESHOLD for row in development["records"])
    train = cases(development["records"], "window_scores", "events_s", "source_sha256")
    ref = measure(train, BASE)
    for archived, observed in zip(development["records"], ref, strict=True):
        assert observed["intervals"] == archived["variants"]["1"]["intervals_s"], archived["id"]
    options = []
    for immediate in (.88, .90, .92, .94, .96, .98, .99):
        for previous in (.70, .74, .78, THRESHOLD):
            rule = Rule("adaptive", immediate, previous)
            result = measure(train, rule)
            passed, delta = confirm(ref, result)
            options.append(dict(immediate=immediate, previous=previous, calibration=summary(result),
                                losses=delta, passes=passed))
    eligible = [row for row in options if row["passes"]]
    pick = min(eligible or options, key=lambda row: (
        not row["passes"],
        row["calibration"]["normal_alarm_onsets"] if row["passes"] else sum(map(len, row["losses"].values())),
        row["calibration"]["normal_alarm_onsets"], row["immediate"], row["previous"]))
    rule = Rule("adaptive", pick["immediate"], pick["previous"])
    result_path = EXTERNAL / "esnek-pencere-sonuclari.json"
    manifest_path = EXTERNAL / "test-manifest.json"
    val = read(result_path)
    external = read(manifest_path)["records"]
    assert val["complete"] and val["total"] == 100
    assert val["protocol"]["weights"]["ubi_r3d18.pt"] == MODEL_SHA
    assert val["protocol"]["manifest_sha256"] == digest(manifest_path)
    assert len(external) == len(val["records"]) == 100
    for entry, recorded in zip(external, val["records"], strict=True):
        assert all(entry[k] == recorded[k] for k in ("id", "sha256", "frames", "label", "events"))
    verify_source_groups(external)
    held = cases(val["records"], "r3d_scores", "events", "sha256")
    assert not ({r["sha256"] for r in train} & {r["sha256"] for r in held})
    for archived, observed in zip(val["records"], measure(held, BASE), strict=True):
        assert observed["intervals"] == archived["alarms"]["one"], archived["id"]

    report = dict(
        scope="Replay saved R3D-18 scores at source time. The external set is previously collected, separated for this rule. Its time bounds cover only two events.",
        model_sha256=MODEL_SHA, deployed_threshold=THRESHOLD,
        calibration_sha256=digest(calibration_path), evaluation_sha256=digest(result_path),
        selection=pick, calibration=compare(train, rule), evaluation=compare(held, rule), candidates=options,
    )
    short_rows = read(args.short_regression)["rows"]
    # On K15 the annotated end exceeds the decodable clip by one frame.
    prepared = [dict(row, id=row["id"], cohort="short_fight", label=1,
                     event_bounds=[[row["truth_s"][0], min(row["truth_s"][1], row["duration_s"])]]) for row in short_rows]
    short = cases(prepared, "scores", "event_bounds", "sha256")
    report["short_regression_sha256"] = digest(args.short_regression)
    report["short_regression"] = compare(short, rule)


    reference = report["calibration"]["baseline"]
    report["eligible_for_live_check"] = bool(
        eligible and pick["calibration"]["normal_alarm_onsets"] < reference["normal_alarm_onsets"]
        and report["evaluation"]["passes"]
        and report["evaluation"]["candidate"]["normal_alarm_onsets"] < report["evaluation"]["baseline"]["normal_alarm_onsets"]
        and report["short_regression"]["passes"]
    )
    report_path = EXTERNAL / "skora-bagli-onay-sonuclari.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name in ("calibration", "evaluation", "short_regression"):
        result = report[name]
        print(name, result["baseline"]["normal_alarm_onsets"], "->", result["candidate"]["normal_alarm_onsets"],
              "alarm onsets in normal footage;",
              result["baseline"]["positive_clips_with_alarm"], "->", result["candidate"]["positive_clips_with_alarm"],
              "positive clips with an alarm")
    print("Eligible for live check:", report["eligible_for_live_check"])


if __name__ == "__main__":
    main()
