"""Replay the same dense window scores at several raw alarm thresholds."""
import argparse
import json
from pathlib import Path

from zaman_karsilastir import summarize


THRESHOLDS = (0.82, 0.80, 0.75, 0.70, 0.65, 0.60, 0.50)


def evaluate(rows, threshold):
    summary, videos = summarize(rows, threshold, None)
    positive = [v for v in videos if v["truth"]]
    covered = 0
    for video in positive:
        for start, end in video["truth"]:
            overlap = sum(max(0, min(b, end) - max(a, start)) for a, b in video["predicted"])
            covered += 2 * overlap >= end - start
    return dict(threshold=threshold, positive_videos=len(positive), normal_videos=len(rows)-len(positive),
                positive_videos_with_alarm=sum(bool(v["predicted"]) for v in positive),
                normal_videos_with_alarm=summary["false_videos"], normal_ranges=summary["normal_ranges"],
                normal_alarm_seconds=round(summary["normal_seconds"], 3), labeled_intervals=summary["events"],
                intervals_covered_at_least_half=covered, matches_iou50=summary["hits50"],
                labeled_seconds_covered_pct=round(100*summary["time_recall"], 2),
                alarm_seconds_labeled_pct=round(100*summary["time_precision"], 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("indoor_scores", "outdoor_scores", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = {"method": "Paired threshold sweep on raw merged windows. UBI frame annotations. "
                        "Positive video with alarm counts an alarm anywhere in the video. "
                        "Coverage is the fraction of a labeled interval covered by the union of raw alarms. "
                        "IoU50 uses one-to-one temporal matching. Descriptive validation, no threshold fitting."}
    for name, path in (("indoor", args.indoor_scores), ("outdoor_fixed_subset", args.outdoor_scores)):
        archive = json.loads(path.read_text(encoding="utf8"))
        if archive["threshold"] != THRESHOLDS[0]:
            raise ValueError("Unexpected baseline")
        rows = [r for r in archive["records"] if r["split"] == "dogrulama"]
        result[name] = dict(videos=len(rows), windows=sum(len(r["scores"]) for r in rows),
                            normal_seconds=sum(r["frames"]/r["fps"] for r in rows if not r["truth"]),
                            grid=[evaluate(rows, t) for t in THRESHOLDS])
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
