"""Materialize pre-reviewed cohorts without looking at model predictions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil

import cv2

from ortam_olc import HERE, load, save, sha


PREVIOUS = HERE.parent / "yeni-kamera-verisi"
PREVIEWS = HERE / "onizleme"
REVIEW_EXCLUSIONS = {
    "RWF/NonFight/ZCUy99AN_0",  # Interior of a vehicle, not a building passage.
    "UBI_FIGHTS/normal/N_378_0_0_1_0.mp4",  # Same footage as a selected RWF entrance.
    "UBI_FIGHTS/normal/N_434_0_0_1_0.mp4",  # Same retail view as a selected RWF clip.
    "UBI_FIGHTS/normal/N_508_0_0_1_0.mp4",  # Same retail view as a selected RWF clip.
    "UBI_FIGHTS/fight/F_192_1_0_0_0.mp4",  # Action is outside the reviewed crop.
    "UBI_FIGHTS/normal/N_129_1_0_1_0.mp4",  # Open plaza without a street view.
    "UBI_FIGHTS/normal/N_144_1_0_1_0.mp4",  # Courtyard without a street view.
}


def with_source(row, full, group, label=None):
    row = dict(row, full=str(full), source_group=group)
    if label is not None:
        row["label"] = label
    return row


def preview(source, label):
    return {r.get("number", i): r for i, r in enumerate(load(PREVIEWS / f"{source}-{label}.json"), 1)}


def rwf_lists():
    audit = load(HERE / "rwf-benzerlik.json")["records"]
    blocked = {x["sha256"] for x in audit if x["exact_split"] or x["matches"]}
    normal = load(PREVIEWS / "rwf-normal-inceleme.json")["categories"]
    by_number = {label: preview("rwf", label) for label in (0, 1)}
    return normal, by_number, blocked


def select(project):
    history = project / "kumulatif-ogrenme/ml/veri/egitim_ayrimi_v1.jsonl"
    original = list(map(json.loads, history.read_text(encoding="utf-8").splitlines()))
    fit_sha = {x["sha"] for x in original if x["split"] == "egitim"}
    fit_groups = {x["group"] for x in original if x["split"] == "egitim"}
    known = {x["source_sha256"] for x in load(PREVIOUS / "net-50-manifest.json")["records"]}
    normals, rwf, blocked = rwf_lists()
    print("RWF normal settings", sorted(normals), flush=True)
    ubi = {label: preview("ubi", label) for label in (0, 1)}
    scfd = {Path(r["path"]).stem: r for label in (0, 1) for r in preview("scfd", label).values()}
    ucf = load(PREVIOUS / "ucf-kamera-envanteri.json")["records"]
    ucf = {x["path"]: x for x in ucf if not x["exact_overlap"] and not x["visual_overlap_candidates"]}
    provisional = load(PREVIOUS / "incelenmis-kesitler.json")["records"]
    provisional = {Path(x["path"]).name: x for x in provisional if x["source"] == "UCA" and x["label"] == 1}
    ucf_review = {x["source_name"]: x for x in load(PREVIOUS / "net-50-manifest.json")["records"]
                  if x["source"] == "UCF"}
    meva = load(PREVIOUS / "meva-kapali-alan-envanteri.json")

    def select_rwf(label, numbers):
        return [rwf[label][n] for n in numbers if rwf[label][n]["sha256"] not in blocked]

    def select_rwf_normal(*categories):
        collected = []
        for category in categories:
            for record in normals[category]["high"]:
                if record["has_publisher_fight_same_source"]:
                    continue
                clips = select_rwf(0, [record["number"]])
                for row in clips:
                    collected.append(dict(row, source_group=record["review_group"]))
        return collected

    def select_scfd(label, numbers):
        rows = [scfd[f'{"fi" if label else "nofi"}{n:03d}'] for n in numbers]
        return [dict(r, source_group=r["group"], sha256=r["sha"]) for r in rows]

    def select_ubi(label, numbers):
        return [ubi[label][n] for n in numbers]

    def select_ucf(numbers):
        rows = []
        for n in numbers:
            name = f"Fighting{n:03d}_x264.mp4"
            if name in ucf:
                raw = ucf[name]
                row = dict(id=f"UCF/{name}", source="UCF", split="publisher_timed_test", sha256=raw["sha256"],
                           intervals=raw["truth"], annotation="publisher_frames")
                if name in ucf_review:
                    reviewed = ucf_review[name]
                    start, stop = reviewed["source_clip_frames"]
                    row["source_crop_frames"] = [start, stop]
                    row["intervals"] = [[start + a for a in reviewed["event_frames"]]]
                    row["annotation"] = "reviewed_event_frames"
                rows.append(with_source(row, PREVIOUS / "ucf-fighting" / name, f"UCF/{name}", 1))
            else:
                raw = provisional[name]
                rows.append(with_source(dict(id=f"UCA/{name}", source="UCA", split="external_to_r3d18",
                    sha256=raw["sha256"], intervals=raw["intervals_frames"], annotation="reviewed_event_frames"),
                    PREVIOUS / raw["path"], f"UCF/{name}", 1))
        return rows

    def historical(source, split, label):
        return [with_source(dict(r, sha256=r["sha"]), project / "work" / r["path"], r["group"])
                for r in original if (r["source"], r["split"], r["label"]) == (source, split, label)]

    def select_airtlab(label):
        rows = historical("AIRTLab", "gecmis_karsilastirma", label)
        by_event = {}
        for row in rows:
            name = Path(row["full"]).stem
            match = re.fullmatch(r"(non-violent|violent)-cam([12])-(\d+)", name)
            if match:
                _, view, event = match.groups()
                if int(view) == 1 + (int(event) % 2):
                    by_event[event] = dict(row, view_group=f"AIRTLab/camera-{view}", staged=True)
        return [by_event[x] for x in sorted(by_event, key=int)]

    def select_meva():
        video_names = {r["path"]: r for r in meva["downloaded_indoor"]}
        rows = []
        used_cameras = set()
        for annotation in meva["annotated_normal_intervals"]:
            path, camera = annotation["path"], annotation["camera"]
            if camera not in {"G326", "G329", "G421"} or camera in used_cameras or annotation["label"] != "person_talks_to_person":
                continue
            start = annotation["start_frame"]
            row = dict(id=f"MEVA/{path}", source="MEVA", sha256=video_names[path]["sha256"],
                       split="external_to_r3d18", view_group=f"MEVA/{camera}", url=video_names[path]["source"],
                       source_crop_frames=[start, min(start + 210, annotation["end_frame"])])
            rows.append(with_source(row, PREVIOUS / "meva-adaylar" / path, f"MEVA/{path}", 0))
            used_cameras.add(camera)
        return rows

    aisle_positive = (select_rwf(1, [14, 39, 55]) + select_ubi(1, [7, 11]) + select_ucf([16, 24, 38])
                      + select_scfd(1, [77, 93, 128, 131, 133, 144, 145]))
    aisle_normal = (select_rwf_normal("retail") + select_ubi(0, [14, 17, 18, 22, 37, 39, 42, 46, 56])
                    + select_scfd(0, [10, 12, 13, 53, 54, 93, 94, 95, 99, 100, 101, 102, 103, 104, 109, 110, 117, 139, 142]))
    hall_positive = (select_rwf(1, [59, 80, 83, 105, 192]) + select_ubi(1, [12, 9]) + select_ucf([18, 33, 42])
                     + select_scfd(1, [3, 32, 73, 42]) + historical("CAVIAR", "son_test", 1))
    hall_normal = (select_rwf_normal("indoor_hall_lobby_passage") + select_rwf(0, [94])
                   + select_ubi(0, [3, 4, 19, 25, 34, 36, 40, 41, 45, 57, 82, 86])
                   + select_scfd(0, [1, 11, 30, 31, 32, 33, 137, 140, 141, 143, 144, 145, 147])
                   + select_meva() + historical("CAVIAR", "son_test", 0))
    open_positive = select_rwf(1, [38, 43, 74, 100, 123, 128, 147, 189]) + select_ubi(1, [3, 10, 13, 14]) + select_scfd(1, [78, 84, 85, 105, 122, 124, 140, 142])
    open_normal = (select_rwf_normal("open_parking", "street_open_vehicle")
                   + select_ubi(0, [6, 7, 8, 11, 24, 44, 58, 59, 60, 61, 62, 64, 66, 67, 69, 70, 71, 73, 75, 77, 79, 80, 81])
                   + select_scfd(0, [6, 7, 26, 29, 55, 56, 61, 92, 105, 106, 107, 108, 138]))

    categories = {
        "magaza_kasa": (aisle_positive, aisle_normal, 15),
        "kapali_gecis": (hall_positive, hall_normal, 15),
        "acik_sokak_arac": (open_positive, open_normal, 17),
        "kontrollu_oda": (select_airtlab(1), select_airtlab(0), 25),
    }
    used_sha, used_groups = set(), set()
    cohort, summary = [], {}
    for environment, (positives, negatives, desired) in categories.items():
        group_and_label = Counter()

        def pick(items, max_count):
            selected = []
            for item in items:
                group, checksum, label = item["source_group"], item["sha256"], item["label"]
                if item["id"] in REVIEW_EXCLUSIONS:
                    continue
                if checksum in fit_sha or group in fit_groups or checksum in used_sha or group in used_groups:
                    continue
                cap = 2 if item["source"] == "SCFD" and not label else 1
                if group_and_label[group, label] >= cap or group_and_label[group, 1 - label]:
                    continue
                selected.append(dict(
                    item, environment=environment, used_in_previous_clear_50=checksum in known,
                    staged=item.get("staged", False) or item["source"] == "CAVIAR",
                ))
                used_sha.add(checksum)
                group_and_label[group, label] += 1
                if len(selected) == max_count:
                    break
            return selected

        selected_pos = pick(positives, desired)
        selected_neg = pick(negatives, 50 - len(selected_pos))
        summary[environment] = dict(positive=len(selected_pos), normal=len(selected_neg), source_groups=len(group_and_label))
        cohort.extend(selected_pos + selected_neg)
        used_groups.update(group for group, _ in group_and_label)
    return cohort, summary


def materialize(row, workspace=HERE):
    source = Path(row["full"])
    if sha(source) != row["sha256"]:
        raise ValueError(f"Changed selected recording: {source}")
    cap = cv2.VideoCapture(str(source))
    try:
        fps, frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not frames or fps <= 0:
            raise ValueError(f"Cannot decode: {source}")
        events = row.get("intervals", []) if row["label"] else []
        marks = row.get("source_crop_frames")
        if marks:
            start, stop = marks
        elif events and row["source"] in {"UBI", "UCA", "UCF"}:
            a, b = events[0] if row["source"] == "UCA" else max(events, key=lambda pair: pair[1] - pair[0])
            start = max(0, a - round(1.2 * fps))
            stop = min(frames, b + round(1.2 * fps), start + round(10 * fps))
        elif not row["label"] and row["source"] == "UBI":
            center = frames // 2
            start, stop = max(0, center - round(3.5 * fps)), min(frames, center + round(3.5 * fps))
        else:
            start, stop = 0, frames
        clipped = start > 0 or stop < frames
        dest = workspace / "veri" / row["environment"]
        dest.mkdir(parents=True, exist_ok=True)
        suffix = ".mp4" if clipped else source.suffix.lower()
        target = dest / f"{row['key']}{suffix}"
        if clipped:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            writer = None
            try:
                for _ in range(start, stop):
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f"Source ended early while extracting {source}")
                    if writer is None:
                        h, w = frame.shape[:2]
                        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                        if not writer.isOpened():
                            raise ValueError(f"Cannot create {target}")
                    writer.write(frame)
            finally:
                if writer is not None:
                    writer.release()
        else:
            shutil.copyfile(source, target)
    finally:
        cap.release()
    probe = cv2.VideoCapture(str(target))
    try:
        output_fps = probe.get(cv2.CAP_PROP_FPS)
        output_frames = 0
        while probe.grab():
            output_frames += 1
    finally:
        probe.release()
    if not output_frames or output_fps <= 0 or clipped and output_frames != stop - start:
        raise ValueError(f"Invalid materialized clip: {target}")
    absolute_events = [(max(a, start), min(b, start + output_frames)) for a, b in events]
    labels = [[round((a - start) / output_fps, 6), round((b - start) / output_fps, 6)]
              for a, b in absolute_events if a < b]
    return dict(id=row["key"], path=target.relative_to(workspace).as_posix(), sha256=sha(target),
                source_video=source.name, source_id=row["id"], source_sha256=row["sha256"],
                source=row["source"], source_group=row["source_group"], source_split=row["split"],
                view_group=row.get("view_group", "CAVIAR/Grenoble" if row["source"] == "CAVIAR" else None),
                source_location=row.get("url"), environment=row["environment"], label=row["label"],
                staged=row["staged"], used_in_previous_clear_50=row["used_in_previous_clear_50"],
                source_frames=[start, start + output_frames], decoded_frames=output_frames, fps=output_fps,
                duration_s=round(output_frames / output_fps, 6), events_s=labels,
                timing_source=row.get("annotation", "publisher_frames") if labels else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--sayim", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows, summary = select(args.project)
    print(json.dumps(summary), flush=True)
    if args.sayim:
        return
    if any(x["positive"] + x["normal"] != 50 or not min(x["positive"], x["normal"]) for x in summary.values()):
        raise ValueError("Every cohort requires 50 reviewed clips and both classes.")
    records = []
    positions = Counter()
    for row in rows:
        env = row["environment"]
        positions[env] += 1
        records.append(materialize(dict(row, key=f"{env}-{positions[env]:02d}")))
        if len(records) % 25 == 0:
            print(f"Materialized {len(records)}/{len(rows)}", flush=True)
    save(HERE / "ortam-manifest.json", dict(
        protocol="Selection based on visual setting review, publisher class labels, source groups and overlap screening. No evaluation scores used. Sources are clustered by recording, and several older benchmark clips recur.",
        screen="RWF files with exact or flagged approximate historical overlap excluded. Records/known source groups marked fit were excluded. No identity metadata inferred for cameras without documented IDs.",
        summary=summary, records=records,
    ))


if __name__ == "__main__":
    main()
