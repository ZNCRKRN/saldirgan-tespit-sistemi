"""Build one fifty-clip dataset from explicitly reviewed new environment candidates."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ortam_hazirla import materialize
from ortam_olc import load, save


PRIOR = HERE.parent
PREVIEWS = HERE / "onizleme"
NEW_CATALOGS = {"otobus", "rwf-ek", "uca-yeme"}


def load_catalog(catalog, label):
    directory = PREVIEWS if catalog in NEW_CATALOGS else PRIOR / "onizleme"
    return {r.get("number", idx): r for idx, r in enumerate(load(directory / f"{catalog}-{label}.json"), 1)}


def existing_uca_fight():
    previous = PRIOR.parent / "yeni-kamera-verisi"
    file = previous / "uca-adaylar/Fighting026_x264.mp4"
    raw = next(r for r in load(previous / "incelenmis-kesitler.json")["records"] if r["path"].endswith(file.name))
    return dict(id=f"UCA/{file.stem}", source="UCA", split="external_to_r3d18", sha256=raw["sha256"],
                source_group=f"UCF/{file.name}", full=str(file), fps=30., label=1)


def apply_selection(raw, spec):
    row = dict(raw)
    label = spec["label"]
    if row["label"] != label:
        raise ValueError(f"Label mismatch in the reviewed selection: {row['id']}")
    if spec["catalog"] == "otobus":
        row.update(source="Bus Violence", staged=True, source_group=f"Bus Violence/clip-{row['id']}",
                   original_group_known=False, view_group=spec.get("view_group"))
    if spec["catalog"] == "uca-yeme":
        row["split"] = "external_to_r3d18"
    if "sha256" not in row:
        row["sha256"] = row["sha"]
    if "source_group" not in row:
        row["source_group"] = row["group"]
    if crop := spec.get("crop_s"):
        row["source_crop_frames"] = [round(s * row["fps"]) for s in crop]
    if intervals := spec.get("events_s"):
        row["intervals"] = [[round(s * row["fps"]) for s in pair] for pair in intervals]
        row["annotation"] = "visual_review_with_publisher_timing"
    return row


def audit_hashes(path):
    return {r["sha256"] for r in load(path)["records"] if r["exact_split"] or r["matches"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("--inventory", action="store_true")
    args = parser.parse_args()
    selection = load(args.selection)
    env = selection["environment"]
    proposed = selection["clips"]
    target = {int(k): v for k, v in selection["target"].items()}
    if set(target) != {0, 1} or sum(target.values()) != 50 or not min(target.values()):
        raise ValueError("A new environment must contain 50 clips with both classes.")
    old = load(PRIOR / "ortam-manifest.json")["records"]
    history = args.project / "kumulatif-ogrenme/ml/veri/egitim_ayrimi_v1.jsonl"
    fit = [r for r in map(json.loads, history.read_text(encoding="utf-8").splitlines()) if r["split"] == "egitim"]
    seen_hashes = {r["source_sha256"] for r in old} | {r["sha"] for r in fit}
    seen_groups = {r["source_group"] for r in old} | {r["group"] for r in fit}
    catalogs = {(name, label): load_catalog(name, label) for name, label in {
        (r["catalog"], r["label"]) for r in proposed if r["catalog"] != "uca026"
    }}
    audit_files = {
        "rwf": PRIOR / "rwf-benzerlik.json", "rwf-ek": HERE / "rwf-ek-benzerlik.json",
        "uca-yeme": HERE / "uca-yeme-benzerlik.json",
    }
    guards = {name: audit_hashes(audit_files[name]) for name, _ in catalogs if name in audit_files}
    accepted, rejected = [], []
    counts = Counter()
    for spec in proposed:
        name, label = spec["catalog"], spec["label"]
        if counts[label] >= target[label]:
            continue
        raw = existing_uca_fight() if name == "uca026" else catalogs[name, label][spec["number"]]
        row = apply_selection(raw, spec)
        checksum, group = row["sha256"], row["source_group"]
        if checksum in seen_hashes or group in seen_groups or checksum in guards.get(name, set()):
            rejected.append(dict(id=row["id"], reason="prior cohort, training or visual-overlap group"))
            continue
        seen_hashes.add(checksum)
        seen_groups.add(group)
        counts[label] += 1
        accepted.append(dict(row, environment=env, staged=row.get("staged", False), used_in_previous_clear_50=False,
                             review_notes=spec.get("review_notes"), selector=spec))
    print(dict(counts), "rejected", rejected, flush=True)
    if args.inventory:
        return
    if counts != target:
        raise ValueError(f"Only {len(accepted)} eligible clips in {env}; expected {target}.")
    cv2.setNumThreads(1)
    records = []
    for idx, row in enumerate(accepted, 1):
        processed = materialize(dict(row, key=f"{env}-{idx:02d}"), workspace=HERE)
        records.append(dict(processed, original_group_known=row.get("original_group_known", True),
                            review_notes=row["review_notes"], archive_member=row.get("archive_member")))
    save(HERE / f"{env}-manifest.json", dict(
        protocol=selection["protocol"], prior_manifest_scope="Existing 200 and training IDs excluded when identifiable.",
        selection_file=str(args.selection.relative_to(HERE) if args.selection.is_relative_to(HERE) else args.selection),
        counts=dict(counts), source_counts=dict(Counter(r["source"] for r in records)),
        overlap_rejections=rejected, records=records,
    ))


if __name__ == "__main__":
    main()
