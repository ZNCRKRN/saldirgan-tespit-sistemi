"""Prepare reviewed onset and normal windows for the fixed-control pilot."""

import argparse
import json
from pathlib import Path
import sys

import cv2

from baslangic_verisi_hazirla import excluded, protected, ubi_source
from r3d_baslangic_egitimi import HERE, focus_factors, read, sha
from r3d_baslangic_son_blok import write_json


REVIEWED_ONSETS = [
    ("F_56_0_0_0_0", 1781, "Close physical contact in a crowded entrance"),
    ("F_142_0_0_0_0", 280, "Physical contact behind a shop counter"),
    ("F_155_0_0_1_0", 113, "Close altercation in a busy indoor space"),
]
REVIEWED_NORMALS = [
    ("N_249_0_0_1_0", 3011, "elevator", "Passengers move and exit in close proximity"),
    ("N_273_0_0_1_0", 1872, "restaurant", "Diners and routine movement in a crowded room"),
    ("N_264_0_0_1_0", 3124, "shop", "Routine movement around a narrow counter"),
    ("N_269_0_0_1_0", 16560, "shop", "A worker handles products in a narrow aisle"),
    ("N_50_0_0_1_0", 48, "restaurant", "People cross in front of the counter"),
    ("N_7_0_0_1_0", 6864, "shop", "A seated group around a counter"),
    ("N_323_0_0_1_0", 173, "restaurant", "Staff and a customer stand at the register"),
    ("N_252_0_0_1_0", 370, "shop", "Customers queue in a narrow brightly lit shop"),
    ("N_250_0_0_1_0", 1354, "office_reception", "People pass objects at close range"),
    ("N_384_0_0_1_0", 2458, "vehicle_interior", "Passengers move in a narrow and dim cabin"),
    ("N_520_0_0_1_0", 427, "vehicle_interior", "Passengers board a brightly lit bus"),
]


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo / "ml"))
    from kare_etiketli_zaman import roles

    cv2.setNumThreads(1)
    data = repo / "ml/veri"
    split_path = data / "egitim_ayrimi_v1.jsonl"
    rows = {r["id"]: r for r in jsonl(split_path) if r["source"] == "UBI"}
    metadata = {r["dosya"]: r for r in jsonl(data / "ubi_adaylar.jsonl")}
    related = read(data / "ubi_benzerlik_kontrolu.json")["olasi_eslesmeler"]
    split = roles([r for r in rows.values() if r["indoor_fixed"]])
    hashes, names = protected()
    reserved = {
        r["id"] for r in rows.values() if excluded(r, hashes, names) or r["split"] != "egitim"
    }
    reserved.update(r["id"] for key in ("calibration", "validation") for r in split[key])
    reserved.add("UBI_FIGHTS/normal/N_20_0_0_1_0.mp4")
    groups = {rows[identity]["group"] for identity in reserved if identity in rows}
    control = read(HERE / "r3d-baslangic-cok-kamera-egitimi-sonuclari.json")["training"]
    local_path = HERE / "baslangic-verisi-manifest.json"
    local = read(local_path)
    local_sha = sha(local_path)
    if (local_sha != control["additional_manifest_sha256"]
            or local["records"] != control["additional_sources"]
            or sha(split_path) != local["base_split_sha256"]):
        raise ValueError("The fixed control training sources changed.")
    fit_sources = control["sources"] + local["records"]
    used_ids = {r["id"] for r in fit_sources}
    used_hashes = hashes | {r["sha"] for r in fit_sources}
    groups.update(r["group"] for r in fit_sources)
    focus = [
        dict(id=f"UBI_FIGHTS/fight/{stem}.mp4", onset_frame=frame, review=note)
        for stem, frame, note in REVIEWED_ONSETS
    ]
    inventory = dict(local_inventory_sha256=local_sha, focused_pair_weight=4.0, focus_onsets=focus)
    focus_factors(inventory, control["sources"])
    additions, dropped = [], []
    for stem, start, setting, note in REVIEWED_NORMALS:
        identity = f"UBI_FIGHTS/normal/{stem}.mp4"
        row = rows[identity]
        has_related_source = any(
            identity in pair and any(other in reserved or other in used_ids for other in pair)
            for pair in related
        )
        if (identity in reserved or row["sha"] in used_hashes or row["group"] in groups
                or has_related_source or not row["indoor_fixed"] or row["label"]):
            dropped.append(dict(id=identity, reason="Reserved, related, used, or ineligible recording"))
            continue
        item = ubi_source(row, metadata[identity], repo.parent)
        if not 0 <= start <= item["frames"] - item["span"]:
            raise ValueError(f"Normal window is outside its recording: {identity}")
        item.update(setting=setting, replay_starts=[start])
        additions.append(item)
        used_ids.add(identity)
        used_hashes.add(row["sha"])
        groups.add(row["group"])
    if not additions:
        raise ValueError("No reviewed normal windows passed source checks.")
    notes = {f"UBI_FIGHTS/normal/{stem}.mp4": note for stem, _, _, note in REVIEWED_NORMALS}
    inventory.update(
        records=local["records"] + additions,
        normal_review={r["id"]: notes[r["id"]] for r in additions},
        withheld_by_visual_review={
            "UBI_FIGHTS/normal/N_20_0_0_1_0.mp4": "Possible shared vehicle footage with held-out N_253"
        },
        dropped=dropped,
    )
    path = HERE / "hedefli-kesitler-manifest.json"
    write_json(path, inventory)
    print(f"{len(focus)} reviewed onsets, {len(additions)} new normal windows, {len(dropped)} excluded candidates")


if __name__ == "__main__":
    main()
