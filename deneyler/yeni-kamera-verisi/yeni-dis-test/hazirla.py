"""Add previously untested RWF validation source groups to the fresh CCTV test."""

import json
from pathlib import Path
import random
import re
import subprocess

import cv2

from kaynak import HERE, REPO, SEED, TEST_SIZE, digest, existing_sources, recording_id, write_json


EXPERIMENTS = REPO / "deneyler"
RWF = EXPERIMENTS / "ortam-testi"
HASH = re.compile(rb"\b[a-f0-9]{64}\b")


def load(path):
    return json.loads(path.read_bytes())


def historic_groups(inventory):
    tested = [RWF / "ortam-manifest.json", RWF / "ek-ortamlar/yeme_icme_servis-manifest.json",
              RWF / "ek-ortamlar/otobus_ici-manifest.json"]
    archive = EXPERIMENTS / "yeni-kamera-verisi"
    tested += list((archive / "bagimsiz-100-kamera").glob("*sonuclari.json"))
    tested += list((archive / "ortak-100-alarm").glob("*.json"))
    tested += [archive / "bagimsiz-100-kamera/kapanis-100-manifest.json"]
    tested += [p for p in archive.glob("*.json") if any(term in p.name for term in ("sonuclari", "egitim"))]
    known = [path.read_bytes() for path in tested]
    known += [subprocess.check_output(["git", "show", "4dbea2c:ml/veri/egitim_ayrimi_v1.jsonl"], cwd=REPO)]
    blocked = {item.decode() for data in known for item in HASH.findall(data)}
    blocked_groups = {row["source_group"] for row in inventory if row["sha256"] in blocked
                      or any(Path(row["path"]).name.encode() in data for data in known)}
    return blocked, blocked_groups


def rwf_records(fights, normals):
    inventory = load(RWF / "rwf-indirme.json")["records"]
    extra = RWF / "ek-ortamlar"
    additional = load(extra / "rwf-ek-indirme.json")["records"]
    prior_hashes, groups = historic_groups(inventory + additional)
    decks = [(RWF, inventory, "rwf-benzerlik.json", "rwf_new_validation"),
             (extra, additional, "rwf-ek-benzerlik.json", "rwf_new_external")]
    targets = {1: fights, 0: normals}
    for directory, rows, audit, cohort in decks:
        allowed = {row["sha256"] for row in load(directory / audit)["records"]
                   if not row["exact_split"] and not row["matches"]}
        random.Random(SEED).shuffle(rows)
        for item in rows:
            label = item["label"]
            group = item["source_group"]
            checksum = item["sha256"]
            if targets[label] <= 0 or checksum not in allowed or checksum in prior_hashes or group in groups:
                continue
            path = RWF / item["path"]
            if digest(path) != checksum:
                raise ValueError(f"RWF source hash changed: {path}")
            cap = cv2.VideoCapture(str(path))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            finally:
                cap.release()
            if not fps or frames < 4.5 * fps:
                continue
            groups.add(group)
            targets[label] -= 1
            yield dict(item, id=path.stem, source_path=item["path"], fps=fps, source_frames=frames,
                       path=path.relative_to(RWF).as_posix(), frames=[0, frames], events=[], root="rwf", cohort=cohort)
    if any(targets.values()):
        raise ValueError(f"Insufficient fresh RWF recordings for target: {targets}")


def main():
    ashen = load(HERE / "ashen-manifest.json")
    used_names, used_hashes = existing_sources()
    external, excluded = [], []
    for row in ashen["records"]:
        if recording_id(row["id"]) in used_names or row["sha256"] in used_hashes:
            excluded.append(row["id"])
        else:
            external.append(dict(row, root="fresh", cohort="ashen_timed"))
    fight_count = sum(row["label"] for row in external)
    target_fights = 30
    supplemental = list(rwf_records(target_fights - fight_count, TEST_SIZE - target_fights - len(external) + fight_count))
    selected = external + supplemental
    assert len(selected) == TEST_SIZE and len({row["sha256"] for row in selected}) == TEST_SIZE
    write_json(HERE / "test-manifest.json", dict(sources=[ashen["source"], "https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection"],
                                               ashen_revision=ashen["revision"], ashen_alias_exclusions=excluded,
                                               seed=SEED, records=selected))
    print(f"Frozen {len(selected)} videos: {len(external)} ASHEN + {len(supplemental)} previously untested RWF", flush=True)


if __name__ == "__main__":
    main()
