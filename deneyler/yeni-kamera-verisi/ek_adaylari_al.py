"""Acquire additional publisher-labelled camera candidates for visual review."""

import hashlib
import json
from pathlib import Path
import re
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile

from kaynaklari_al import HERE, MEVA_ROOT, UCF_ZIP, RemoteArchive, request, save


FIGHT_IDS = (2, 10, 16, 23, 24, 26, 29, 32, 37, 38)
MEVA_CAMERAS = ("G421", "G423", "G436", "G476", "G326", "G329")
MEVA_S3 = "https://mevadata-public-01.s3.amazonaws.com"
MEVA_GIT = "https://gitlab.kitware.com/api/v4/projects/meva%2Fmeva-data-repo/repository/tree"
MEVA_ANNOTATIONS = "annotation/DIVA-phase-2/MEVA/kitware"


def metadata(path, content):
    return dict(path=path.name, size=len(content), sha256=hashlib.sha256(content).hexdigest())


def uca():
    labels = json.loads((HERE / "uca-egitim.json").read_bytes())
    official = json.loads((HERE / "ucf-resmi-test-manifest.json").read_bytes())
    reserved = {r["path"] for r in official["records"]}
    names = [f"Fighting{i:03d}_x264" for i in FIGHT_IDS]
    archive_rows = json.loads((HERE / "ucf-fighting-arsiv-listesi.json").read_bytes())
    members = {r["name"]: r["member"] for r in archive_rows}
    dest = HERE / "uca-adaylar"
    dest.mkdir(exist_ok=True)
    records = []
    with RemoteArchive(UCF_ZIP) as remote, ZipFile(remote) as archive:
        for name in names:
            filename = name + ".mp4"
            if filename in reserved:
                raise ValueError("A locked UCF time-annotation test video entered the candidate batch.")
            member = members[filename]
            path = dest / filename
            info = archive.getinfo(member)
            if path.exists():
                data = path.read_bytes()
                from zlib import crc32
                if len(data) != info.file_size or crc32(data) != info.CRC:
                    raise ValueError(f"Previously downloaded ZIP member changed: {filename}")
            else:
                data = archive.read(info)
                save(path, data)
            events = [list(interval) for interval, sentence in zip(labels[name]["timestamps"], labels[name]["sentences"], strict=True)
                      if re.search(r"\b(fight(?:s|ing)?|punch(?:es|ed|ing)?|kick(?:s|ed|ing)?|attack(?:s|ed|ing)?|brawl|struggle)\b", sentence, re.I)]
            records.append(dict(**metadata(path, data), archive_member=member,
                                 described_intervals_seconds=events,
                                 purpose="Review before assigning physical-fight labels."))
            print("UCA candidate", filename, len(data), len(events), flush=True)
    save(HERE / "uca-aday-manifest.json", json.dumps(dict(records=records), indent=2).encode())


def meva():
    names = (HERE / "meva-etiketli-kamera-listesi.txt").read_text(encoding="utf-8").splitlines()[2:]
    dest = HERE / "meva-adaylar"
    dest.mkdir(exist_ok=True)
    records = []
    budget = 530_000_000
    catalog = {}
    for camera in MEVA_CAMERAS:
        candidates = [s for s in names if s.endswith("." + camera)]
        ranked = []
        for stem in candidates[:3]:
            date, start, *_ = stem.split(".")
            hour = start[:2]
            folder = f"{MEVA_ANNOTATIONS}/{date}/{hour}"
            if folder not in catalog:
                link = f"{MEVA_GIT}?path={quote(folder, safe='')}&per_page=100"
                try:
                    catalog[folder] = json.loads(request(link, 1_000_000)[0])
                except (OSError, ValueError):
                    catalog[folder] = []
            annotations = [r["path"] for r in catalog[folder] if r["type"] == "blob"
                           and r["name"].startswith(stem) and ".activities." in r["name"]]
            data = b""
            if annotations:
                data, _ = request(MEVA_ROOT + "/" + quote(annotations[0], safe="/"), 500_000)
            hits = [
                label for label in ("person_embraces_person", "hand_interacts_with_person", "person_talks_to_person",
                                   "person_transfers_object", "person_stands_up", "person_sits_down")
                if label.encode() in data
            ]
            ranked.append((len(hits), stem, date, hour, data, hits))
        for _, stem, date, hour, labels, hits in sorted(ranked, key=lambda r: -r[0]):
            key = f"drops-123-r13/{date}/{hour}/{stem}.r13.avi"
            url = f"{MEVA_S3}/{key}"
            try:
                with urlopen(Request(url, method="HEAD"), timeout=20) as response:
                    size = int(response.headers["Content-Length"])
            except (HTTPError, OSError):
                continue
            if not 5_000_000 <= size <= min(budget, 160_000_000):
                continue
            path = dest / (stem + ".r13.avi")
            content = path.read_bytes() if path.exists() else request(url, size)[0]
            if len(content) != size:
                raise ValueError(f"MEVA byte count mismatch: {stem}")
            if not path.exists():
                save(path, content)
            if labels:
                save(dest / (stem + ".activities.yml"), labels)
            budget -= size
            records.append(dict(**metadata(path, content), source=url, camera=camera, activities=hits,
                                 purpose="Check setting and complete normal-video label before evaluation."))
            print("MEVA camera", camera, size, hits, flush=True)
            break
    save(HERE / "meva-aday-manifest.json",
         json.dumps(dict(license="https://mevadata.org/resources/MEVA-data-license.txt", records=records), indent=2).encode())


if __name__ == "__main__":
    uca()
    meva()
