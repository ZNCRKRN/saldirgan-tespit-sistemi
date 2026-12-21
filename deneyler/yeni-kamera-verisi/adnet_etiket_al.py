"""Retrieve ADNet metadata or a bounded set of additional labelled recordings."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json

from kaynaklari_al import HERE, RemoteArchive, request, save


URL = "https://drive.usercontent.google.com/download?id=1TnzMzk3TiHJHVsJmqQhzJXvNqml4MijB&export=download&confirm=t"
SUFFIXES = {".txt", ".csv", ".json", ".xlsx", ".xml", ".mat"}
VIDEO_BUDGET = 155_000_000


class BufferedArchive(RemoteArchive):
    def __init__(self, size, buffers):
        self.url = URL
        self.size = size
        self.position = 0
        self.buffers = buffers

    def read(self, size=-1):
        count = min(self.size - self.position, size) if size >= 0 else self.size - self.position
        for start, data in self.buffers:
            offset = self.position - start
            if 0 <= offset <= len(data) and offset + count <= len(data):
                self.position += count
                return data[offset:offset + count]
        return super().read(size)


def metadata():
    destination = HERE / "adnet-etiketler"
    destination.mkdir(exist_ok=True)
    with RemoteArchive(URL) as remote, ZipFile(remote) as archive:
        members = archive.infolist()
        matching = [entry for entry in members
                    if Path(entry.filename).suffix.lower() in SUFFIXES
                    and not entry.filename.startswith("__MACOSX/")]
        if not matching or sum(entry.file_size for entry in matching) > 8_000_000:
            raise ValueError("Unexpected annotation archive layout or size.")
        records = []
        for entry in matching:
            name = Path(entry.filename).name
            if any(row["path"] == name for row in records):
                raise ValueError(f"Duplicate archive basename: {name}")
            content = archive.read(entry)
            save(destination / name, content)
            records.append({"path": name, "member": entry.filename, "bytes": len(content),
                            "sha256": hashlib.sha256(content).hexdigest()})
            print(entry.filename, len(content), flush=True)
        video = [{"member": e.filename, "bytes": e.file_size}
                 for e in members if "fight" in e.filename.lower() and Path(e.filename).suffix.lower() == ".mp4"]
        save(destination / "arsiv-manifest.json",
             json.dumps({"source": URL, "archive_bytes": remote.size, "annotations": records,
                         "fighting_members": video}, indent=2).encode("utf-8"))


def fighting_candidates():
    catalog = HERE / "adnet-etiketler"
    manifest = json.loads((catalog / "arsiv-manifest.json").read_bytes())
    train = json.loads((catalog / "train.json").read_bytes())
    test = json.loads((catalog / "test.json").read_bytes())
    entries = []
    for item in manifest["fighting_members"]:
        name = Path(item["member"]).name
        key = f"Fighting/{name}"
        intervals = train.get(key, [])
        if key in test or int(name[8:11]) <= 50:
            continue
        usable = [(v["start"], v["end"]) for v in intervals
                  if v["start"] >= 2 and v["end"] - v["start"] >= 2]
        if usable:
            entries.append((item, name, usable))
    dest = HERE / "adnet-adaylar"
    dest.mkdir(exist_ok=True)
    records = []
    remaining = VIDEO_BUDGET
    with RemoteArchive(URL) as remote, ZipFile(remote) as archive:
        size = remote.size
        work = []
        for item, name, intervals in sorted(entries, key=lambda row: row[0]["bytes"]):
            if item["bytes"] > remaining:
                continue
            member = archive.getinfo(item["member"])
            remaining -= item["bytes"]
            work.append((member, name, intervals))

    footer_start = max(0, size - 1_000_000)
    footer, total = request(URL, size - footer_start, (footer_start, size - 1))
    if total != size:
        raise ValueError("Remote ZIP size changed.")

    def fetch(item):
        member, name, intervals = item
        path = dest / name
        if path.is_file():
            from zlib import crc32
            data = path.read_bytes()
            if crc32(data) != member.CRC:
                raise ValueError(f"Local source differs from the publisher archive: {name}")
        else:
            start = member.header_offset
            end = min(size - 1, start + 131_102 + member.compress_size)
            block, total_bytes = request(URL, end - start + 1, (start, end))
            if total_bytes != size:
                raise ValueError("Remote ZIP size changed.")
            buffers = [(footer_start, footer), (start, block)]
            with BufferedArchive(size, buffers) as remote, ZipFile(remote) as archive:
                data = archive.read(member.filename)
            save(path, data)
        if len(data) != member.file_size:
            raise ValueError(f"Unexpected extracted video length: {name}")
        return {"path": name, "member": member.filename, "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(), "intervals_s": intervals}

    with ThreadPoolExecutor(max_workers=4) as workers:
        futures = [workers.submit(fetch, item) for item in work]
        for future in as_completed(futures):
            row = future.result()
            records.append(row)
            save(catalog / "aday-manifest.json",
                 json.dumps({"source": URL, "records": sorted(records, key=lambda r: r["path"])},
                            indent=2).encode("utf-8"))
            print(row["path"], row["bytes"], row["intervals_s"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fights", action="store_true")
    if parser.parse_args().fights:
        fighting_candidates()
    else:
        metadata()


if __name__ == "__main__":
    main()
