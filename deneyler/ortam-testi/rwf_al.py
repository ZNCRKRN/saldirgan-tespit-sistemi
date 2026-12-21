"""Acquire validation or a source-disjoint scene-search sample from the RWF mirror."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import PurePosixPath
import re
import subprocess
from urllib.parse import quote

from ortam_olc import HERE, load, save, sha


REPOSITORY = "A1mal/RWF-2000-Dataset"
REVISION = "643fe417947d4265fcfaef407332468709728aa8"
FOLDER = "data/RWF-2000 Sliced"
DEST = HERE / "indirilen/rwf"
CURL = ["curl.exe", "--fail", "--location", "--silent", "--show-error", "--retry", "3", "--retry-all-errors",
        "--retry-delay", "1", "--max-time", "45"]


def list_class(label, split):
    directory = f"{FOLDER}/{split}/{label}"
    url = f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}/{quote(directory)}?limit=1000"
    proc = subprocess.run([*CURL, url], capture_output=True, check=True)
    items = [r for r in json.loads(proc.stdout) if r["type"] == "file"]
    expected = {"val": 200, "train": 800}[split]
    if len(items) != expected:
        raise ValueError(f"Expected {expected} {split} entries in {label}; got {len(items)}")
    for item in items:
        path = PurePosixPath(item["path"])
        if str(path.parent) != directory:
            raise ValueError(f"Unexpected RWF directory: {path}")
        if not re.fullmatch(r"[A-Za-z0-9_-]+\.avi", path.name) or not 1_000 < item["size"] < 14_000_000:
            if split == "train":
                continue
            raise ValueError(f"Unexpected validation file: {path}")
        yield item, label


def source_group(item):
    return PurePosixPath(item["path"]).stem.rsplit("_", 1)[0]


def additional_entries():
    blocked = {r["source_group"].rsplit("/", 1)[-1] for r in load(HERE / "rwf-indirme.json")["records"]}
    for label, budget in (("Fight", 225), ("NonFight", 320)):
        items = sorted(list_class(label, "train"), key=lambda row: hashlib.sha256(
            ("environment-v2/" + row[0]["path"]).encode()).digest())
        accepted = 0
        for item, directory in items:
            group = source_group(item)
            if group in blocked:
                continue
            blocked.add(group)
            yield item, directory
            accepted += 1
            if accepted >= budget:
                break


def download(entry, dest, split):
    item, label = entry
    name = PurePosixPath(item["path"]).name
    target = dest / label / name
    target.parent.mkdir(parents=True, exist_ok=True)
    lfs_sha = item.get("lfs", {}).get("oid")

    def verified(path):
        return path.exists() and path.stat().st_size == item["size"] and (not lfs_sha or sha(path) == lfs_sha)

    url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{quote(item['path'])}"
    if not verified(target):
        tmp = target.with_suffix(".part")
        result = subprocess.run([*CURL, "--output", str(tmp), url], capture_output=True)
        if result.returncode or not verified(tmp):
            raise OSError(f"{label}/{name}: {result.stderr.decode(errors='replace').strip()}")
        tmp.replace(target)
    return dict(path=target.relative_to(HERE).as_posix(), source="RWF-2000", split=split,
                source_group=f"RWF-2000/{source_group(item)}", label=int(label == "Fight"), sha256=sha(target), url=url)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--additional-scenes", action="store_true")
    args = parser.parse_args()
    if args.additional_scenes:
        extra = HERE / "ek-ortamlar"
        dest, output, split = extra / "indirilen/rwf-train", extra / "rwf-ek-indirme.json", "publisher_train_external_to_r3d18"
        entries = list(additional_entries())
    else:
        dest, output, split = DEST, HERE / "rwf-indirme.json", "publisher_validation"
        entries = [*list_class("Fight", "val"), *list_class("NonFight", "val")]
    print(f"RWF {split}: {len(entries)} clips", flush=True)
    results, failures = [], []
    with ThreadPoolExecutor(max_workers=12) as executor:
        for i, future in enumerate(as_completed(executor.submit(download, entry, dest, split) for entry in entries), 1):
            try:
                results.append(future.result())
            except OSError as error:
                failures.append(str(error))
            if i % 25 == 0:
                print(f"RWF {i}/{len(entries)}, {len(results)} verified", flush=True)
    save(output, dict(
        repository=REPOSITORY, revision=REVISION, records=sorted(results, key=lambda r: r["path"]), failures=failures,
    ))
    if failures:
        raise SystemExit(f"{len(failures)} videos failed. Re-run to retry only unverified entries.")


if __name__ == "__main__":
    main()
