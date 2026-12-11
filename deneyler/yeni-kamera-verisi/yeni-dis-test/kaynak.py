"""Freeze a fresh ASHEN CCTV benchmark using publisher frame annotations."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import time

import cv2
import requests


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DATASET = "dead4556/ASHEN-Dataset"
ORIGIN = f"https://huggingface.co/datasets/{DATASET}"
FILES = HERE / "videolar"
SPLITS = "splits_v2_native"
SEED = 22091211
TEST_SIZE = 100
NORMAL_SPAN_S = 30
IDENTIFIER = re.compile(r"(?<![a-z0-9])(?:Fighting\d{3}|Normal_Videos_?\d{3})(?![a-z0-9])", re.I)
HASH = re.compile(rb"\b[a-f0-9]{64}\b")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def recording_id(name):
    match = IDENTIFIER.search(name)
    return match.group().replace("_", "").lower() if match else None


def existing_sources():
    roots = [REPO / "deneyler", REPO / "ml/veri"]
    names, hashes = set(), set()
    for root in roots:
        for path in root.rglob("*"):
            if path.is_dir() or path.is_relative_to(HERE):
                continue
            names.update(map(recording_id, IDENTIFIER.findall(path.stem)))
            hashes.update(item.decode() for item in HASH.findall(path.stem.encode()))
            if path.suffix in {".json", ".jsonl"} and path.stat().st_size < 12_000_000:
                data = path.read_bytes()
                hashes.update(item.decode() for item in HASH.findall(data))
                if not any(word in path.stem for word in ("indirilen", "indirme", "aday", "kaynak-denetimi")):
                    names.update(map(recording_id, IDENTIFIER.findall(data.decode("utf-8", errors="replace"))))
    training = subprocess.check_output(["git", "show", "4dbea2c:ml/veri/egitim_ayrimi_v1.jsonl"], cwd=REPO)
    hashes.update(item.decode() for item in HASH.findall(training))
    names.update(map(recording_id, IDENTIFIER.findall(training.decode("utf-8"))))
    return names, hashes


def fetch(url, **kwargs):
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=(15, 45), **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def get_file(revision, path, lfs):
    target = FILES / Path(path).name
    if target.exists() and digest(target) == lfs["oid"]:
        return target
    tmp = target.with_suffix(".part")
    url = f"{ORIGIN}/resolve/{revision}/{path}?download=true"
    with fetch(url, stream=True) as response, tmp.open("wb") as stream:
        for chunk in response.iter_content(chunk_size=256 * 1024):
            stream.write(chunk)
    if tmp.stat().st_size != lfs["size"] or digest(tmp) != lfs["oid"]:
        raise ValueError(f"The downloaded file differs from the source: {path}")
    tmp.replace(target)
    return target


def manifest_row(revision, path, lfs, bounds):
    target = get_file(revision, path, lfs)
    cap = cv2.VideoCapture(str(target), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {target}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if not math.isfinite(fps) or fps <= 0 or count < 2 * fps:
        raise ValueError(f"Invalid or too short {target}")
    first, stop = 0, count
    if bounds:
        if any(not 0 <= start < end <= count + 1 for start, end in bounds):
            raise ValueError(f"Annotation outside clip: {path} {bounds} {count}")
        first = max(0, min(start for start, _ in bounds) - round(5 * fps))
        stop = min(count, max(end for _, end in bounds) + round(5 * fps))
    elif count > round(NORMAL_SPAN_S * fps):
        span = round(NORMAL_SPAN_S * fps)
        first = int(lfs["oid"][:12], 16) % (count - span + 1)
        stop = first + span
    events = [[(start - first) / fps, (min(end, count) - first) / fps] for start, end in bounds]
    return dict(id=target.stem, source_path=path, path=target.relative_to(HERE).as_posix(),
                sha256=lfs["oid"], fps=fps, source_frames=count, frames=[first, stop],
                label=int(bool(bounds)), events=events, source_event_frames=bounds)


def main():
    existing_names, existing_hashes = existing_sources()
    api = f"https://huggingface.co/api/datasets/{DATASET}"
    revision = fetch(api).json()["sha"]
    print(f"Source revision {revision}; historical IDs {len(existing_names)}", flush=True)

    def metadata(file):
        return fetch(f"{ORIGIN}/resolve/{revision}/{SPLITS}/{file}").text

    def tree(folder):
        url = f"{api}/tree/{revision}/{folder}"
        result = {}
        while url:
            response = fetch(url)
            result.update({row["path"]: row["lfs"] for row in response.json()
                           if row["type"] == "file" and row["path"].endswith(".mp4")})
            url = response.links.get("next", {}).get("url")
        return result

    lists = [metadata(name).splitlines() for name in ("test_anomaly_Fighting.txt", "test_normal.txt")]
    annotation = {}
    for row in metadata("Temporal_Anomaly_Annotation_for_Testing_Videos.txt").splitlines():
        name, category, *points = row.split()
        if category == "Fighting":
            numbers = list(map(int, points))
            annotation[name] = [[a, b] for a, b in zip(numbers[::2], numbers[1::2], strict=True) if 0 <= a < b]
    index = tree("anomaly/Fighting") | tree("normal/train") | tree("normal/test")
    skipped = {"historical_overlap": [], "missing_or_unlabelled": [], "download_or_metadata_error": []}
    seen = set(existing_hashes)

    def candidates(paths, label):
        selected = []
        for path in paths:
            video = Path(path.strip()).with_suffix(".mp4").as_posix()
            name = Path(video).name
            lfs = index.get(video)
            bounds = annotation.get(name, []) if label else []
            if lfs is None or (label and not bounds):
                skipped["missing_or_unlabelled"].append(video)
            elif recording_id(name) in existing_names or lfs["oid"] in seen:
                skipped["historical_overlap"].append(video)
            else:
                seen.add(lfs["oid"])
                selected.append((video, lfs, bounds))
        return selected

    positive = candidates(lists[0], 1)
    normal = candidates(lists[1], 0)
    random.Random(SEED).shuffle(normal)
    FILES.mkdir(exist_ok=True)
    print(f"Eligible new videos before download: {len(positive)} fighting, {len(normal)} normal", flush=True)

    def materialize(group, goal):
        verified = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            while group and len(verified) < goal:
                batch, group = group[:goal - len(verified)], group[goal - len(verified):]
                tasks = [(path, pool.submit(manifest_row, revision, path, info, bounds))
                         for path, info, bounds in batch]
                for path, future in tasks:
                    try:
                        verified.append(future.result())
                        if len(verified) % 10 == 0:
                            print(f"Verified {len(verified)}/{goal}: {path}", flush=True)
                    except (ValueError, requests.RequestException) as error:
                        skipped["download_or_metadata_error"].append(dict(path=path, reason=type(error).__name__))
                        print(f"Excluded {path}: {type(error).__name__}", flush=True)
        return verified

    fights = materialize(positive, len(positive))
    normals = materialize(normal, TEST_SIZE - len(fights))
    if not fights or not normals:
        raise ValueError(f"Both classes are required: {len(fights)} fighting, {len(normals)} normal")
    output = HERE / "ashen-manifest.json"
    write_json(output, dict(source=ORIGIN, revision=revision, source_split="native_test",
                            normal_span_seconds=NORMAL_SPAN_S, requested_video_count=TEST_SIZE,
                            seed=SEED, exclusions=skipped, records=fights + normals))
    print(f"Manifest frozen: {len(fights)} fighting and {len(normals)} normal", flush=True)


if __name__ == "__main__":
    main()
