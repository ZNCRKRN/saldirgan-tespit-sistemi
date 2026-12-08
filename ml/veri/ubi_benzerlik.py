"""Screen UBI within the archive and against earlier data using sampled pHashes."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

from rlvs_benzerlik import sample


HERE = Path(__file__).resolve().parent


def rows(name):
    return [json.loads(line) for line in (HERE / name).read_text(encoding="utf8").splitlines()]


def scan(work):
    cache = work / "veri/parmakizleri"
    records = []
    for row in rows("envanter.jsonl"):
        records.append((row["id"], row["sha256"]))
    for row in rows("rlvs_adaylar.jsonl"):
        if row["status"] == "aday":
            records.append(("RLVS/" + row["files"][0], row["sha256"]))
    frames = {name: json.loads((cache / (sha + ".json")).read_text()) for name, sha in records}
    base = work / "veri/ubi-fights"
    candidates = [r for r in rows("ubi_adaylar.jsonl") if r["bolum"] == "aday"]

    def fingerprint(row):
        member = row["dosya"]
        path = base / member
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            with ZipFile(base / "ubi-fights.zip") as z, z.open(member) as src:
                temp = path.with_suffix(".part")
                with temp.open("wb") as dest:
                    shutil.copyfileobj(src, dest, 1024 * 1024)
                temp.replace(path)
        return sample((member, path, row["sha256"], cache))

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (name, values) in enumerate(pool.map(fingerprint, candidates), 1):
            frames[name] = values
            if i % 100 == 0:
                print(f"{i}/{len(candidates)}", flush=True)
    buckets = defaultdict(list)
    hits = defaultdict(set)
    for name, hashes in sorted(frames.items()):
        for t, h in enumerate(hashes):
            if h is None:
                continue
            for shift in (0, 16, 32, 48):
                bucket = buckets[(shift, (h >> shift) & 65535)]
                for other, u, old in bucket:
                    if name != other and (name.startswith("UBI_") or other.startswith("UBI_")) and (h ^ old).bit_count() <= 5:
                        hits[other, name].add((u, t))
                bucket.append((name, t, h))
    from itertools import combinations
    pairs = []
    for (a, b), matches in hits.items():
        if len(matches) < 3:
            continue
        for (i,x),(j,y),(k,z) in combinations(sorted(matches), 3):
            if i < j < k and x < y < z and (frames[a][i] ^ frames[a][k]).bit_count() >= 8:
                pairs.append([a,b])
                break
    missing = sorted(n for n, h in frames.items() if sum(x is not None for x in h) < 3)
    result = dict(taranan=len(frames), ubi_aday=len(candidates), yetersiz_ornek=missing, olasi_eslesmeler=sorted(pairs))
    (HERE / "ubi_benzerlik_kontrolu.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    print("matches",len(pairs),"insufficient",len(missing),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("work",type=Path)
    scan(p.parse_args().work)
