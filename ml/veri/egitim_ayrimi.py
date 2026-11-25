"""Build a versioned video split, keeping all known shared footage together."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent


def read_rows(name):
    return [json.loads(line) for line in (DATA / name).read_text(encoding="utf8").splitlines()]


def build():
    videos = {}
    links = defaultdict(list)
    for r in read_rows("envanter.jsonl"):
        key = r["id"]
        videos[key] = dict(id=key, source=r["veri_kumesi"], label=int(r["etiket"] == "siddet"),
                           path=r["dosya"], url=r["kaynak_url"], sha=r["sha256"], split=r["bolum"],
                           indoor_fixed=r["ortam"] == "kapali" and r["veri_kumesi"] in ("CAVIAR", "AIRTLab"))
        if r["ayrim_grubu"]:
            links[r["ayrim_grubu"]].append(key)
    for r in read_rows("rlvs_adaylar.jsonl"):
        if r["status"] == "aday":
            path = r["files"][0]
            key = "RLVS/" + path
            videos[key] = dict(id=key, source="RLVS", label=int(r["labels"] == ["Violence"]),
                               path=path, sha=r["sha256"], indoor_fixed=None)
    for r in read_rows("ubi_adaylar.jsonl"):
        if r["bolum"] == "aday":
            key = r["dosya"]
            videos[key] = dict(id=key, source="UBI", label=int(r["etiket"] == "siddet"),
                               path=key, sha=r["sha256"], intervals=r["olay_kare_araliklari"],
                               indoor_fixed=r["ortam"] == "kapali" and r["kamera"] == "sabit")

    parent = {name: name for name in videos}

    def root(name):
        while name != parent[name]:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    scan = json.loads((DATA / "ubi_benzerlik_kontrolu.json").read_text(encoding="utf8"))
    assert scan["taranan"] == len(videos)
    manual = json.loads((DATA / "rlvs_ortak_kaynaklar.json").read_text(encoding="utf8"))
    for r in videos.values():
        links["sha/" + r["sha"]].append(r["id"])
    for group in [*links.values(), *manual["gruplar"], *scan["olasi_eslesmeler"]]:
        for member in group[1:]:
            a, b = sorted((root(group[0]), root(member)))
            parent[b] = a

    groups = defaultdict(list)
    for r in videos.values():
        groups[root(r["id"])].append(r)
    insufficient = set(scan["yetersiz_ornek"])
    for key, group in groups.items():
        previous = {r["split"] for r in group if "split" in r}
        labels = {r["label"] for r in group}
        if len(previous) > 1:
            raise ValueError(f"Previously separated groups overlap: {key} {previous}")
        unstable = any(r["id"] in insufficient for r in group) or len(labels) > 1
        # Locked historical material can never pull new clips into training.
        vote = int.from_bytes(sha256(("split-v1/" + key).encode()).digest()[:8], "big") % 100
        for r in group:
            if "split" not in r:
                r["split"] = "inceleme" if previous or unstable else ("dogrulama" if vote < 12 else "egitim")
            r["group"] = key
    return sorted(videos.values(), key=lambda r: r["id"])


if __name__ == "__main__":
    rows = build()
    data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    (DATA / "egitim_ayrimi_v1.jsonl").write_bytes(data.encode())
