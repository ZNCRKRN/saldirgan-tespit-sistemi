"""Build a source-grouped inventory from the local November video archive."""
import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
TARGETS = {"egitim": 0.6, "dogrulama": 0.2, "guncelleme_provasi": 0.2}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, delimiter=";"))


def environment(name):
    # Conservative tags from a sampled frame of each SCFD clip. Unknown stays explicit.
    indoor, outdoor, transport = (
        ("1-4 13-30 42 46-47 49-50 65-71 77 82-83 90-104 110 113-114 128-136 144-148",
         "48 78-81 84-89 109 115-127 142-143", "51-58 149")
        if name.startswith("fi") else
        ("1-5 10-21 23-24 34-35 43-49 53-54 57-60 62-76 88-91 93-105 109-118 122-127 131-132 135 139-145",
         "6-9 25 28 36 50-52 55-56 61 77-87 92 108 119-121 128 130", "37-42 146")
    )
    number = int(re.search(r"\d+", name)[0])
    for kind, spec in (("kapali", indoor), ("acik", outdoor), ("arac_ici", transport)):
        for token in spec.split():
            bounds = list(map(int, token.split("-")))
            if bounds[0] <= number <= bounds[-1]:
                return kind
    return "belirsiz"


def entry(path, root, dataset, label, group, camera, place, events, history, url):
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not ok or fps <= 0 or frames <= 0:
            raise ValueError(f"Video okunamadı: {path}")
        height, width = frame.shape[:2]
    finally:
        cap.release()
    return dict(id=f"{dataset}/{path.stem}", dosya=path.relative_to(root).as_posix(),
                veri_kumesi=dataset, etiket=label, olay=events, ortam=place, kamera=camera,
                kaynak_grubu=group, ayrim_grubu=group, onceki_kullanim=history,
                kaynak_url=url, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                genislik=width, yukseklik=height, fps=round(fps, 4), sure_sn=round(frames/fps, 2))


def air_rows(root):
    base = root/"nov23/tani"
    old = read_csv(base/"sahne_gruplari.csv") + read_csv(base/"uyarlama/ayrim.csv")
    metadata = {r["dosya"]: r for r in old}
    actions = {}
    for kind, fname in (("violent", "violent-action-classes.csv"), ("non-violent", "nonviolent-action-classes.csv")):
        for r in read_csv(base/fname):
            actions[kind, r["FILE"]] = r[" ACTION CLASSES"].split(",")
    files = sorted([*(base/"dev-clips").glob("*.mp4"), *(root/"nov23/clips").glob("*.mp4")])
    for p in files:
        m = re.fullmatch(r"(violent|non-violent)-cam([12])-(\d+)", p.stem)
        kind, cam, scene = m.groups()
        key = f"violence-detection-dataset/{kind}/cam{cam}/{scene}.mp4"
        r = metadata[key]
        data = p.read_bytes()
        assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest() == r["git_blob_sha"]
        url = "https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos/blob/master/"+key
        row = entry(p, root, "AIRTLab", "siddet" if kind=="violent" else "normal",
                    f"air/{kind}/{scene}", "cam"+cam, "kapali", actions[kind,scene+".mp4"], r["grup"], url)
        row["bolum"] = "havuz" if r["grup"]=="egitim" else "gecmis_karsilastirma"
        yield row


def scfd_rows(root):
    base = root/"nov24"
    for r in read_json(base/"genel/split.json"):
        name = r["name"]
        path = base/"external"/name
        if not path.exists():
            path = base/"genel/klipler"/name
        folder = "fight" if r["label"] else "noFight"
        url = f"https://github.com/seymanurakti/fight-detection-surv-dataset/blob/master/{folder}/{name}"
        row = entry(path, root, "SCFD", "siddet" if r["label"] else "normal",
                    "scfd/"+r["source"] if r["source"] and r["subset"]!="excluded" else None,
                    None, environment(name), [folder], r["subset"], url)
        assert row["sha256"] == r["sha"]
        row["bolum"] = {"train":"havuz", "test":"gecmis_karsilastirma", "excluded":"kaynak_belirsiz"}[r["subset"]]
        yield row


def caviar_rows(root):
    base = root/"nov24/caviar_holdout"
    for name, url in sorted(read_json(base/"sources.json").items()):
        row = entry(base/(name+".mpg"), root, "CAVIAR", "siddet" if name.startswith("Fight_") else "normal",
                    "caviar/"+name, "grenoble_lobi", "kapali", [name], "yeni_kaynak", url)
        row["bolum"] = "son_test"
        yield row


def assign_pool(pool):
    # Keep both classes and indoor examples represented in all three phases.
    groups = defaultdict(Counter)
    for r in pool:
        groups[r["ayrim_grubu"]][r["etiket"], r["ortam"]=="kapali"] += 1
    total = sum(groups.values(), Counter())
    rng = random.Random(2209)
    best_loss = float("inf")
    best = {}
    for _ in range(2000):
        order = sorted(groups)
        rng.shuffle(order)
        dev = max(1, round(len(order)*.2))
        assignment = dict.fromkeys(order, "egitim")
        assignment.update(dict.fromkeys(order[:dev], "dogrulama"))
        assignment.update(dict.fromkeys(order[dev:2*dev], "guncelleme_provasi"))
        loss = 0.
        for phase, share in TARGETS.items():
            counts = sum((groups[g] for g in order if assignment[g]==phase), Counter())
            loss += sum((counts[key]-share*n)**2/max(1,share*n) for key,n in total.items())
        if loss < best_loss:
            best_loss, best = loss, assignment
    for r in pool:
        r["bolum"] = best[r["ayrim_grubu"]]


def verify(rows):
    assert len(rows)==len({r["id"] for r in rows})==len({r["sha256"] for r in rows})
    assert Counter(r["veri_kumesi"] for r in rows)=={"AIRTLab":260,"SCFD":300,"CAVIAR":8}
    groups = defaultdict(set)
    cameras = defaultdict(set)
    for r in rows:
        if r["veri_kumesi"]=="AIRTLab":
            cameras[r["kaynak_grubu"]].add(r["kamera"])
        assert bool(r["ayrim_grubu"]) == (r["bolum"]!="kaynak_belirsiz")
        if r["ayrim_grubu"]:
            groups[r["ayrim_grubu"]].add(r["bolum"])
        if r["onceki_kullanim"]=="test" and r["veri_kumesi"]=="SCFD":
            assert r["bolum"]=="gecmis_karsilastirma"
    assert all(len(phases)==1 for phases in groups.values())
    assert all(pair=={"cam1","cam2"} for pair in cameras.values())
    assert Counter(r["etiket"] for r in rows if r["bolum"]=="son_test")=={"siddet":4,"normal":4}
    for phase in TARGETS:
        for dataset in ("SCFD","AIRTLab"):
            assert {r["etiket"] for r in rows if r["bolum"]==phase and r["veri_kumesi"]==dataset}=={"siddet","normal"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("veri_koku", type=Path)
    args = parser.parse_args()
    root = args.veri_koku.resolve()
    rows = list(air_rows(root)) + list(scfd_rows(root)) + list(caviar_rows(root))
    for ds in ("AIRTLab", "SCFD"):
        assign_pool([r for r in rows if r["veri_kumesi"]==ds and r["bolum"]=="havuz"])
    verify(rows)
    content = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in sorted(rows,key=lambda r:r["id"]))
    (HERE/"envanter.jsonl").write_bytes(content.encode("utf-8"))
    print(Counter(r["bolum"] for r in rows))


if __name__ == "__main__":
    main()
