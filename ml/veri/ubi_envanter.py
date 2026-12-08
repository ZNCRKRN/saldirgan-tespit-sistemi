"""Index candidate videos from the Kaggle mirror without mixing them into held-out sets."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import cv2


def inventory(archive_path, annotation_dir, destination):
    here = Path(__file__).resolve().parent
    known = {}
    for filename in ("envanter.jsonl", "rlvs_adaylar.jsonl"):
        for line in (here / filename).read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            known[row["sha256"]] = row.get("id") or row["files"][0]

    with ZipFile(archive_path) as archive:
        files = sorted(n for n in archive.namelist() if n.lower().endswith(".mp4"))
        if len(files) != 1000 or len(set(files)) != len(files):
            raise ValueError("Beklenen 1.000 ayrı video yolu bulunamadı.")

    annotations = json.loads((annotation_dir.parent/"annotation_index.json").read_text(encoding="utf8"))["files"]
    def inspect(name):
        path = PurePosixPath(name)
        match = re.fullmatch(r"([FN])_(\d+)_(\d+)_(\d+)_([0-9_]+)", path.stem)
        if match is None:
            raise ValueError(name)
        letter, _, environment, camera, other = match.groups()
        label = {"F": "siddet", "N": "normal"}[letter]
        if path.parent.name != {"F": "fight", "N": "normal"}[letter]:
            raise ValueError(f"Klasör ile etiket farklı: {name}")
        annotation = annotations[path.stem]
        with ZipFile(archive_path) as archive:
            entry = archive.getinfo(name)
            if (entry.file_size,entry.CRC) != (annotation["size"],annotation["crc"]):
                raise ValueError(f"İki kaynakta video eşleşmiyor: {name}")
            content = archive.read(name)
        checksum = hashlib.sha256(content).hexdigest()
        csv_data = (annotation_dir/(path.stem+".csv")).read_bytes()
        if hashlib.sha256(csv_data).hexdigest() != annotation["sha"]:
            raise ValueError(f"Etiket dosyası değişmiş: {name}")
        values = csv_data.split()
        if len(values)!=annotation["frames"] or set(values)-{b"0",b"1"}:
            raise ValueError(f"İkili kare etiketleri okunamadı: {name}")
        intervals=[]
        start=None
        for i,value in enumerate(values+[b"0"]):
            if value==b"1" and start is None:
                start=i
            elif value==b"0" and start is not None:
                intervals.append([start,i])
                start=None
        with TemporaryDirectory() as tmp:
            local_path = Path(tmp)/"video.mp4"
            local_path.write_bytes(content)
            cap = cv2.VideoCapture(str(local_path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
            try:
                ok,_ = cap.read()
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = float(cap.get(cv2.CAP_PROP_FPS))
            finally:
                cap.release()
        tags = []
        if not ok or count<=0 or fps<=0:
            tags.append("video_okunamadi")
        if count!=annotation["frames"]:
            tags.append("kare_sayisi_farkli")
        if bool(annotation["positive"])!=(letter=="F"):
            tags.append("olay_etiketi_celiskisi")
        return dict(dosya=name, sha256=checksum, etiket=label,
                    ortam={"0":"kapali", "1":"acik"}.get(environment, "belirsiz"),
                    kamera={"0":"sabit", "1":"donen", "2":"hareketli"}.get(camera, "belirsiz"),
                    diger_kodlar=other, onceki_eslesme=known.get(checksum),
                    video_kare=count, fps=round(fps,4), etiket_kare=annotation["frames"],
                    pozitif_kare=annotation["positive"], olay_kare_araliklari=intervals,
                    etiket_sha256=annotation["sha"],inceleme=tags)

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(inspect, files))
    labels = Counter(r["etiket"] for r in rows)
    if labels != {"siddet":216, "normal":784}:
        raise ValueError(labels)
    duplicates = Counter(r["sha256"] for r in rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["sha256"]].append(row)
    for group in groups.values():
        versions = {(r["etiket"],r["etiket_kare"],tuple(map(tuple,r["olay_kare_araliklari"]))) for r in group}
        for index,row in enumerate(group):
            if row["onceki_eslesme"]:
                row["inceleme"].append("onceki_arsivle_ayni")
            if len(versions)>1:
                row["inceleme"].append("kopyalarin_etiketleri_farkli")
            if row["inceleme"]:
                row["bolum"] = "inceleme"
            elif index:
                row["bolum"] = "kopya"
                row["temsilci"] = group[0]["dosya"]
            else:
                row["bolum"] = "aday"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
    temporary.replace(destination)
    indoor = [r for r in rows if r["ortam"]=="kapali" and r["kamera"]=="sabit"]
    print("Kapalı alan / sabit kamera:", Counter(r["etiket"] for r in indoor))
    print("Farklı içerik:",len(duplicates),"Önceki arşiv eşleşmeleri:",sum(bool(r["onceki_eslesme"]) for r in rows))
    print("Durum:", Counter(r["bolum"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("annotation_dir",type=Path)
    parser.add_argument("--output",type=Path,default=Path(__file__).with_name("ubi_adaylar.jsonl"))
    args = parser.parse_args()
    inventory(args.archive,args.annotation_dir,args.output)
