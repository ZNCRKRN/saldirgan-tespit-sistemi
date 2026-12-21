"""Fetch MEVA school footage with official close-interaction annotations."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import yaml

from ek_adaylari_al import MEVA_ANNOTATIONS, MEVA_S3
from kaynaklari_al import HERE, MEVA_ROOT, request, save


TARGETS = {"person_embraces_person", "hand_interacts_with_person", "person_transfers_object"}


def annotations(record):
    stem = record["stem"]
    date, start, *_ = stem.split(".")
    remote = f"{MEVA_ROOT}/{MEVA_ANNOTATIONS}/{date}/{start[:2]}/{stem}.activities.yml"
    try:
        with urlopen(Request(remote, headers={"User-Agent": "academic-camera-study"}), timeout=15) as response:
            content = response.read(500001)
    except HTTPError as error:
        if error.code == 404:
            return None
        raise
    if len(content) > 500000:
        raise ValueError(f"Unexpected annotation size: {stem}")
    events = []
    for packet in yaml.safe_load(content) or []:
        activity = packet.get("act", {})
        for label in TARGETS.intersection(activity.get("act2", {})):
            for interval in activity.get("timespan", []):
                if "tsr0" in interval:
                    a,b = interval["tsr0"]
                    events.append(dict(label=label,start_frame=a,end_frame=b))
    if not events:
        return None
    return dict(record,events=events)


def main():
    catalogue=json.loads((HERE/"meva-kapali-alan-envanteri.json").read_bytes())
    reviewed={r["path"] for r in catalogue["downloaded_indoor"]}
    entries=[r for r in catalogue["candidate_archive_paths"]
             if r["site"]=="school" and r["camera"]!="G423" and r["stem"]+".r13.avi" not in reviewed]
    with ThreadPoolExecutor(max_workers=8) as pool:
        found=[r for r in pool.map(annotations,entries) if r is not None]
    found.sort(key=lambda r: (
        -sum(e["label"]=="person_embraces_person" for e in r["events"]),
        -sum(e["label"]=="hand_interacts_with_person" for e in r["events"]),
        -len(r["events"]), r["stem"],
    ))
    print("Annotated close-interaction clips:",len(found),flush=True)
    dest=HERE/"meva-zor-normal"
    dest.mkdir(exist_ok=True)
    downloaded=[]
    groups=set()
    budget=280_000_000
    for r in found:
        if r["view_group"] in groups:
            continue
        url=r["url"]
        try:
            with urlopen(Request(url,method="HEAD"),timeout=20) as response:
                size=int(response.headers["Content-Length"])
        except (OSError,ValueError):
            continue
        if not 5_000_000<=size<=min(budget,145_000_000):
            continue
        path=dest/(r["stem"]+".r13.avi")
        data=path.read_bytes() if path.exists() else request(url,size)[0]
        if len(data)!=size:
            raise ValueError(f"Unexpected source byte count: {path.name}")
        if not path.exists():
            save(path,data)
        downloaded.append(dict(r,path=path.name,bytes=size,sha256=hashlib.sha256(data).hexdigest()))
        groups.add(r["view_group"])
        budget-=size
        print("MEVA selected",r["camera"],size,len(r["events"]),flush=True)
        if len(downloaded)==3:
            break
    save(HERE/"meva-zor-normal-manifest.json",json.dumps(dict(
        source="https://mevadata.org/",license="CC-BY-4.0",matching_catalogue=found,
        downloaded=downloaded),ensure_ascii=False,indent=2).encode("utf-8"))


if __name__=="__main__":
    main()
