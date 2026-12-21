"""Fetch the authors' fixed VioPeru training snapshot and verify Git blob hashes."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import IncompleteRead
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen


ROOT=Path(__file__).resolve().parent/"vioperu-egitim"
REVISION="cbd84b77469455fde4c796b2bac0f98e3d46c3a3"
REPO="hhuillcen/VioPeru"
EXPECTED=re.compile(r"train/(Fight|NonFight)/[^/]*?(and|sanj|tala)\.avi",re.IGNORECASE)


def fetch(url):
    request=Request(url,headers={"User-Agent":"indoor-camera-research-prototype/1.0"})
    with urlopen(request,timeout=40) as response:
        return response.read()


def verified(path,item):
    return (len(path)==item["size"] and
            hashlib.sha1(f"blob {len(path)}".encode()+b"\0"+path).hexdigest()==item["sha"])


def download(item):
    path=ROOT/item["path"]
    path.parent.mkdir(parents=True,exist_ok=True)
    data=path.read_bytes() if path.exists() else b""
    if not verified(data,item):
        url=f"https://raw.githubusercontent.com/{REPO}/{REVISION}/{item['path']}"
        for attempt in range(5):
            try:
                data=fetch(url)
                if not verified(data,item):
                    raise ValueError(f"Repository content differs: {item['path']}")
                break
            except (OSError, IncompleteRead):
                if attempt==4:
                    raise
                time.sleep(min(8, 2**attempt))
        tmp=path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
    match=EXPECTED.fullmatch(item["path"])
    return dict(path=item["path"],label=int(match.group(1).lower()=="fight"),city=match.group(2).lower(),
                size=item["size"],sha256=hashlib.sha256(data).hexdigest())


def main():
    data=fetch(f"https://api.github.com/repos/{REPO}/git/trees/{REVISION}?recursive=1")
    all_files=json.loads(data)
    selected=[item for item in all_files["tree"] if item["type"]=="blob" and EXPECTED.fullmatch(item["path"])]
    if all_files["truncated"] or len(selected)<180 or len(selected)>224:
        raise ValueError(f"Unexpected source snapshot inventory ({len(selected)} matching training files).")
    print(f"Official training files: {len(selected)}; {sum(x['size'] for x in selected)/1024**2:.0f} MiB.",flush=True)
    with ThreadPoolExecutor(max_workers=8) as executor:
        records=[]
        for i,row in enumerate(executor.map(download,selected),1):
            records.append(row)
            if i%25==0 or i==len(selected):
                print(f"Verified files: {i}/{len(selected)}",flush=True)
    (ROOT/"manifest.json").write_text(json.dumps(dict(revision=REVISION,source=REPO,records=records),indent=2),
                                     encoding="utf-8")


if __name__=="__main__":
    main()
