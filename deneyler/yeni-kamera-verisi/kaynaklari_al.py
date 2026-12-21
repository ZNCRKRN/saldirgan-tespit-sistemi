"""Fetch official annotations and five timed UCF-Crime examples by HTTP range."""

import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
UCF_ZIP = "https://www.crcv.ucf.edu/data1/chenchen/UCF_Crimes.zip"
MEVA_ROOT = "https://gitlab.kitware.com/meva/meva-data-repo/-/raw/master"
UCA_ROOT = "https://raw.githubusercontent.com/Xuange923/Surveillance-Video-Understanding/main/UCF%20Annotation/json"


def request(url, limit, byte_range=None):
    headers = {"User-Agent": "indoor-camera-academic-research/1.0", "Accept-Encoding": "identity"}
    if byte_range is not None:
        first,last = byte_range
        headers["Range"] = f"bytes={first}-{last}"
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=35) as response:
                total = None
                if byte_range is not None:
                    content_range = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if (response.status != 206 or content_range is None
                            or (int(content_range[1]), int(content_range[2])) != byte_range):
                        raise ValueError(f"Server did not honor the expected HTTP range: {url}")
                    total = int(content_range[3])
                content = response.read(limit + 1)
                if len(content) > limit or (byte_range is not None and len(content) != last-first+1):
                    raise ValueError(f"Unexpected byte count: {url}")
                return content,total
        except (OSError,URLError):
            if attempt == 2:
                raise
            time.sleep(attempt+1)


class RemoteArchive(io.RawIOBase):
    def __init__(self,url):
        self.url=url
        _,self.size=request(url,1,(0,0))
        self.position=0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self,offset,whence=os.SEEK_SET):
        locations={os.SEEK_CUR:self.position,os.SEEK_END:self.size,os.SEEK_SET:0}
        position=locations[whence]+offset
        if position<0:
            raise OSError("Negative file offset.")
        self.position=position
        return position

    def read(self,size=-1):
        available=max(0,self.size-self.position)
        count=available if size<0 else min(available,size)
        if not count:
            return b""
        if count>120_000_000:
            raise ValueError("Refusing an unbounded or unexpectedly large ZIP member.")
        data,total=request(self.url,count,(self.position,self.position+count-1))
        if total!=self.size:
            raise ValueError("Remote file changed.")
        self.position+=count
        return data


def save(path,data):
    temp=path.with_suffix(".part")
    temp.write_bytes(data)
    temp.replace(path)


def main():
    for filename,url,limit in (
        ("meva-etiketli-kamera-listesi.txt",
         MEVA_ROOT+"/annotation/DIVA-phase-2/MEVA/kitware/list-of-annotated-meva-clips.txt",1_000_000),
        ("uca-egitim.json",UCA_ROOT+"/UCFCrime_Train.json",20_000_000),
        ("uca-test.json",UCA_ROOT+"/UCFCrime_Test.json",20_000_000),
    ):
        path=HERE/filename
        if not path.exists():
            try:
                data,_=request(url,limit)
                if filename.endswith(".json"):
                    json.loads(data)
                save(path,data)
                print(filename,len(data),flush=True)
            except (OSError,ValueError) as e:
                print(f"{filename}: {e}",flush=True)
    with ZipFile(HERE/"ucf-zaman-etiketleri.zip") as official:
        labels=next(n for n in official.namelist() if n.endswith("/Temporal_Anomaly_Annotation.txt"))
        rows={}
        for line in official.read(labels).decode("utf-8-sig").splitlines():
            fields=line.split()
            if len(fields)==6 and fields[1]=="Fighting":
                nums=list(map(int,fields[2:]))
                rows[fields[0]]=[list(pair) for pair in zip(nums[::2],nums[1::2]) if pair[0]>=0]
    print("Official timed fight videos:",len(rows),flush=True)
    destination=HERE/"ucf-fighting"
    destination.mkdir(exist_ok=True)
    records=[]
    with RemoteArchive(UCF_ZIP) as remote, ZipFile(remote) as videos:
        entries={Path(entry.filename).name:entry for entry in videos.infolist()
                 if re.fullmatch(r"Fighting\d+_x264\.mp4",Path(entry.filename).name)}
        if set(rows)-set(entries):
            raise ValueError("Original archive lacks an officially annotated fight recording.")
        inventory=[dict(name=name,member=entry.filename,bytes=entry.file_size)
                   for name,entry in sorted(entries.items())]
        save(HERE/"ucf-fighting-arsiv-listesi.json",json.dumps(inventory,indent=2).encode())
        selected=[entries[name] for name in rows]
        if sum(e.file_size for e in selected)>250_000_000:
            raise ValueError("The timed pilot exceeds the bounded download size.")
        for entry in selected:
            name=Path(entry.filename).name
            path=destination/name
            data=videos.read(entry)
            save(path,data)
            records.append(dict(path=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
                                archive_member=entry.filename,source_intervals_frames=rows[name]))
            print(name,len(data),flush=True)
    save(HERE/"ucf-resmi-test-manifest.json",json.dumps(dict(source=UCF_ZIP,records=records),indent=2).encode())


if __name__=="__main__":
    main()
