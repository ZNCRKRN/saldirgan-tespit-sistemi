import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile
import requests

URL="https://huggingface.co/datasets/duongve/XD_violence_dataset/resolve/main/Test_dataset/UBI_FIGHTS.zip"


class RemoteArchive(io.RawIOBase):
    def __init__(self,url):
        self.url=url
        self.session=requests.Session()
        resp=self.session.get(url,headers={"Range":"bytes=-1048576"},timeout=40)
        resp.raise_for_status()
        assert resp.status_code==206
        self.start,self.size=map(int,re.fullmatch(r"bytes (\d+)-\d+/(\d+)",resp.headers["Content-Range"]).groups())
        self.buf=resp.content
        self.pos=0

    def seek(self,n,whence=0):
        self.pos=[n,self.pos+n,self.size+n][whence]
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def fetch(self,start,end):
        # Range goes to the original URL on each call because signed redirect URLs may bind the range.
        resp=self.session.get(self.url,headers={"Range":f"bytes={start}-{end-1}"},timeout=40)
        resp.raise_for_status()
        assert resp.headers["Content-Range"]==f"bytes {start}-{end-1}/{self.size}"
        self.start,self.buf=start,resp.content

    def read(self,n=-1):
        end=self.size if n<0 else min(self.pos+n,self.size)
        if end<=self.pos:return b""
        if not(self.start<=self.pos and end<=self.start+len(self.buf)):
            self.fetch(self.pos,end)
        data=self.buf[self.pos-self.start:end-self.start]
        self.pos=end
        return data


def main(root):
    folder=root/"annotation"
    folder.mkdir(exist_ok=True,parents=True)
    remote=RemoteArchive(URL)
    with ZipFile(remote) as z:
        videos={PurePosixPath(v.filename).stem:dict(size=v.file_size,crc=v.CRC) for v in z.infolist() if v.filename.endswith(".mp4")}
        assert len(videos)==1000
        items=sorted([a for a in z.infolist() if a.filename.endswith(".csv") and PurePosixPath(a.filename).stem in videos],key=lambda a:a.header_offset)
        assert len(items)==len({PurePosixPath(a.filename).stem for a in items})==1000
        groups=[]
        for a in items:
            start=a.header_offset
            end=min(remote.size,start+30+len(a.filename.encode())+len(a.extra)+a.compress_size+256)
            if groups and start-groups[-1][1]<65536 and end-groups[-1][0]<8*1024**2:
                groups[-1][1]=end
                groups[-1][2].append(a)
            else:groups.append([start,end,[a]])
        print("annotation ranges:",len(groups),flush=True)
        for start,end,entries in groups:
            remote.fetch(start,end)
            for a in entries:
                b=z.read(a)
                name=PurePosixPath(a.filename).stem
                vals=b.replace(b",",b" ").split()
                if not vals or set(vals)-{b"0",b"1"}:raise ValueError((name,vals[:6]))
                (folder/(name+".csv")).write_bytes(b)
                videos[name].update(sha=hashlib.sha256(b).hexdigest(),frames=len(vals),positive=vals.count(b"1"))
    (root/"annotation_index.json").write_text(json.dumps(dict(source=URL,files=videos),indent=2))
    print("verified CRC and binary annotations:",len(videos),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description="UBI-Fights CSV etiketlerini indirir ve doğrular.")
    parser.add_argument("hedef",type=Path)
    main(parser.parse_args().hedef)
