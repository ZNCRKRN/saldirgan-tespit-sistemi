"""Screen candidate clips for shared footage. Matched pairs still need review."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

data=Path(__file__).resolve().parent
cv2.setNumThreads(1)

def sample(row):
    ident,path,sha,cache=row
    dst=cache/(sha+".json")
    if dst.is_file():
        return ident,json.loads(dst.read_text())
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    hashes=[]
    try:
        for f in np.linspace(.08,.92,7):
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(max(0,count-1)*f))
            ok,img=cap.read()
            if not ok: hashes.append(None); continue
            gray=cv2.cvtColor(cv2.resize(img,(32,32),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
            if gray.std()<12: hashes.append(None);continue
            coeff=cv2.dct(gray.astype('float32'))[:8,:8].ravel()[1:]
            hashes.append(int.from_bytes(np.packbits(coeff>np.median(coeff)).tobytes(),"big"))
    finally:
        cap.release()
    if any(h is not None for h in hashes):
        dst.write_text(json.dumps(hashes))
    return ident,hashes

def main(root,work):
    cache=work/"veri/parmakizleri"
    cache.mkdir(parents=True,exist_ok=True)
    rows=[]
    for line in (data/"rlvs_adaylar.jsonl").read_text(encoding="utf8").splitlines():
        r=json.loads(line)
        if r["status"]=="aday":
            rows.append(("RLVS/"+r["files"][0],root/r["files"][0],r["sha256"],cache))
    for line in (data/"envanter.jsonl").read_text(encoding="utf8").splitlines():
        r=json.loads(line)
        rows.append((r["id"],work/r["dosya"],r["sha256"],cache))
    with ThreadPoolExecutor(max_workers=4) as pool:
        frames=dict(pool.map(sample,rows))
    names=sorted(frames)
    buckets=defaultdict(list)
    hits=defaultdict(set)
    unreadable=[]
    for i,name in enumerate(names):
        hs=frames[name]
        if sum(h is not None for h in hs)<3:
            unreadable.append(name)
        for t,h in enumerate(hs):
            if h is None:continue
            match=set()
            for shift in (0,16,32,48):
                key=(shift,(h>>shift)&65535)
                for j,u,old in buckets[key]:
                    if i!=j and (h^old).bit_count()<=5:
                        match.add((j,u))
                buckets[key].append((i,t,h))
            for j,u in match:
                if name.startswith("RLVS/") or names[j].startswith("RLVS/"):
                    hits[j,i].add((u,t))
    result=[]
    for (i,j),pairs in hits.items():
        if len({a for a,b in pairs})<3 or len({b for a,b in pairs})<3:continue
        # Three temporally ordered matches, containing at least two distinct-looking frames.
        for triple in combinations(sorted(pairs),3):
            (a,x),(b,y),(c,z)=triple
            if a<b<c and x<y<z and (frames[names[i]][a]^frames[names[i]][c]).bit_count()>=8:
                result.append(dict(a=names[i],b=names[j],durum="gorsel_inceleme_adayi"));break
    dst=data/"rlvs_benzerlik_kontrolu.json"
    dst.write_text(json.dumps(dict(taranan=len(names),yetersiz_ornek=unreadable,
          yontem="7 örnek kare; aynı yönde en az üç sıralı yakın pHash; UBI bu taramanın dışında.",
          ciftler=result),indent=2,ensure_ascii=False),encoding="utf8")
    print("Scanned",len(names),"review",len(result),"insufficient",len(unreadable),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("rlvs",type=Path);p.add_argument("work",type=Path)
    args=p.parse_args()
    main(args.rlvs,args.work)
