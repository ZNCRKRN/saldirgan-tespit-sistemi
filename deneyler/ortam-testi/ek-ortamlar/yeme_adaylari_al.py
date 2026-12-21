"""Fetch only the shortlisted UCF recordings with UCA dining-related captions."""

from hashlib import sha256
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile
from zlib import crc32

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "yeni-kamera-verisi")]
from ortam_olc import load, save
from kaynaklari_al import RemoteArchive, UCF_ZIP


CANDIDATES = {
    **{f"Normal_Videos{n:03}_x264": 0 for n in (7, 156, 218, 219, 221, 233, 341, 344, 409, 410, 436, 476)},
    "Assault013_x264": 1,
}


def main():
    target = HERE / "indirilen" / "uca-yeme"
    target.mkdir(parents=True, exist_ok=True)
    labels = load(HERE.parents[1] / "yeni-kamera-verisi" / "uca-egitim.json")
    with RemoteArchive(UCF_ZIP) as stream, ZipFile(stream) as archive:
        files = {PurePosixPath(r.filename).stem: r for r in archive.infolist()
                 if PurePosixPath(r.filename).stem in CANDIDATES}
        if set(files) != CANDIDATES.keys():
            raise ValueError(f"Missing expected UCF archive entries: {CANDIDATES.keys() - files.keys()}")
        records, skipped = [], []
        budget = 350_000_000
        for name, item in files.items():
            if item.file_size > min(budget, 90_000_000):
                skipped.append(dict(video=name, bytes=item.file_size, reason="bounded download budget"))
                continue
            try:
                path = target / f"{name}.mp4"
                media = path.read_bytes() if path.exists() else b""
                if len(media) != item.file_size or crc32(media) != item.CRC:
                    media = archive.read(item)
                    tmp = path.with_suffix(".part")
                    tmp.write_bytes(media)
                    tmp.replace(path)
                budget -= item.file_size
                records.append(dict(id=f"UCA/{name}", path=path.relative_to(HERE).as_posix(), source="UCA",
                                    source_group=f"UCF/{name}", sha256=sha256(media).hexdigest(), url=UCF_ZIP,
                                    label=CANDIDATES[name], captions=labels[name], archive_member=item.filename))
                print("Dining candidate", name, item.file_size, flush=True)
            except OSError as error:
                skipped.append(dict(video=name, bytes=item.file_size, reason=str(error)))
    save(HERE / "uca-yeme-indirme.json", dict(records=records, skipped=skipped))


if __name__ == "__main__":
    main()
