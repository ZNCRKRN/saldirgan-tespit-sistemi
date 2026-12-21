"""Download and index the official non-commercial Bus Violence research archive."""

import hashlib
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ortam_olc import save, sha


URL = "https://zenodo.org/records/7044203/files/bus-violence.zip?download=1"
EXPECTED_LENGTH = 449_264_137
MD5 = "e2cf7e55ac63b20bda485186249f4b60"
RECORD = re.compile(r"(VIOLENCE|NONVIOLENCE)_([0-9]+)\.mp4", re.I)


def valid_archive(file):
    if not file.exists() or file.stat().st_size != EXPECTED_LENGTH:
        return False
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest() == MD5


def main():
    directory = HERE / "indirilen" / "bus-violence"
    directory.mkdir(parents=True, exist_ok=True)
    bundle = directory / "bus-violence.zip"
    if not valid_archive(bundle):
        temp = bundle.with_suffix(".part")
        args = ["curl.exe", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
                "--retry-all-errors", "--max-time", "300", "--max-filesize", str(EXPECTED_LENGTH),
                "--output", str(temp), URL]
        subprocess.run(args, check=True)
        if not valid_archive(temp):
            raise ValueError("Bus Violence could not be verified against the publisher size and MD5.")
        temp.replace(bundle)
    print("Bus Violence archive verified", flush=True)

    records, split_files = [], []
    with ZipFile(bundle) as archive:
        seen = set()
        for item in archive.infolist():
            member = PurePosixPath(item.filename)
            name = member.name
            match = RECORD.fullmatch(name)
            if match:
                if name.casefold() in seen or not 1_000 < item.file_size <= 10_000_000:
                    raise ValueError(f"Unexpected archive record: {item.filename}")
                seen.add(name.casefold())
                label = int(match.group(1).upper() == "VIOLENCE")
                ordinal = int(match.group(2))
                key = f"{'viol' if label else 'normal'}-{ordinal:04}"
                target = directory / f"{key}.mp4"
                received = archive.read(item)
                if not target.exists() or target.read_bytes() != received:
                    tmp = target.with_suffix(".part")
                    tmp.write_bytes(received)
                    tmp.replace(target)
                records.append(dict(id=key, ordinal=ordinal, label=label,
                                    path=target.relative_to(HERE).as_posix(), sha256=sha(target), archive_member=item.filename))
            elif member.suffix.lower() == ".txt" and item.file_size < 1_000_000:
                text = archive.read(item).decode("utf-8", errors="replace")
                split_files.append(dict(path=item.filename, text=text))
    if len(records) != 1_400 or sum(r["label"] for r in records) != 700:
        raise ValueError(f"Expected 700 videos of each author class, found {len(records)} files.")
    save(directory / "author-splits.json", split_files)
    save(HERE / "otobus-indirme.json", dict(
        source_url=URL, archive_md5=MD5, archive_bytes=EXPECTED_LENGTH,
        author_label_scope="Violence includes activity other than physical fights; manually review before use.",
        records=sorted(records, key=lambda r: (-r["label"], r["ordinal"])),
    ))
    print("Bus Violence 1400 videos indexed.", flush=True)


if __name__ == "__main__":
    main()
