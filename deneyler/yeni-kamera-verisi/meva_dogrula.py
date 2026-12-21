"""Run the fixed decision rules on three MEVA cameras excluded from fitting."""

import argparse
from pathlib import Path
import sys

import cv2
import torch

from veri_katkisi import Backbones, HERE, apply_head, confirmation_scores, digest, mvit, read, write


TEST_CAMERAS = {"G326", "G329", "G423"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    repo = args.project / "kumulatif-ogrenme"
    sys.path.insert(0, str(repo / "ml"))
    from ortak_alarm_deneyi import source_grid
    from zaman_olcumu import video

    manifest = HERE / "incelenmis-kesitler.json"
    fitting = read(manifest)["records"]
    if any(camera in row["path"] for camera in TEST_CAMERAS for row in fitting):
        raise ValueError("A held camera also appears in fitting.")
    artifacts = read(HERE / "veri-katkisi-adaylari.json")
    if artifacts["source_manifest"] != digest(manifest):
        raise ValueError("Fitting data changed after head training.")
    previous = read(HERE / "veri-katkisi-sonuclari.json")
    cuts = {name: arm["threshold"] for name, arm in previous["arms"].items()}
    sources = [row for row in read(HERE / "meva-aday-manifest.json")["records"]
               if row["camera"] in TEST_CAMERAS]
    if len(sources) != len(TEST_CAMERAS) or {r["camera"] for r in sources} != TEST_CAMERAS:
        raise ValueError("Expected exactly one held recording per camera.")

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model = Backbones(repo, video)
    records = []
    for row in sources:
        path = HERE / "meva-adaylar" / row["path"]
        if path.stat().st_size != row["size"] or digest(path) != row["sha256"]:
            raise ValueError(f"Changed video: {path}")
        grid = source_grid(path)
        scores = model.base_scores(grid, path, row["sha256"])
        prepared = model.prepare(dict(grid, scores=scores), path, row["sha256"])
        decisions = {"R3D18": (mvit.BASE_CUT, scores)}
        decisions.update({name: (cut, apply_head(prepared, artifacts["heads"][name])["scores"])
                          for name, cut in cuts.items()})
        confirmed = {
            f"{name}_confirmed": (cut, confirmation_scores(dict(grid, scores=series))["scores"])
            for name, (cut, series) in decisions.items()
        }
        decisions.update(confirmed)
        results = {}
        for name, (cut, series) in decisions.items():
            alarms = video.alarm_intervals(grid["starts"], series, grid["span"], grid["fps"], cut)
            results[name] = dict(threshold=cut, intervals=alarms,
                                 alarm_seconds=round(sum(a["end_s"] - a["start_s"] for a in alarms), 3),
                                 peak=max(series))
        records.append(dict(camera=row["camera"], path=row["path"], sha256=row["sha256"],
                            duration_seconds=grid["frames"] / grid["fps"], results=results))
        print(row["camera"], {name: len(r["intervals"]) for name, r in results.items()}, flush=True)

    write(HERE / "meva-ayri-kamera-sonuclari.json", dict(
        scope="Held cameras, locked thresholds. Activity annotations are non-exhaustive. "
              "Alarm intervals are raw observations pending video review.",
        total_seconds=sum(r["duration_seconds"] for r in records), records=records))


if __name__ == "__main__":
    main()
