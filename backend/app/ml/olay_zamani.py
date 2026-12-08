"""Estimate event boundaries from overlapping clip scores, anchored to real alarms."""

import numpy as np


def estimate(starts, scores, span, frames, threshold, support, gap):
    """Return half-open frame ranges and the centre of the strongest clip in each."""
    centers = np.asarray(starts, dtype=float) + span / 2
    scores = np.asarray(scores, dtype=float)
    active = np.flatnonzero(scores >= support)
    if not len(active):
        return []
    runs = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
    groups = []

    def crossing(i, j):
        weight = (support - scores[i]) / (scores[j] - scores[i])
        return centers[i] + weight * (centers[j] - centers[i])

    for run in runs:
        first, last = run[0], run[-1]
        start = crossing(first - 1, first) if first else 0
        end = crossing(last, last + 1) if last + 1 < len(scores) else frames
        peak = int(run[np.argmax(scores[run])])
        if groups and start - groups[-1][1] <= gap:
            groups[-1][1] = end
            if scores[peak] > scores[groups[-1][2]]:
                groups[-1][2] = peak
        else:
            groups.append([start, end, peak])
    return [(max(0, int(np.floor(a))), min(frames, max(int(np.floor(a))+1, int(np.ceil(b)))),
             min(frames - 1, int(centers[k])), float(scores[k]))
            for a, b, k in groups if scores[k] >= threshold]
