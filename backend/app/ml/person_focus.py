"""Pair-focused R3D-18 experiment. No hooks into production alarm decisions."""
from itertools import combinations
from math import hypot

import cv2
import numpy as np


def _distance(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def _match(person, others):
    """Only match a nearby box at a similar scale. No identity estimation."""
    a = person.bbox
    valid = [(i, p.bbox) for i, p in enumerate(others)
             if .5 * a.h <= p.bbox.h <= 2 * a.h
             and _distance(a.center, p.bbox.center) <= a.h]
    return min(valid, key=lambda v: _distance(a.center, v[1].center), default=None)


def _padded(boxes, w, h):
    x1, y1 = min(b.x for b in boxes), min(b.y for b in boxes)
    x2, y2 = max(b.x + b.w for b in boxes), max(b.y + b.h for b in boxes)
    scale = max(x2 - x1, y2 - y1)
    width = min(w, max(round(scale * 1.65), round(.25 * w)))
    height = min(h, max(round(scale * 1.35), round(.25 * h)))
    left = max(0, min(w - width, (x1 + x2 - width) // 2))
    top = max(0, min(h - height, (y1 + y2 - height) // 2))
    return int(left), int(top), int(left + width), int(top + height)


def motion_map(frames):
    """Estimate local change relative to global brightness/motion."""
    targets = [cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY) for frame in frames[::3]]
    changes = [cv2.absdiff(a, b) for a, b in zip(targets, targets[1:])]
    avg = np.mean(changes, axis=0)
    return np.maximum(0., avg - np.median(avg))


def choose_pair(first, second, motion, width, height):
    """Rank pairs at two instants, rewarding proximity, movement and approach.

    Return one fixed box covering the pair throughout the window. If no pair
    qualifies, abstain and leave the full-frame decision alone.
    """
    best = None
    for later, (people, others) in enumerate(((first, second), (second, first))):
        for p, q in combinations(people, 2):
            a, b = p.bbox, q.bbox
            if min(a.h, b.h) < 12 or min(a.w, b.w) < 3:
                continue
            if min(a.h, b.h) < .40 * max(a.h, b.h):
                continue
            scale = (a.h + b.h) / 2
            dist = _distance(a.center, b.center) / scale
            if dist > 1.45 or abs(a.y + a.h - b.y - b.h) > .8 * scale:
                continue
            boxes = [a, b]
            ma, mb = _match(p, others), _match(q, others)
            approach = 0.
            if ma and mb and ma[0] != mb[0]:
                other_dist = _distance(ma[1].center, mb[1].center) / scale
                approach = max(0., (other_dist - dist) * (1 if later else -1))
                boxes.extend([ma[1], mb[1]])
            x1, y1, x2, y2 = _padded(boxes, width, height)
            roi = motion[y1 * 90 // height:(y2 * 90 + height - 1) // height,
                         x1 * 160 // width:(x2 * 160 + width - 1) // width]
            activity = float(roi.mean()) if roi.size else 0.
            rank = ((activity + 1.) * min(p.score, q.score)
                    * (1. + min(1., approach)) / (.5 + dist))
            if best is None or rank > best[0]:
                best = (rank, (x1, y1, x2, y2))
    return best[1] if best else None
