"""Paired, causal evaluation of multiple time scales on the same source frames."""
from collections import deque

import numpy as np

from .indoor_live import IndoorLiveScorer, prepare_views
from .multiview import PairScorer
from .pair_fusion import parameters, predict
from .pair_support import review_reasons
from .temporal_alarm import (
    FLOORS, gated_votes, joint_scores, scale_votes, temporal_confirmation, window_decision,
)


SPANS = (16, 12, 8)  # In tenths of a second.
POLICIES = {
    **{f"gate{x}": SPANS for x in FLOORS}, "timed": SPANS,
    "dense8": (8,), "dense12": (12,), "dense16": (16,),
    "medium": (16, 12), "short_pair": (12, 8),
    "repeat12": (12,), "repeat16": (16,),
    "two": SPANS, "any": SPANS, "repeat": SPANS,
    "consensus": SPANS, "long_short": SPANS, "all": SPANS,
    "confirmed12": (12,), "confirmed": SPANS, "confirmed_two": SPANS,
}


def sample_indices(span):
    return np.linspace(0, span, 16).round().astype(int)


class WindowBank:
    """Batch all four spatial views of a camera, keeping independent scale histories."""

    def __init__(self, scorer, spans=SPANS):
        self.scorer = scorer
        self.spans = spans
        self.indices = {s: sample_indices(s) for s in spans}
        self.reset()

    def reset(self):
        self.samples = deque()
        self.previous = {}
        self.next_time = None
        self.last_decision = None

    def update(self, frames, timestamp):
        if self.samples and not 0 < timestamp - self.samples[-1][0] <= .5:
            self.reset()
        if self.next_time is None:
            self.next_time = timestamp + min(self.spans) / 10
        self.samples.append((timestamp, [prepare_views(f, True) for f in frames]))
        start = timestamp - max(self.spans) / 10
        while len(self.samples) > 1 and self.samples[1][0] <= start + 1e-7:
            self.samples.popleft()
        if timestamp + 1e-7 < self.next_time:
            return {}
        while self.next_time <= timestamp + 1e-7:
            self.next_time += .4
        if self.last_decision is None or timestamp - self.last_decision > .65:
            self.previous.clear()
        times, data = zip(*self.samples)
        times = np.asarray(times)
        out = {}
        for s in self.spans:
            start = timestamp - s / 10
            if times[0] > start + 1e-7 or np.count_nonzero(times >= start - 1e-7) < 8:
                continue
            # First resample to the 10 Hz replay clock. Then select the network's 16 frames.
            targets = np.linspace(start, timestamp, s + 1)
            selected = np.abs(targets[:, None] - times).argmin(axis=1)[self.indices[s]]
            views = [self.scorer.score_views(np.stack([data[i][c] for i in selected]))
                     for c in (0, 1)]
            old = self.previous.get(s, [{}, {}])
            out[s] = window_decision(views, old, round(timestamp, 4))
        self.previous = {s: w["views"] for s, w in out.items()}
        self.last_decision = timestamp if out else None
        return out


ACTIVE_POLICY = "timed"


def active_scorer(model):
    # The learned weights are local. Keep the legacy demo functional without them.
    return TemporalPairScorer(model, ACTIVE_POLICY) if parameters() else PairScorer(model)


class TemporalPairScorer:
    """Only a qualifying joint vote can set state=alarm. Suggestions are separate."""

    def __init__(self, model, policy):
        self.policy = policy
        self.bank = WindowBank(IndoorLiveScorer(model, regional=True), POLICIES[policy])
        self.fusion = parameters()
        self.joint = set()
        self.last_decision = None

    def update(self, frames, timestamp):
        old = self.bank.previous.copy()
        windows = self.bank.update(frames, timestamp)
        if self.bank.last_decision is None:
            self.joint = set()
            self.last_decision = None
        if not windows:
            return None
        if self.last_decision is None or timestamp - self.last_decision > .65:
            self.joint = set()
            old = {}
        votes, self.joint = scale_votes(windows, self.joint)
        self.last_decision = timestamp
        # Display a real pair of scores from a single scale, never a synthetic maximum.
        confirmation = None
        joint_values = {}
        if self.policy.startswith("gate") or self.policy == "timed":
            if not self.fusion:
                raise ValueError("Ortak alarm doğrulama modeli eksik.")
            joint_values = joint_scores(windows, self.fusion)
            if self.policy == "timed":
                confirmation = temporal_confirmation(joint_values)
                votes["timed"] = confirmation is not None
            else:
                votes.update(gated_votes(windows, self.fusion))
            # If a long window clears its floor and the short one does not,
            # show the qualifying window even when the short score is higher.
            span = max(windows, key=lambda s: (
                self.policy == "timed" and joint_values.get(s, 0) >= (.48 if s == 8 else .40),
                s in self.joint, windows[s]["state"] == "review",
                predict(windows[s]["views"], self.fusion)["score"]))
        else:
            span = max(windows, key=lambda s: (s in self.joint, windows[s]["state"] == "review", s))
        raw = windows[span]
        state = ("alarm" if votes[self.policy] else
                 "review" if raw["state"] != "quiet" else "quiet")
        fusion = predict(raw["views"], self.fusion) if self.fusion else None
        extra = review_reasons(raw["views"], old.get(span, [{}, {}]), raw["state"], fusion)
        return dict(raw, state=state, fusion=fusion, review_reasons=extra, policy=self.policy,
                    joint_threshold=(int(self.policy[4:]) / 100 if self.policy.startswith("gate") else None),
                    duration=span / 10, joint_seconds=[s / 10 for s in sorted(self.joint)],
                    scales=windows, joint_scores=joint_values, confirmation=confirmation)
