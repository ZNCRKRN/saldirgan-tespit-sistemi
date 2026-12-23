"""Two views of the same scene. Each camera keeps its own temporal history."""
from .indoor_live import IndoorLiveScorer
from .pair_fusion import parameters, predict
from .pair_support import review_reasons


def reasons(views, previous):
    """One vote per view. Never combine two crops from different cameras."""
    first, second, third, _ = sorted(views.values(), reverse=True)
    rules = []
    if views["full"] >= 0.82:
        rules.append("Tam kare")
    if first > 0.90:
        rules.append("Tek yüksek skor")
    if first >= 0.85 and second >= 0.82:
        rules.append("İki görünüm")
    if third > 0.77:
        rules.append("Üç görünüm")
    if any(v > 0.80 and previous.get(k, 0) > 0.80 for k, v in views.items()):
        rules.append("Ardışık iki pencere")
    return rules


def combine(votes):
    if None in votes:
        return "warming"
    return ("quiet", "review", "alarm")[sum(votes)]


class PairScorer:
    """Score both views on one clock, with no state shared across sessions."""

    def __init__(self, model):
        self.fusion = parameters()
        self.scorers = [IndoorLiveScorer(model, regional=True) for _ in range(2)]
        self.previous = [{}, {}]
        self.last_decision = None

    def update(self, frames, timestamp):
        for s, frame in zip(self.scorers, frames, strict=True):
            s.update(frame, timestamp)
        if any(s.score is None for s in self.scorers):
            self.previous = [{}, {}]
            self.last_decision = None
            return None
        # The scorer replaces its score dictionary only for a new 1.6 s window.
        if self.previous[0] is self.scorers[0].view_scores:
            return None
        if self.last_decision is None or timestamp - self.last_decision > 1.3:
            self.previous = [{}, {}]
        scores = [s.view_scores for s in self.scorers]
        rules = [reasons(v, old) for v, old in zip(scores, self.previous)]
        state = combine([bool(r) for r in rules])
        fusion = predict(scores, self.fusion) if self.fusion else None
        extra = review_reasons(scores, self.previous, state, fusion)
        self.previous = scores
        self.last_decision = timestamp
        return dict(time=round(timestamp, 4), views=scores, reasons=rules,
                    state=state, fusion=fusion, review_reasons=extra)
