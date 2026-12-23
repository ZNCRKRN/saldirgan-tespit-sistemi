from unittest import TestCase
from unittest.mock import patch

from app.ml.multiview import PairScorer
from app.ml.pair_support import alternatives, review_reasons, supports
from check_pair_thresholds import select, summary, sweep


def view(full):
    return dict(full=full, left=0., center=0., right=0.)


class Stub:
    def update(self, frame, timestamp):
        self.view_scores = frame
        self.score = frame["full"]


class TestSupport(TestCase):
    def test_pair_requires_full_score_and_both_votes(self):
        prev = [{}, {}]
        self.assertEqual(supports([view(.82), view(0)], prev, "review"), (False, False))
        self.assertEqual(supports([view(.82), view(.82)], prev, "alarm"), (True, False))
        crop = dict(view(.81), center=.99)
        self.assertEqual(supports([crop, crop], [crop, crop], "alarm"), (False, False))

    def test_consecutive_same_camera(self):
        a, b = view(.9), view(.899)
        self.assertFalse(supports([a, b], [b, a], "review")[1])
        self.assertTrue(supports([b, a], [b, a], "review")[1])
        self.assertFalse(review_reasons([a, a], [a, a], "alarm", None))
        self.assertFalse(review_reasons([a, a], [a, a], "alarm", {"alarm": True}))

    def test_separate_from_decision_and_gap_resets_support(self):
        with patch("app.ml.multiview.IndoorLiveScorer", side_effect=[Stub(), Stub()]):
            scorer = PairScorer(None)
        scorer.fusion = dict(weights=[0.] * 8, threshold=.48, bias=-2., version="test")
        def step(t, other=0.):
            return scorer.update([view(.92), view(other)], t)
        self.assertFalse(step(1.6)["review_reasons"])
        second = step(2.4)
        self.assertTrue(second["review_reasons"])
        self.assertEqual(second["state"], "review")
        self.assertFalse(second["fusion"]["alarm"])
        self.assertFalse(step(4.)["review_reasons"])
        self.assertEqual(step(4.8, .83)["state"], "alarm")

    def test_threshold_and_selection(self):
        self.assertTrue(alternatives(.48, .48, False, False)["model"])
        self.assertFalse(alternatives(.47, .48, True, True)["model"])
        rows = [dict(peak=.46, threshold=.48, label=1, first=dict(model=None, supported=0)),
                dict(peak=.39, threshold=.48, label=0, first=dict(model=None, supported=None))]
        self.assertEqual(select(summary(rows)), "supported")
        self.assertIn(dict(offset=-2, tp=1, fp=0), sweep(rows))
