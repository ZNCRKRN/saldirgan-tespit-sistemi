from unittest import TestCase
from unittest.mock import patch

import numpy as np

from app.ml.temporal_alarm import scale_votes, gated_votes, temporal_confirmation
from app.ml.window_bank import POLICIES, TemporalPairScorer, WindowBank, sample_indices
from check_temporal_alarm import choose, first_times, stats, promotion_check


def view(x):
    return dict(full=x, left=0., center=0., right=0.)


def pair(x=.85):
    return dict(state="alarm", views=[view(x), view(.82)])


class FakeScorer:
    def __init__(self):
        self.calls = []

    def score_views(self, clip):
        self.calls.append(clip.tolist())
        return view(float(clip[-1]))


class TemporalAlarmTest(TestCase):
    def test_no_joint_vote_no_alarm(self):
        a = dict(state="review", views=[view(.99), view(0)])
        b = dict(state="review", views=[view(0), view(.99)])
        votes, joint = scale_votes({8: a, 12: b}, {8, 12})
        self.assertFalse(joint)
        self.assertFalse(any(votes.values()))
        self.assertEqual(set(votes) | set(gated_votes({}, None)), set(POLICIES))

    def test_gate_requires_an_actual_joint_vote(self):
        model = dict(bias=0., weights=[0.] * 8, version="stub", threshold=.48)
        a = dict(state="review", views=[view(.99), view(0)])
        self.assertFalse(any(gated_votes({8: a}, model).values()))
        votes = gated_votes({8: pair()}, model)
        self.assertTrue(votes["gate48"])
        self.assertFalse(votes["gate55"])

    def test_timed_thresholds_and_same_window_constraint(self):
        self.assertIsNone(temporal_confirmation({}))
        self.assertIsNone(temporal_confirmation({8: .4799}))
        self.assertIsNone(temporal_confirmation({12: .399, 16: .3499}))
        self.assertTrue(temporal_confirmation({8: .48}))
        self.assertTrue(temporal_confirmation({12: .40}))
        self.assertTrue(temporal_confirmation({16: .40}))
        self.assertTrue(temporal_confirmation({8: .35, 12: .35}))
        # Two disconnected signals from different end times must not combine.
        with patch("check_temporal_alarm.parameters", return_value=dict(
                weights=[0.] * 8, threshold=.48, bias=-.5, version="stub")):
            baseline = dict(id="V", label=1, windows=[])
            trial = dict(id="V", label=1, windows={
                "8": [dict(pair(), time=1.2)], "12": [dict(pair(), time=1.6)]})
            self.assertIsNone(first_times(baseline, trial)["first"]["timed"])
            trial["windows"]["12"][0]["time"] = 1.2
            self.assertEqual(first_times(baseline, trial)["first"]["timed"], 1.2)

    @patch("app.ml.window_bank.prepare_views", side_effect=lambda frame, _: frame)
    def test_timed_alarm_without_standalone_model_suggestion(self, _):
        with patch("app.ml.window_bank.IndoorLiveScorer", return_value=FakeScorer()), \
                patch("app.ml.window_bank.parameters", return_value=dict(
                    weights=[0.] * 8, threshold=.48, bias=-.5, version="stub")):
            scorer = TemporalPairScorer(None, "timed")
        events = [scorer.update([.82, .82], i / 10) for i in range(13)]
        self.assertEqual(events[8]["state"], "review")
        self.assertEqual(events[12]["state"], "alarm")
        self.assertTrue(events[12]["confirmation"])
        self.assertFalse(events[12]["fusion"]["alarm"])
        self.assertEqual(set(events[12]["joint_scores"]), {8, 12})

    def test_multiple_scales_and_temporal_confirmation(self):
        votes, joint = scale_votes({8: pair(), 12: pair()}, set())
        self.assertTrue(votes["two"])
        self.assertFalse(votes["all"])
        self.assertFalse(votes["repeat12"])
        self.assertTrue(scale_votes({12: pair()}, joint)[0]["repeat12"])
        self.assertFalse(scale_votes({16: pair()}, joint)[0]["repeat16"])
        self.assertTrue(scale_votes({12: pair(.9)}, set())[0]["repeat12"])

    @patch("app.ml.window_bank.prepare_views", side_effect=lambda frame, _: frame)
    def test_no_future_frames_and_real_time_clock(self, _):
        scorer = FakeScorer()
        bank = WindowBank(scorer)
        for tick in range(41):
            windows = bank.update([tick, tick + 100], tick / 10)
            expected = [s for s in (16, 12, 8) if tick % 4 == 0 and tick >= s]
            self.assertEqual(list(windows), expected)
            calls = scorer.calls
            for j, s in enumerate(expected):
                for c in range(2):
                    clip = calls[2 * (j-len(expected))+c]
                    self.assertEqual(clip, (sample_indices(s) + tick - s + c * 100).tolist())
        self.assertEqual(bank.last_decision, 4.0)

    @patch("app.ml.window_bank.prepare_views", side_effect=lambda frame, _: frame)
    def test_live_confirmation_gap_and_duplicate(self, _):
        with patch("app.ml.window_bank.IndoorLiveScorer", return_value=FakeScorer()), \
                patch("app.ml.window_bank.parameters", return_value=None):
            scorer = TemporalPairScorer(None, "repeat12")
        def step(t):
            return scorer.update([.84, .84], t)
        for i in range(12):
            self.assertIsNone(step(i / 10))
        self.assertEqual(step(1.2)["state"], "review")
        for i in range(13, 16):
            self.assertIsNone(step(i / 10))
        alert = step(1.6)
        self.assertEqual(alert["state"], "alarm")
        self.assertEqual(alert["joint_seconds"], [1.2])
        self.assertEqual(alert["review_reasons"], [])
        self.assertIsNone(step(2.5))
        self.assertIsNone(scorer.last_decision)
        for i in range(1, 12):
            self.assertIsNone(step(2.5 + i / 10))
        self.assertEqual(step(3.7)["state"], "review")
        self.assertIsNone(step(3.7))
        self.assertIsNone(scorer.last_decision)

    def test_first_alarm_only_and_no_review_credit(self):
        baseline = dict(id="V", label=1, windows=[dict(state="review", time=1.6,
                                                       review_reasons=["test"], fusion={"alarm": True})])
        trial = dict(id="V", label=1, windows={"12": [dict(pair(), time=t) for t in [1.2, 2., 2.4]]})
        row = first_times(baseline, trial)
        self.assertIsNone(row["first"]["original"])
        self.assertEqual(row["first"]["repeat12"], 2.4)
        self.assertEqual(stats([row])["dense12"]["tp"], 1)

    def test_both_views_must_be_present_in_one_supported_window(self):
        weak = dict(state="alarm", views=[view(.81), view(.81)])
        rich = dict(state="review", views=[view(.92), view(.12)])
        self.assertFalse(scale_votes({12: weak, 16: rich}, set())[0]["confirmed"])
        self.assertTrue(scale_votes({12: pair()}, set())[0]["confirmed12"])

    def test_guard_declines_regression_on_external_negatives(self):
        stats_ok = dict(original=dict(tp=9, fp=2), dense8=dict(tp=10, fp=2))
        sample = dict(metrics=stats_ok)
        report = dict(policy="dense8", dev=sample, test=sample, all=stats_ok)
        self.assertFalse(promotion_check(report))
        external = dict(original=dict(tp=0, fp=0), dense8=dict(tp=0, fp=1))
        report["external"] = dict(metrics=external)
        self.assertFalse(promotion_check(report))
        external["dense8"]["fp"] = 0
        self.assertTrue(promotion_check(report))

    def test_selection_does_not_trade_away_recall_or_add_false_alarms(self):
        m = dict(original=dict(tp=9, fn=1, fp=2, tn=8), missed=dict(tp=8, fp=0),
                 noisy=dict(tp=10, fp=3))
        self.assertEqual(choose(m), "original")
        self.assertEqual(choose(dict(m, better=dict(tp=9, fp=1))), "better")
