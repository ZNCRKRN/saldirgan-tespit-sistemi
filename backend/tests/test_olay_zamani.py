from unittest import TestCase

from app.ml.olay_zamani import estimate


class TimingTests(TestCase):
    def test_interpolates_boundaries_and_reports_peak_frame(self):
        result = estimate([0, 8, 16], [0.25, 1., 0.25], 16, 32, 0.82, 0.625, 0)
        self.assertEqual(result, [(12, 20, 16, 1.)])

    def test_weak_regions_require_a_strong_alarm(self):
        self.assertEqual(estimate([0, 8], [0.65, 0.65], 16, 24, 0.82, 0.5, 0), [])
        self.assertEqual(estimate([0], [0.9], 1, 1, 0.82, 0.5, 0), [(0, 1, 0, 0.9)])

    def test_gap_merges_nearby_support_and_preserves_strongest_peak(self):
        scores = [0.9, 0.3, 0.95]
        distinct = estimate([0, 8, 16], scores, 16, 32, 0.82, 0.6, 0)
        self.assertEqual(len(distinct), 2)
        self.assertEqual(estimate([0, 8, 16], scores, 16, 32, 0.82, 0.6, 8),
                         [(0, 32, 24, 0.95)])
