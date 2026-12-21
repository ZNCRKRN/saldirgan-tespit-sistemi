from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from app.ml.indoor_live import IndoorLiveScorer, prepare_views
from app.ml import indoor_video


class RegionalTest(TestCase):
    def test_crops_are_overlapping_strips_without_modifying_original(self):
        frame = np.arange(15 * 25 * 3, dtype=np.uint8).reshape(15, 25, 3)
        original = frame.copy()
        views = prepare_views(frame, True)
        self.assertEqual(views.shape, (4, 112, 112, 3))
        np.testing.assert_array_equal(views[0], prepare_views(frame, False)[0])
        for view, start in zip(views[1:], (0, 5, 10)):
            np.testing.assert_array_equal(view, indoor_video.frame_rgb(frame[:, start:start+15]))
        np.testing.assert_array_equal(frame, original)

    def scorer(self, outputs, count=1):
        model = Mock(side_effect=[torch.tensor(vals, dtype=torch.float32) for vals in outputs])
        with TemporaryDirectory() as d:
            file = Path(d) / "test.pt"
            file.touch()
            with patch.object(indoor_video, "load_model", return_value=(model, "cpu", 0.82)):
                return IndoorLiveScorer(file, count, regional=True)

    def test_votes_are_per_window_not_per_frame_or_across_time(self):
        scorer = self.scorer([[4, -4, -4, -4], [-4, -4, 4, -4], [-4, 4, 4, -4]])
        frame = np.zeros((16, 24, 3), np.uint8)
        for index in range(32):
            self.assertFalse(scorer.update(frame, index / 10).has_attacker)
            if index == 16:
                self.assertEqual(scorer.full_streak, 1)
                self.assertEqual(scorer.net.call_args.args[0].shape, (4, 3, 16, 112, 112))
        self.assertTrue(scorer.update(frame, 3.2).has_attacker)
        self.assertEqual(scorer.full_streak, 0)
        self.assertEqual(scorer.net.call_count, 3)

    def test_consecutive_window_requirement_and_gap_reset(self):
        scorer = self.scorer([[4, 4, -4, -4], [4, -4, 4, -4]], 2)
        frame = np.zeros((16, 24, 3), np.uint8)
        for index in range(24):
            self.assertFalse(scorer.update(frame, index / 10).has_attacker)
        scorer.update(frame, 2.4)
        self.assertTrue(scorer.update(frame, 2.5).has_attacker)
        after_gap = scorer.update(frame, 3.5)
        self.assertTrue(after_gap.warming)
        self.assertFalse(after_gap.has_attacker)
        self.assertEqual(scorer.full_streak, 0)
        self.assertFalse(scorer.view_scores)
