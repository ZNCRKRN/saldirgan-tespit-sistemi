from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from app.config import Settings
from app.ml import indoor_video
from app.ml.indoor_live import IndoorLiveScorer


class IndoorAlarmConfirmationTest(TestCase):
    def test_default_confirms_first_complete_positive_window(self):
        self.assertEqual(Settings.model_fields["r3d_live_consecutive_windows"].default, 1)
        net = Mock(return_value=torch.tensor(4.0))
        frame = np.zeros((16, 24, 3), dtype=np.uint8)
        with TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.pt"
            model_path.touch()
            with patch.object(indoor_video, "load_model", return_value=(net, "cpu", 0.82)):
                scorer = IndoorLiveScorer(model_path)
            for index in range(16):
                self.assertFalse(scorer.update(frame, index / 10).has_attacker)
            self.assertTrue(scorer.update(frame, 1.6).has_attacker)
            net.assert_called_once()

    def test_full_frame_decisions_include_exact_window_boundaries(self):
        net = Mock(return_value=torch.tensor(4.0))
        frame = np.zeros((16, 24, 3), dtype=np.uint8)
        with patch.object(indoor_video, "load_model", return_value=(net, "cpu", 0.82)):
            scorer = IndoorLiveScorer(Path(__file__))
        ends = []
        for tick in range(65):
            before = net.call_count
            scorer.update(frame, tick / 10)
            if net.call_count != before:
                ends.append(tick)
                self.assertEqual(tuple(scorer.view_scores), ("full",))
        self.assertEqual(ends, [16, 24, 32, 40, 48, 56, 64])

    def test_a_real_early_frame_does_not_trigger_inference(self):
        net = Mock(return_value=torch.tensor(4.0))
        frame = np.zeros((16, 24, 3), dtype=np.uint8)
        with patch.object(indoor_video, "load_model", return_value=(net, "cpu", 0.82)):
            scorer = IndoorLiveScorer(Path(__file__))
        for tick in range(24):
            scorer.update(frame, tick / 10)
        scorer.update(frame, 2.39999)
        self.assertEqual(net.call_count, 1)
        scorer.update(frame, 2.4)
        self.assertEqual(net.call_count, 2)

    def test_only_new_windows_count_and_a_low_score_clears_the_streak(self):
        net = Mock(side_effect=[torch.tensor(float(score)) for score in (4, 4, -4, 4, 4)])
        frame = np.zeros((16, 24, 3), dtype=np.uint8)
        new_window_states = []
        with TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.pt"
            model_path.touch()
            with patch.object(indoor_video, "load_model", return_value=(net, "cpu", 0.82)):
                scorer = IndoorLiveScorer(model_path, consecutive_windows=2)
            for index in range(50):
                prior_count = net.call_count
                result = scorer.update(frame, index / 10)
                if net.call_count != prior_count:
                    new_window_states.append(result.has_attacker)
                else:
                    self.assertEqual(result.has_attacker, new_window_states[-1] if new_window_states else False)
        self.assertEqual(new_window_states, [False, True, False, False, True])

    def test_a_source_clock_gap_clears_the_streak(self):
        net = Mock(return_value=torch.tensor(4.0))
        frame = np.zeros((16, 24, 3), dtype=np.uint8)
        with TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.pt"
            model_path.touch()
            with patch.object(indoor_video, "load_model", return_value=(net, "cpu", 0.82)):
                scorer = IndoorLiveScorer(model_path, consecutive_windows=2)
            for index in range(26):
                result = scorer.update(frame, index / 10)
            self.assertTrue(result.has_attacker)
            result = scorer.update(frame, 3.5)
            self.assertTrue(result.warming)
            self.assertFalse(result.has_attacker)
            for index in range(36, 53):
                result = scorer.update(frame, index / 10)
            self.assertFalse(result.warming)
            self.assertFalse(result.has_attacker)


class WarmUpTests(TestCase):
    def test_warmup_is_per_network_and_batch_size_without_a_real_decision(self):
        scorer = IndoorLiveScorer.__new__(IndoorLiveScorer)
        scorer.net = Mock()
        scorer.score_views = Mock()
        scorer.regional = False
        scorer.device = 'cpu'
        scorer.warm_up()
        scorer.score_views.assert_not_called()
        scorer.device = 'cuda'
        scorer.warm_up()
        scorer.warm_up()
        self.assertEqual(scorer.score_views.call_count, 1)
        self.assertEqual(scorer.score_views.call_args.args[0].shape, (16, 1, 112, 112, 3))
        scorer.regional = True
        scorer.warm_up()
        self.assertEqual(scorer.score_views.call_count, 2)
        self.assertEqual(scorer.score_views.call_args.args[0].shape, (16, 4, 112, 112, 3))
        self.assertFalse(hasattr(scorer, 'score'))
