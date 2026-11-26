from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np
import torch

from app.ml import indoor_video


class ShortCapture:
    """Small decodable clip with an intentionally inaccurate container length."""

    def __init__(self, n, header_length):
        self.n = n
        self.header_length = header_length
        self.pos = 0

    def get(self, key):
        return 10.0 if key == cv2.CAP_PROP_FPS else self.header_length

    def grab(self):
        self.pos += 1
        return self.pos <= self.n

    def read(self):
        return self.grab(), np.zeros((12, 20, 3), dtype=np.uint8)

    def release(self):
        pass


class IndoorVideoTest(TestCase):
    def test_uses_decodable_length_for_the_final_alarm(self):
        def positive(batch):
            return torch.full((len(batch), 1), 4.0)

        with TemporaryDirectory() as directory:
            weight_path = Path(directory) / "model.pt"
            weight_path.touch()
            for header in (15, 85):
                with self.subTest(header=header), patch.object(
                    cv2, "VideoCapture", side_effect=lambda _: ShortCapture(32, header)
                ), patch.object(indoor_video, "load_model", return_value=(positive, "cpu", 0.82)):
                    result = indoor_video.analyze(Path("sample.mpg"), weight_path)
                    self.assertEqual(result["processed_frames"], 3)
                    self.assertEqual(len(result["intervals"]), 1)
                    self.assertEqual(result["intervals"][0]["end_s"], 3.2)

    def test_single_frame_and_empty_recordings(self):
        self.assertEqual(indoor_video.starts_for_video(1, 25), (1, [0]))
        with self.assertRaises(indoor_video.VideoReadError):
            indoor_video.starts_for_video(0, 25)
