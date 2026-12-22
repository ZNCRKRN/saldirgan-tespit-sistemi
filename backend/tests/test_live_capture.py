from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from app.live_capture import LatestCamera, is_live
from app.motion_clock import MotionClock, estimate_delay
from app.routers.multiview import align_frames, LivePair


class CaptureTest(TestCase):
    def test_no_file_drain(self):
        self.assertTrue(is_live("0"))
        self.assertTrue(is_live("rtsp://localhost/feed"))
        self.assertFalse(is_live("example.mp4"))
        self.assertFalse(is_live("demo"))

    def test_latest_only_and_no_reuse(self):
        with patch("app.live_capture.threading.Thread"), patch("app.live_capture.time.monotonic", return_value=2.):
            cam = LatestCamera("0", Mock())
            cam.frames.extend([(1.8, "old"), (1.95, "new")])
            self.assertEqual(len(cam.frames), 1)
            self.assertEqual(cam.read(0), (0, 1.95, "new"))
            self.assertIsNone(cam.read(0))
            cam.close()

    def test_disconnect_expires_old_frames_and_releases_before_retry(self):
        with patch("app.live_capture.threading.Thread"):
            cam = LatestCamera("0", Mock())
            cap = Mock()
            cap.read.side_effect = [(True, "frame"), (False, None)]
            cam.stop.wait = Mock(return_value=True)
            cam._run("0", lambda _: cap)
            self.assertEqual(cam.snapshot(), (1, ()))
            cap.release.assert_called_once()
            cam.stop.wait.assert_called_once_with(.5)

    def test_delay_both_directions_and_no_stale_duplicates(self):
        a = [(8.67, "older"), (8.70, "a"), (9., "newest")]
        b = [(9., "b")]
        self.assertEqual(align_frames([a,b],[0,0],9.,.3), [a[1],b[0]])
        self.assertEqual(align_frames([b,a],[0,0],9.,-.3), [b[0],a[1]])
        self.assertIsNone(align_frames([a,b],[8.70,9.],9.,.3))
        self.assertIsNone(align_frames([a,b],[0,0],10.,.3))
        self.assertIsNone(align_frames([a[2:],b],[0,0],9.,.3))
        with self.assertRaises(ValueError):
            LivePair(["0","1"], 501)

    def test_motion_synchronization_requires_distinct_peak(self):
        values = np.random.default_rng(42).normal(5., 2., 65)
        lagged = np.roll(values, 3)
        self.assertEqual(estimate_delay(values, lagged), 300)
        self.assertEqual(estimate_delay(lagged, values), -300)
        self.assertIsNone(estimate_delay([1]*65, [1]*65))
        self.assertIsNone(estimate_delay([1,5]*30, [5,1]*30))
        self.assertIsNone(estimate_delay(values[:20], lagged[:20]))

    def test_fixed_grid_tolerates_scheduler_jitter_and_stops_on_missing_motion(self):
        rng = np.random.default_rng(832)
        levels = rng.integers(30, 220, size=100)
        frames = [np.full((36, 64, 3), level, np.uint8) for level in levels]
        clock = MotionClock()
        quiet = MotionClock()
        for i in range(0, 96, 2):
            times = [(j * .1, j) for j in range(max(0, i - 5), i + 1)]
            history = [[(t, frames[max(0, j - lag)]) for t, j in times] for lag in (0, 3)]
            now = i * .1 + (.03 if i % 4 else .01)
            clock.observe(history, now)
            quiet.observe([[(t, frames[0]) for t, _ in times]] * 2, now)
        self.assertEqual(clock.locked_ms, 300)
        self.assertIsNone(quiet.locked_ms)

    def test_failed_open_does_not_count_as_a_reconnection(self):
        with patch("app.live_capture.threading.Thread"):
            cam = LatestCamera("0", Mock())
            cam.stop.wait = Mock(return_value=True)
            cam._run("0", Mock(side_effect=OSError()))
            self.assertEqual(cam.snapshot(), (0, ()))
