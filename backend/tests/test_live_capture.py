from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from app.live_capture import CameraGrid, LatestCamera, is_live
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


class CameraGridTests(TestCase):
    def test_input_frame_step_is_independent_of_small_network_jitter(self):
        for rate in (15, 24, 25, 30, 50, 60):
            grid = CameraGrid(rate)
            frames = []
            for i in range(rate * 6):
                arrival = i / rate + (.004 if i % 2 else 0.)
                stamp = grid.sample(arrival)
                if stamp is not None:
                    frames.append((i, stamp))
            self.assertEqual([t for _, t in frames], [n / 10 for n in range(60)])
            self.assertTrue(all(abs(i - t * rate) <= .5001 for i, t in frames))
            if rate == 30:
                self.assertEqual([i for i, _ in frames], list(range(0, 180, 3)))

    def test_missing_or_wrong_rate_is_estimated_from_delivery(self):
        for rate in (float("nan"), 0, 60):
            grid = CameraGrid(rate)
            stamps = [(i, grid.sample(i / 20)) for i in range(100)]
            self.assertEqual(grid.fps, 20)
            keep = [i for i, t in stamps if t is not None and i >= 40]
            self.assertEqual(len(keep), 30)
            self.assertTrue(all(b - a == 2 for a, b in zip(keep, keep[1:])))

    def test_slow_camera_has_no_duplicate_and_gap_resets_the_window(self):
        grid = CameraGrid(5)
        times = [grid.sample(n / 5) for n in range(12)]
        self.assertTrue(all(a < b for a, b in zip(times, times[1:])))
        self.assertGreater(grid.sample(3.3) - times[-1], .5)

    def test_reader_consumes_short_backlog_in_order_and_drops_stale_frames(self):
        with patch("app.live_capture.threading.Thread"), patch(
                "app.live_capture.time.monotonic", return_value=9.):
            cam = LatestCamera("0", Mock(), regular=True)
            cam.pending.extend([(8.55, .2, "stale"), (8.72, .3, "a"), (8.81, .4, "b")])
            self.assertEqual(cam.read(0), (0, .3, "a"))
            self.assertEqual(cam.read(0), (0, .4, "b"))
            self.assertIsNone(cam.read(0))
            cam.close()
        with self.assertRaises(ValueError):
            LatestCamera("0", Mock(), regular=True, history=True)

    def test_reader_sampling_and_disconnect_cleanup(self):
        with patch("app.live_capture.threading.Thread"):
            cam = LatestCamera("0", Mock(), regular=True)
            cap = Mock()
            cap.get.return_value = 30
            seen = []

            def frames():
                for i in range(90):
                    yield True, np.array([i])
                seen.extend((stamp, int(frame[0])) for _, stamp, frame in cam.pending)
                yield False, None

            cap.read.side_effect = frames()
            cam.stop.wait = Mock(return_value=True)
            with patch("app.live_capture.time.monotonic", side_effect=[i/30 for i in range(90)]):
                cam._run("0", lambda _: cap)
            self.assertEqual(seen, [(n/10, n*3) for n in range(24, 30)])
            self.assertFalse(cam.pending)
            self.assertEqual(cam.generation, 1)
            cap.release.assert_called_once()

    def test_http_startup_keeps_slow_frames_and_preserves_fast_grid(self):
        for rate in (10, 30):
            clock = CameraGrid(0.)
            got = [(i, clock.sample(20 + i / rate)) for i in range(3 * rate)]
            actual = [(i, t) for i, t in got if t is not None]
            self.assertEqual(actual, [(n * (rate // 10), n / 10) for n in range(30)])

    def test_startup_burst_does_not_duplicate_or_reverse_frames(self):
        clock = CameraGrid(0.)
        samples = [clock.sample(t) for t in [0., 0., .1, .17, .26, .36, .43, .52, .7]]
        stamps = [t for t in samples if t is not None]
        self.assertEqual(stamps, sorted(set(stamps)))

    def test_stalled_reads_followed_by_bursts_do_not_change_rate(self):
        grid = CameraGrid(0.)
        arrivals = [0., .03, .17, .29, .32, .47, .49, .51, .55]
        for t in arrivals:
            grid.sample(t)
        self.assertEqual(grid.fps, 30.)
        for n in range(1, 23):
            grid.sample(.55 + n / 30)
        grid.sample(1.61)
        self.assertEqual(grid.fps, 30.)
