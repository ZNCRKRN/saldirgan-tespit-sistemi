import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from app.ml.multiview import PairScorer, reasons, combine
from app.paired_video import Replay, catalog
from app.routers.multiview import live_sources, LivePair
from pair_test import metrics


def scores(a=0, b=0, c=0, d=0):
    return dict(full=a, left=b, center=c, right=d)


class TestPair(TestCase):
    def test_thresholds_and_distinct_views(self):
        self.assertTrue(reasons(scores(.82), {}))
        self.assertFalse(reasons(scores(0, .90), {}))
        self.assertTrue(reasons(scores(0, .901), {}))
        self.assertTrue(reasons(scores(0, .82, .85), {}))
        self.assertFalse(reasons(scores(.70, .81075, .84436), {}))
        self.assertFalse(reasons(scores(.77, .81, .78), {}))
        self.assertTrue(reasons(scores(.78, .81, .78), {}))

    def test_persistence_needs_same_crop(self):
        self.assertFalse(reasons(scores(0, .81), scores(0, 0, .81)))
        self.assertTrue(reasons(scores(0, .81), scores(0, .81)))

    def test_review_is_not_confirmation(self):
        self.assertEqual(combine([False, False]), "quiet")
        self.assertEqual(combine([False, True]), "review")
        self.assertEqual(combine([True, True]), "alarm")
        self.assertEqual(combine([True, None]), "warming")

    def test_fresh_windows_and_stream_reset(self):
        class Stub:
            score = None
            view_scores = None

            def update(self, frame, timestamp):
                if frame != "same":
                    self.view_scores = frame
                    self.score = None if not frame else .1

        with patch("app.ml.multiview.IndoorLiveScorer", side_effect=[Stub(), Stub()]):
            s = PairScorer(None)
        self.assertEqual(s.update([scores(0, .81), scores(.88)], 1.6)["state"], "review")
        self.assertIsNone(s.update(["same", "same"], 1.7))
        self.assertEqual(s.update([scores(0, .81), scores(.91)], 2.4)["state"], "alarm")
        self.assertIsNone(s.update([{}, {}], 3.5))
        self.assertEqual(s.update([scores(0, .81), scores()], 5.1)["state"], "quiet")

    def test_source_guard(self):
        def camera(source, zone):
            return SimpleNamespace(source=source, zone=zone, is_active=True)
        with patch("app.routers.multiview.SessionLocal") as session:
            get = session.return_value.__enter__.return_value.get
            for other in (camera("0", "X"), camera("01", "Y"), camera("demo", "X")):
                get.side_effect = [camera("0", "X"), other]
                with self.assertRaises(ValueError):
                    live_sources(1, 2)
            get.side_effect = [camera("0", "X"), camera("1", " x ")]
            self.assertEqual(live_sources(1, 2), ["0", "1"])

    def test_slow_consumer_skips_stale_pairs(self):
        with patch("app.routers.multiview.threading.Thread") as worker, \
                patch("app.routers.multiview.time.monotonic", return_value=10.0):
            live = LivePair(["0", "1"])
            self.assertEqual(worker.call_count, 3)
            for idx in range(7):
                live.pending.append((9., (idx, [], 0), (0, 0), 0., 0, False))
            self.assertEqual(len(live.pending), 4)
            live.pending.append((9.95, (7, ["A", "B"], .1), (0, 0), .1, 0, False))
            self.assertEqual(live.read(), (7, ["A", "B"], .1))
            live.close()
            with self.assertRaises(ValueError):
                live.read()

    def test_catalog_confines_recordings(self):
        with TemporaryDirectory() as root, patch("app.paired_video.ROOT", Path(root)/"pairs"):
            d = Path(root)/"pairs"
            d.mkdir()
            (d/"left.mp4").touch()
            (d.parent/"right.mp4").touch()
            (d/"pairs.json").write_text(json.dumps([
                dict(id="A", files=["left.mp4","../right.mp4"], offset=[0,0])]))
            self.assertEqual(catalog(), {})

    def test_offset_and_common_end(self):
        class FakeCapture:
            def __init__(self, n):
                self.pos = -1
                self.n = n

            def isOpened(self):
                return True

            def get(self, _):
                return 30

            def grab(self):
                self.pos += 1
                return self.pos < self.n

            def retrieve(self):
                return True, self.pos

            def release(self):
                pass

        with patch("app.paired_video.cv2.VideoCapture", side_effect=[FakeCapture(90), FakeCapture(7)]):
            replay = Replay({"files":["A","B"], "offset":[0,2]})
        self.assertEqual(replay.read(), (0, [0, 2], 0))
        self.assertEqual(replay.read(), (.1, [3, 5], 0))
        self.assertIsNone(replay.read())
        replay.close()

    def test_clip_count_not_window_count(self):
        rows = [dict(label=1, a=True, b=True, either=True, both=False)]
        self.assertEqual(metrics(rows)["both"]["fn"], 1)
