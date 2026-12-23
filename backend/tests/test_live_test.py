"""Verify rehearsal isolation without camera access, weights, or a production DB."""
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from app.ml.types import FrameResult
from app.routers import stream
from app.live_metrics import gpu_usage


class RehearsalTests(IsolatedAsyncioTestCase):
    async def test_alarm_never_writes_snapshot_or_event(self):
        ws = AsyncMock()
        cap = Mock()
        cap.read.side_effect = [(0, 0., np.zeros((8, 8, 3), dtype=np.uint8)),
                                stream.WebSocketDisconnect()]
        db = Mock()
        db.get.return_value = SimpleNamespace(source="0", is_active=True)
        scorer = Mock(threshold=0.82, consecutive_windows=1)
        scorer.update.return_value = FrameResult(
            frame_index=1, scene_threat=0.93, has_attacker=True, model_name="R3D-18"
        )
        host = SimpleNamespace(latest={"cpu": 5, "gpu": None, "ram": 37}, close=AsyncMock())
        with (
            patch.object(stream, "SessionLocal", return_value=db),
            patch.object(stream, "get_pipeline") as pipeline,
            patch.object(stream, "HostMonitor", return_value=host),
            patch.object(stream, "LatestCamera", return_value=cap),
            patch.object(stream, "_encode_jpeg", return_value="test"),
            patch.object(stream, "_save_snapshot") as save,
            patch.object(stream.crud, "record_scene_alarm") as record,
            patch("app.ml.indoor_live.IndoorLiveScorer", return_value=scorer),
            patch.object(stream.Path, "is_file", side_effect=[True, False]),
        ):
            pipeline.return_value.annotate.return_value = np.zeros((360, 960, 3), dtype=np.uint8)
            await stream.live_test(ws, 1)
        scorer.warm_up.assert_called_once_with()
        message = ws.send_json.await_args_list[0].args[0]
        self.assertTrue(message["result"]["has_attacker"])
        self.assertEqual(message["test"]["source_kind"], "camera")
        self.assertEqual(message["test"]["target_fps"], 10)
        self.assertIsNone(message["alert"])
        save.assert_not_called()
        record.assert_not_called()
        host.close.assert_awaited_once()
        cap.close.assert_called_once()
        db.close.assert_called_once()

    async def test_indoor_monitor_uses_the_same_grid_and_restarts_on_reconnect(self):
        ws = AsyncMock()
        feed = Mock()
        frame = np.zeros((18, 32, 3), dtype=np.uint8)
        feed.read.side_effect = [(0, .9, frame), None, (1, 0., frame), stream.WebSocketDisconnect()]
        db = Mock()
        db.get.return_value = SimpleNamespace(source="0", is_active=True)
        first, second = Mock(threshold=.82), Mock(threshold=.82)
        for scorer in [first, second]:
            scorer.update.return_value = FrameResult(frame_index=1, warming=True, model_name="R3D-18")
        with (
            patch.object(stream, "SessionLocal", return_value=db),
            patch.object(stream, "get_pipeline") as pipeline,
            patch.object(stream, "LatestCamera", return_value=feed) as reader,
            patch.object(stream, "_encode_jpeg", return_value="jpeg"),
            patch.object(stream.crud, "record_scene_alarm") as record,
            patch("app.ml.indoor_live.IndoorLiveScorer", side_effect=[first, second]),
            patch.object(stream.Path, "is_file", return_value=True),
        ):
            pipeline.return_value.annotate.return_value = frame
            await stream.stream(ws, 1, mode="indoor")
        reader.assert_called_once_with("0", stream._open_capture, regular=True)
        first.update.assert_called_once_with(frame, .9)
        second.update.assert_called_once_with(frame, 0.)
        responses = [call.args[0] for call in ws.send_json.await_args_list]
        self.assertEqual(sum("image" in msg for msg in responses), 2)
        self.assertTrue(any(msg.get("retrying") for msg in responses))
        self.assertFalse(any("error" in msg for msg in responses))
        record.assert_not_called()
        feed.close.assert_called_once()

    async def test_disabled_or_demo_source_never_opens(self):
        for source, enabled in [("demo", True), ("0", False)]:
            db = Mock()
            db.get.return_value = SimpleNamespace(source=source, is_active=enabled)
            ws = AsyncMock()
            with (
                patch.object(stream, "SessionLocal", return_value=db),
                patch.object(stream, "get_pipeline"),
                patch.object(stream, "_open_capture") as capture,
            ):
                await stream.live_test(ws, 1)
            capture.assert_not_called()
            self.assertIn("error", ws.send_json.await_args.args[0])

    def test_gpu_reading_is_optional(self):
        with patch("app.live_metrics.shutil.which", return_value=None):
            self.assertIsNone(gpu_usage())


class SnapshotTests(IsolatedAsyncioTestCase):
    async def test_small_preview_keeps_original_alarm_snapshot(self):
        ws = AsyncMock()
        feed = Mock()
        image = np.zeros((540, 960, 3), dtype=np.uint8)
        feed.read.side_effect = [(0, 2., image), stream.WebSocketDisconnect()]
        db = Mock()
        db.get.return_value = SimpleNamespace(source='0', is_active=True)
        scorer = Mock(threshold=.82)
        scorer.update.return_value = FrameResult(
            frame_index=20, scene_threat=.95, has_attacker=True, model_name='R3D-18')
        with (
            patch.object(stream, 'SessionLocal', return_value=db),
            patch.object(stream, 'get_pipeline') as pipeline,
            patch.object(stream, 'LatestCamera', return_value=feed),
            patch.object(stream, '_encode_jpeg', return_value='ok') as encode,
            patch.object(stream, '_save_snapshot') as save,
            patch.object(stream.settings, 'save_snapshots', True),
            patch.object(stream.crud, 'record_scene_alarm', return_value=None),
            patch('app.ml.indoor_live.IndoorLiveScorer', return_value=scorer),
            patch.object(stream.Path, 'is_file', return_value=True),
        ):
            pipeline.return_value.annotate.side_effect = lambda frame, *a, **kw: frame
            await stream.stream(ws, 1, mode='indoor')
        self.assertIs(scorer.update.call_args.args[0], image)
        self.assertEqual(encode.call_args.args[0].shape, (360, 640, 3))
        self.assertIs(save.call_args.args[1], image)
