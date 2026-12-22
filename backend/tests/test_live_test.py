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
            patch.object(stream, "get_pipeline"),
            patch.object(stream, "HostMonitor", return_value=host),
            patch.object(stream, "LatestCamera", return_value=cap),
            patch.object(stream, "_encode_jpeg", return_value="test"),
            patch.object(stream, "_save_snapshot") as save,
            patch.object(stream.crud, "record_scene_alarm") as record,
            patch("app.ml.indoor_live.IndoorLiveScorer", return_value=scorer),
            patch.object(stream.Path, "is_file", side_effect=[True, False]),
        ):
            await stream.live_test(ws, 1)
        message = ws.send_json.await_args_list[0].args[0]
        self.assertTrue(message["result"]["has_attacker"])
        self.assertEqual(message["test"]["source_kind"], "camera")
        self.assertIsNone(message["alert"])
        save.assert_not_called()
        record.assert_not_called()
        host.close.assert_awaited_once()
        cap.close.assert_called_once()
        db.close.assert_called_once()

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
