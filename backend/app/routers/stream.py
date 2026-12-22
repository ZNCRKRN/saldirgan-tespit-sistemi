"""Canlı akış (WebSocket) ve video yükleyip analiz etme endpoint'leri.

WebSocket her karede şunu yayınlar:
  { "image": <jpeg-base64>, "result": {...}, "alert": {...}|null }
"""
from __future__ import annotations

import asyncio
import base64
import math
import time
import uuid
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session

from .. import crud
from ..live_metrics import HostMonitor
from ..live_capture import LatestCamera, is_live
from ..config import settings
from ..database import SessionLocal, get_db
from ..ml.demo_source import DemoScene
from ..ml import indoor_video
from ..ml.pipeline import get_pipeline

router = APIRouter(tags=["stream"])
INDOOR_WEIGHTS = "ubi_r3d18.pt"


def _encode_jpeg(frame) -> str:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return base64.b64encode(buf).decode("ascii") if ok else ""


def _save_snapshot(fpath: Path, frame) -> None:
    """Snapshot'ı diske yaz — ayar açıksa AES (Fernet) ile ŞİFRELİ
    (`.enc` uzantısıyla; form 2.6.1 veri güvenliği). Şifreleme
    kullanılamazsa düz JPEG'e geri düşer."""
    if settings.encrypt_snapshots:
        from ..security import encrypt_bytes

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        enc = encrypt_bytes(buf.tobytes()) if ok else None
        if enc is not None:
            fpath.with_suffix(fpath.suffix + ".enc").write_bytes(enc)
            return
    cv2.imwrite(str(fpath), frame)


def _open_capture(source: str):
    """Kamera kaynağını aç. '0' -> webcam, dosya yolu veya RTSP/HTTP URL.

    Webcam için Windows'ta DSHOW backend'i kullanılır (MSMF sık başarısız
    oluyor) ve birkaç kez denenir: tarayıcı yenilendiğinde eski bağlantı
    cihazı ~1-2 sn rehin tutabiliyor.
    """
    if not source.isdigit():
        if is_live(source):
            return cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000])
        return cv2.VideoCapture(source)

    idx = int(source)
    for attempt in range(3):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            # Tamponu küçült: en güncel kare gelsin (gecikme birikmesin)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
        time.sleep(0.8)  # cihazın serbest kalmasını bekle
    return cv2.VideoCapture(idx)  # son çare: varsayılan backend


class TimedFilePlayback:
    """Read a local camera recording once at its source rate."""

    def __init__(self, cap):
        self.cap = cap
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Kayıt kare hızı okunamadı.")
        self.started = time.monotonic()
        self.index = -1

    def read(self):
        remaining = self.started + (self.index + 1) / self.fps - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        target = max(self.index + 1, int((time.monotonic() - self.started) * self.fps))
        ok, frame = False, None
        while self.index < target:
            if not self.cap.grab():
                break
            self.index += 1
            if self.index == target:
                ok, frame = self.cap.retrieve()
        return ok, frame, self.index / self.fps


@router.websocket("/ws/stream/{camera_id}")
async def stream(websocket: WebSocket, camera_id: int, mode: Literal["standard", "indoor"] = "standard"):
    await _stream(websocket, camera_id, mode, testing=False)


@router.websocket("/ws/live-test/{camera_id}")
async def live_test(websocket: WebSocket, camera_id: int, regional: bool = False):
    """R3D-18 rehearsal only. Never persist events or snapshots."""
    await _stream(websocket, camera_id, "indoor", testing=True, regional=regional)


async def _stream(websocket: WebSocket, camera_id: int, mode: str, *, testing: bool, regional: bool = False):
    await websocket.accept()
    monitor = None
    pipeline = get_pipeline()
    db: Session = SessionLocal()

    cap = None
    demo = None
    indoor = None
    playback = None
    indoor_alarm_active = False
    feed = None
    generation = None
    try:
        from ..models import Camera

        cam = db.get(Camera, camera_id)
        source = cam.source if cam else "demo"
        zone = (getattr(cam, "zone", "") or "").strip() or None

        if mode == "indoor":
            if cam is None or source == "demo" or (testing and not cam.is_active):
                await websocket.send_json({"error": "R3D-18 için bir kamera veya video kaynağı seçin."})
                await websocket.close()
                return
            model_path = settings.model_dir / INDOOR_WEIGHTS
            if not model_path.is_file():
                await websocket.send_json({"error": "R3D-18 model dosyası bulunamadı."})
                await websocket.close()
                return
            from ..ml.indoor_live import IndoorLiveScorer

            indoor = await asyncio.to_thread(
                IndoorLiveScorer, model_path, settings.r3d_live_consecutive_windows, regional=regional,
            )

        demo = DemoScene() if source == "demo" else None
        # Açılış (webcam'de yeniden denemeli) olay döngüsünü kilitlemesin
        if demo is None and is_live(source):
            if indoor is not None:
                await asyncio.to_thread(indoor.warm_up)
            feed = LatestCamera(source, _open_capture, regular=indoor is not None)
        elif demo is None:
            cap = await asyncio.to_thread(_open_capture, source)
        if cap is not None and not cap.isOpened():
            await websocket.send_json({"error": "Kamera veya video kaynağı açılamadı."})
            await websocket.close()
            return

        if indoor is not None and cap is not None and Path(source).is_file():
            playback = TimedFilePlayback(cap)

        if testing:
            monitor = HostMonitor()
        # Sampled live cameras already pace the scorer. A second sleep would
        # leave it behind after every inference spike.
        regular = feed is not None and indoor is not None
        frame_interval = 0. if regular else 1.0 / max(settings.target_fps, 1)
        snapshot_cooldown = 0.0  # aynı olayı saniyede bir kez kaydet

        while True:
            tick = time.time()

            if feed is not None:
                sample = await asyncio.to_thread(feed.read)
                if sample is None:
                    await websocket.send_json({"retrying": True})
                    continue
                epoch, timestamp, frame = sample
                if generation is not None and epoch != generation:
                    if indoor is not None:
                        indoor = await asyncio.to_thread(
                            IndoorLiveScorer, model_path, settings.r3d_live_consecutive_windows,
                            regional=regional)
                        indoor_alarm_active = False
                    else:
                        pipeline.reset_stream(str(camera_id))
                    await websocket.send_json({"retrying": True})
                generation = epoch

            if indoor is not None:
                if feed is not None:
                    ok = True
                elif playback is not None:
                    ok, frame, timestamp = await asyncio.to_thread(playback.read)
                else:
                    ok, frame = await asyncio.to_thread(cap.read)
                    timestamp = time.monotonic()
                if not ok:
                    if playback is None:
                        await websocket.send_json({"error": "Kamera akışından kare alınamadı."})
                    await websocket.close()
                    return
                result = await asyncio.to_thread(indoor.update, frame, timestamp)
            elif demo is not None:
                # Demo sahnesi sentetik olduğundan gerçek (görüntü-tabanlı)
                # şiddet modeli yerine kişi-bazlı sezgisel sınıflandırıcı çalışır.
                frame, persons = demo.next()
                result = pipeline.process(frame, persons=persons)
            else:
                if feed is not None:
                    ok = True
                else:
                    ok, frame = await asyncio.to_thread(cap.read)
                if not ok:
                    # Dosya bittiyse başa sar (canlı his). Tamponu da sıfırla:
                    # son kareler + ilk kareler yan yana gelirse modele ani
                    # içerik sıçraması "şiddet" gibi görünebiliyor.
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    pipeline.reset_stream(str(camera_id))
                    await asyncio.sleep(0.05)
                    continue
                # Düşük ışıkta aydınlatma düzeltmesi (normal ışıkta no-op)
                frame = pipeline.enhance_frame(frame)
                # Gerçek şiddet modelini ayrı bir iş parçacığında çalıştır
                # (CPU çıkarımı olay döngüsünü kilitlemesin).
                scene = await asyncio.to_thread(
                    pipeline.score_scene, frame, str(camera_id), None, zone
                )
                if pipeline.clip is not None and scene is None:
                    # Isınma (tampon doluyor): sezgisel yedeğe DÜŞME — o,
                    # sentetik iskelet titremesinden sahte "saldırgan"
                    # alarmı üretebiliyor. Skoru 0 kabul et, bekle.
                    result = await asyncio.to_thread(
                        pipeline.process, frame,
                        warming=True, stream_id=str(camera_id),
                    )
                else:
                    result = await asyncio.to_thread(
                        pipeline.process, frame,
                        scene_score=scene, stream_id=str(camera_id),
                    )

            # Scale only the preview, before copying and drawing. Inference and
            # saved alarm snapshots retain the original camera resolution.
            preview = frame
            if regular and frame.shape[1] > 640:
                h, w = frame.shape[:2]
                preview = cv2.resize(frame, (640, max(1, round(h * 640 / w))),
                                     interpolation=cv2.INTER_LINEAR)
            annotated = pipeline.annotate(
                preview,
                result,
                stream_id=str(camera_id) if indoor is None else None,
                scene_only=indoor is not None,
            )

            # Saldırgan/şüpheli ise kalıcı kayıt + uyarı
            alert_payload = None
            alert = None
            if indoor is not None:
                if not testing and result.has_attacker and not indoor_alarm_active:
                    snap_path = None
                    if settings.save_snapshots:
                        fname = f"{uuid.uuid4().hex}.jpg"
                        snapshot = annotated
                        if preview is not frame:
                            snapshot = pipeline.annotate(frame, result, scene_only=True)
                        _save_snapshot(settings.snapshot_dir / fname, snapshot)
                        snap_path = f"/snapshots/{fname}"
                    alert = crud.record_scene_alarm(db, result.scene_threat, camera_id, snap_path)
                indoor_alarm_active = result.has_attacker
            elif result.persons and any(p.label != "normal" for p in result.persons):
                snap_path = None
                if (
                    settings.save_snapshots
                    and result.has_attacker
                    and tick > snapshot_cooldown
                ):
                    fname = f"{uuid.uuid4().hex}.jpg"
                    fpath = settings.snapshot_dir / fname
                    _save_snapshot(fpath, annotated)
                    snap_path = f"/snapshots/{fname}"
                    snapshot_cooldown = tick + 1.0

                alert = crud.record_frame_result(
                    db, result, camera_id=camera_id, snapshot_path=snap_path
                )
            if alert is not None:
                alert_payload = {
                    "id": alert.id,
                    "severity": alert.severity,
                    "message": alert.message,
                    "created_at": alert.created_at.isoformat(),
                }

            telemetry = {}
            if testing:
                telemetry["test"] = {
                    "regional": regional,
                    "source_kind": "replay" if playback is not None else "camera",
                    "source_time_s": timestamp if playback is not None else None,
                    "source_frame": playback.index if playback is not None else None,
                    "consecutive_windows": indoor.consecutive_windows,
                    "target_fps": 10 if regular else settings.target_fps,
                    "reconnects": generation or 0,
                    "host": monitor.latest,
                }
                if regional:
                    telemetry["test"]["views"] = indoor.view_scores
                    telemetry["test"]["full_alarm"] = indoor.full_streak >= indoor.consecutive_windows
            await websocket.send_json(
                {
                    **telemetry,
                    "image": _encode_jpeg(annotated),
                    "result": result.to_dict(),
                    "alert": alert_payload,
                    "mode": mode,
                    "threshold": indoor.threshold if indoor is not None else settings.threat_threshold,
                }
            )

            elapsed = time.time() - tick
            await asyncio.sleep(max(0.0, frame_interval - elapsed))

    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001
        try:
            await websocket.send_json({"error": "Test akışı durdu. Kaynağı ve modeli kontrol edin." if testing else str(exc)})
        except Exception:  # noqa: BLE001
            pass
    finally:
        if feed is not None:
            feed.stop.set()
        if cap is not None:
            cap.release()
        if mode == "standard":
            pipeline.reset_stream(str(camera_id))
        db.close()
        if feed is not None:
            await asyncio.to_thread(feed.close)
        if monitor is not None:
            await monitor.close()


@router.post("/api/analyze")
async def analyze_video(
    file: UploadFile = File(...),
    camera_id: int | None = None,
    db: Session = Depends(get_db),
    mode: Literal["standard", "indoor"] = "standard",
):
    """Yüklenen bir videoyu kare kare analiz eder ve özet döndürür.

    İş paketi 4: "test-doğrulama senaryoları" için toplu video analizi.
    """
    if not file.filename:
        raise HTTPException(400, "Dosya adı yok")

    dest = settings.upload_dir / f"{uuid.uuid4().hex}_{Path(file.filename).name}"
    if mode == "indoor":
        model_path = settings.model_dir / INDOOR_WEIGHTS
        if not model_path.is_file():
            raise HTTPException(503, "Kapalı alan modeli yüklü değil.")
        try:
            with dest.open("wb") as f:
                while chunk := await file.read(1024 * 1024):
                    f.write(chunk)
            result = await asyncio.to_thread(indoor_video.analyze, dest, model_path)
            return dict(filename=file.filename, **result)
        except indoor_video.VideoReadError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            dest.unlink(missing_ok=True)
    with dest.open("wb") as f:
        f.write(await file.read())

    pipeline = get_pipeline()
    cap = cv2.VideoCapture(str(dest))
    if not cap.isOpened():
        cap.release()
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "Video açılamadı (format desteklenmiyor olabilir)")

    max_threat = 0.0
    attacker_windows = 0
    alerts_created = 0
    window_details = []  # pencere-pencere detay (B2)

    if pipeline.clip is not None:
        # ── Gerçek model: videoyu pencerelere bölüp her birini sınıflandır ──
        # Eğitim dağılımıyla uyum: model ~5 sn'ye eşit yayılmış 20 kare
        # gördü; örnekleme adımı 20 karenin ~5 sn'yi kapsamasına göre seçilir.
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, round(fps / 4))
        frames = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                # Düşük ışıkta aydınlatma düzeltmesi (normal ışıkta no-op)
                frames.append(pipeline.enhance_frame(frame))
            idx += 1
        cap.release()

        n = pipeline.clip.num_frames
        if len(frames) <= n:
            windows = [frames] if frames else []
        else:
            num_win = min(12, max(1, len(frames) // n))
            starts = np.linspace(0, len(frames) - n, num_win, dtype=int)
            windows = [frames[s:s + n] for s in starts]

        for w in windows:
            score = pipeline.clip.infer(w)
            # Canlı akışla aynı hareket-enerjisi kapısı: düşük hareketli
            # pencerelerde (sohbet, el sıkışma) skor bastırılır.
            if settings.motion_gate:
                m = pipeline._motion_energy(w)
                floor = max(0.1, settings.motion_floor)
                if m < floor:
                    score *= (m / floor) ** 2
            mid = w[len(w) // 2]
            result = pipeline.process(mid, scene_score=score)
            # Rapor edilen skor filtre SONRASI değer olsun ki karar
            # ("Temiz") ile çelişmesin (tek kişi kuralı skoru düşürebilir).
            max_threat = max(max_threat, result.max_threat)
            if result.has_attacker:
                attacker_windows += 1
            window_details.append({
                "window": len(window_details) + 1,
                "raw_score": round(score, 3),
                "score": round(result.max_threat, 3),
                "label": result.persons[0].label if result.persons else "normal",
                "person_count": len(result.persons),
            })
            alert = crud.record_frame_result(db, result, camera_id=camera_id)
            if alert is not None:
                alerts_created += 1

        processed = len(windows)
        verdict_unit = "pencere"
        dest.unlink(missing_ok=True)  # geçici yüklemeyi temizle
    else:
        # ── Model yoksa: eski kare-bazlı sezgisel analiz ──
        processed = 0
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % 2 != 0:
                continue
            processed += 1
            result = pipeline.process(frame)
            max_threat = max(max_threat, result.max_threat)
            if result.has_attacker:
                attacker_windows += 1
            alert = crud.record_frame_result(db, result, camera_id=camera_id)
            if alert is not None:
                alerts_created += 1
        cap.release()
        verdict_unit = "kare"
        dest.unlink(missing_ok=True)  # geçici yüklemeyi temizle

    return {
        "filename": file.filename,
        "processed_frames": processed,
        "attacker_frames": attacker_windows,
        "max_threat_score": round(max_threat, 3),
        "alerts_created": alerts_created,
        "windows": window_details,
        "unit": verdict_unit,
        "threshold": settings.threat_threshold,
        "verdict": (
            f"SALDIRGAN/ŞİDDET TESPİT EDİLDİ ({attacker_windows} {verdict_unit})"
            if attacker_windows else "Temiz"
        ),
    }
