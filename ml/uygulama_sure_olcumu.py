"""Benchmark the upload API and the WebSocket path with local labelled videos."""
import argparse
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))


def video_info(path):
    cap=cv2.VideoCapture(str(path))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        frames=0
        while cap.grab():
            frames+=1
    finally:
        cap.release()
    if frames==0 or fps<=0:
        raise ValueError(f"Video cannot be decoded: {path}")
    return dict(filename=path.name,source_fps=fps,source_frames=frames,source_duration_s=frames/fps)


def uploads(client, paths):
    result=[]
    for path in paths:
        info=video_info(path)
        runs=[]
        for _ in range(4):
            with path.open("rb") as data:
                t=perf_counter()
                response=client.post("/api/analyze",params={"mode":"indoor"},
                                     files={"file":(path.name,data,"video/mp4")})
                elapsed=perf_counter()-t
            response.raise_for_status()
            value=response.json()
            runs.append(dict(seconds=elapsed, windows=value["processed_frames"], high=value["attacker_frames"],
                             first_window=value["first_alert_window"]))
        if any(r["first_window"]!=runs[0]["first_window"] or r["high"]!=runs[0]["high"] for r in runs):
            raise ValueError("Alarm results varied between repeated uploads")
        result.append(dict(info,runs=runs,warm_median_s=median(r["seconds"] for r in runs[1:])))
        print("Upload",path.name,result[-1]["warm_median_s"],flush=True)
    return result


def stream(client, camera_id, frames):
    events=[]
    t=perf_counter()
    with client.websocket_connect(f"/ws/stream/{camera_id}") as ws:
        for i in range(1,frames+1):
            item=ws.receive_json()
            if "error" in item:
                raise ValueError(item["error"])
            if i==1:
                first_frame=perf_counter()
            alert=item["alert"]
            if alert and alert["severity"]=="critical":
                events.append(dict(source_frame_number=i,from_connect_s=perf_counter()-t,
                                   from_first_frame_s=perf_counter()-first_frame))
                break
    return dict(first_frame_s=first_frame-t,first_critical=events[0] if events else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--upload",type=Path,nargs="+",required=True)
    parser.add_argument("--live",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with TemporaryDirectory(prefix="siddet-api-sure-") as tmp:
        folder=Path(tmp)
        os.environ["DATABASE_URL"]="sqlite:///"+str(folder/"timing.db")
        os.environ["STORAGE_DIR"]=str(folder)
        os.environ["UPLOAD_DIR"]=str(folder/"uploads")
        os.environ["SNAPSHOT_DIR"]=str(folder/"snapshots")
        os.environ["SAVE_SNAPSHOTS"]="false"
        os.environ["TORCH_HOME"]=str(Path.home()/".cache/torch")
        from app.config import settings
        from app.database import Base, engine, SessionLocal
        from app.models import Camera
        from app.ml.pipeline import get_pipeline
        from app.routers.stream import router
        settings.ensure_dirs()
        Base.metadata.create_all(engine)
        live_path=args.live.resolve(strict=True)
        with SessionLocal() as db:
            camera=Camera(name="Yerel süre deneyi",source=str(live_path),zone="")
            db.add(camera)
            db.commit()
            camera_id=camera.id
        api=FastAPI()
        api.include_router(router)
        try:
            with TestClient(api) as client:
                measured=uploads(client,args.upload)
                status=get_pipeline().status()
                if not status["using_real_model"] or not status["person_detector"].startswith("Keypoint R-CNN"):
                    raise ValueError("The live test requires the trained scene model and actual person detector")
                live=video_info(live_path)
                runs=[stream(client,camera_id,live["source_frames"]) for _ in range(3)]
                alarms=[r["first_critical"]["from_connect_s"] for r in runs if r["first_critical"]]
                report=dict(method="Local FastAPI TestClient. Upload measures the installed upload endpoint and response "
                            "without external network or browser. WebSocket replays a file at the application's own rate. "
                            "This is connect-to-alarm latency, not physical onset-to-alarm latency.",
                            desktop=platform.platform(),torch=torch.__version__,
                            gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                            upload=measured,live=dict(live,model=status["behavior_classifier"],
                            person_detector=status["person_detector"],target_fps=settings.target_fps,
                            runs=runs,median_connect_to_alert_s=median(alarms) if alarms else None))
                print("WebSocket",report["live"],flush=True)
        finally:
            engine.dispose()
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
