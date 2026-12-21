"""Start the packaged live-test screen on loopback after model startup."""
import asyncio
import webbrowser
from pathlib import Path

import uvicorn

from app.config import settings


class TestServer(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            url = f"http://{self.config.host}:{self.config.port}/live-test"
            print(f"Canlı Test - {url}")
            await asyncio.to_thread(webbrowser.open, url)


if __name__ == "__main__":
    if not (Path(settings.model_dir) / "ubi_r3d18.pt").is_file():
        raise SystemExit("R3D-18 ağırlığı eksik. backend/models/README.md dosyasına bakın.")
    TestServer(uvicorn.Config("app.main:app", host="127.0.0.1", port=8019)).run()
