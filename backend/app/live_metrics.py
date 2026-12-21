"""Sample host load outside the camera loop. Missing sensors produce null."""
import asyncio
import contextlib
import os
import shutil
import subprocess

try:
    import psutil
except ImportError:
    psutil = None


def gpu_usage():
    binary = shutil.which("nvidia-smi")
    if not binary:
        return None
    try:
        result = subprocess.run(
            [binary, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=1.5,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        return max(int(line) for line in result.stdout.splitlines() if line.strip().isdigit())
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


def sample():
    cpu = ram = None
    if psutil is not None:
        try:
            cpu = psutil.cpu_percent(interval=0.15)
            ram = psutil.virtual_memory().percent
        except (psutil.Error, OSError):
            pass
    return {"cpu": cpu, "ram": ram, "gpu": gpu_usage()}


class HostMonitor:
    def __init__(self):
        self.latest = None
        self.task = asyncio.create_task(self._run())

    async def _run(self):
        while True:
            self.latest = await asyncio.to_thread(sample)
            await asyncio.sleep(2)

    async def close(self):
        self.task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self.task
