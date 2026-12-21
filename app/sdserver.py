"""Start, watch and restart stable-diffusion.cpp's sd-server.

The app owns the image engine's lifecycle: it starts sd-server if nothing is
listening on SD_PORT, restarts it if it dies (e.g. a Vulkan out-of-memory abort),
and stops it on shutdown when it was the one that started it.
"""
from __future__ import annotations

import asyncio
import logging
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import config as C

log = logging.getLogger("sdserver")
_proc: subprocess.Popen | None = None
current_model = "turbo"
_lock = asyncio.Lock()


def port_open() -> bool:
    try:
        with socket.create_connection((C.SD_HOST, C.SD_PORT), timeout=1):
            return True
    except OSError:
        return False


def owned() -> bool:
    return _proc is not None and _proc.poll() is None


def _exe() -> str:
    return str(C.SDCPP_DIR / ("sd-server.exe" if sys.platform == "win32" else "sd-server"))


def _listener_pid() -> int | None:
    """PID of the process listening on SD_PORT (Windows only; None if unknown)."""
    # Reads the IPv4 listener table with GetExtendedTcpTable (no netstat: its output is
    # localized and is not captured when the app runs windowless from Task Scheduler).
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes
    get_table = ctypes.windll.iphlpapi.GetExtendedTcpTable
    size = wintypes.DWORD(0)
    get_table(None, ctypes.byref(size), False, socket.AF_INET, 3, 0)  # 3 = TCP_TABLE_OWNER_PID_LISTENER
    buf = ctypes.create_string_buffer(size.value)
    if get_table(buf, ctypes.byref(size), False, socket.AF_INET, 3, 0) != 0:
        return None
    count = wintypes.DWORD.from_buffer(buf).value
    # Each MIB_TCPROW_OWNER_PID row: state, local addr, local port, remote addr, remote port, pid.
    rows = (wintypes.DWORD * (count * 6)).from_buffer(buf, ctypes.sizeof(wintypes.DWORD))
    for i in range(count):
        port, pid = rows[i * 6 + 2], rows[i * 6 + 5]
        if socket.ntohs(port & 0xFFFF) == C.SD_PORT:
            return int(pid)
    return None


def _image_path(pid: int) -> str | None:
    """Full executable path of a process (Windows only)."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return None
    try:
        buf = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(buf))
        return buf.value if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)) else None
    finally:
        k32.CloseHandle(h)


async def _stop_orphan() -> bool:
    """Stop an sd-server left over from an earlier run of the app.

    The app never restarts an sd-server it didn't start, so a leftover one that is
    broken (e.g. Vulkan "device lost" after a GPU reset: it still answers HTTP but every
    job fails) would stay broken until stop.bat. Only our own sd-server.exe is stopped;
    an sd-server from somewhere else is left alone and used as before.
    """
    pid = _listener_pid()
    if pid is None:
        return False
    path = _image_path(pid)
    if not path or os.path.normcase(os.path.abspath(path)) != os.path.normcase(os.path.abspath(_exe())):
        return False
    log.warning("stopping sd-server left over from an earlier run (pid %s)", pid)
    try:
        os.kill(pid, 9)  # on Windows: TerminateProcess
    except OSError as e:
        log.warning("could not stop pid %s: %s", pid, e)
        return False
    for _ in range(40):
        if not port_open():
            return True
        await asyncio.sleep(0.25)
    return not port_open()


def command(model: str = "turbo") -> list[str]:
    m = C.MODEL_ROOT
    return [
        _exe(),
        "--model-dir", str(m),
        "--diffusion-model", str(m / C.MODELS[model]),
        "--vae", str(m / C.VAE),
        "--llm", str(m / C.LLM),
        "--llm_vision", str(m / C.LLM_VISION),
        # Weights live in RAM and are copied to VRAM per job. A staging TTL of 0
        # hands the VRAM back right after each job, so the prompt enhancer (Ollama)
        # can use the GPU in between.
        "--offload-to-cpu", "--weight-staging-ttl", "0",
        # Text encoder (Qwen3-VL 8B) on the CPU: conditioning gets ~10 s slower, but the
        # freed VRAM lets the DiT keep its prefix KV cache, which makes edits ~25 s faster.
        "--backend", "te=cpu",
        "--vae-tiling",
        "--mmap",
        "--listen-ip", C.SD_HOST, "--listen-port", str(C.SD_PORT),
    ]


def prefetch(model: str) -> float:
    """Read the weight files once, sequentially, so they sit in the OS file cache.

    sd-server reads tensors in many small pieces. From a cold cache that ran at only
    20-70 MB/s even on an NVMe SSD (5 min to load ~14 GB), while one big sequential
    read does 2 GB/s. Reading the files first makes sd-server's own load hit the cache.
    """
    t = time.time()
    m = C.MODEL_ROOT
    for rel in (C.MODELS[model], C.LLM, C.LLM_VISION, C.VAE):
        try:
            with open(m / rel, "rb", buffering=0) as f:
                while f.read(64 * 1024 * 1024):
                    pass
        except OSError as e:
            log.warning("prefetch %s: %s", rel, e)
    return time.time() - t


async def ensure_running(model: str | None = None, timeout: float = 90, force: bool = False) -> bool:
    """Start sd-server if it isn't reachable, or restart it with another diffusion model.

    Switching Turbo <-> Base inside a running sd-server keeps the old weights in VRAM
    and fails with out-of-memory on 16 GB cards, so a model switch is a clean restart
    (a few seconds; the weights are loaded lazily from the OS file cache).
    Returns True once it accepts connections.
    """
    global _proc, current_model
    async with _lock:
        want = model or current_model
        if port_open() and not owned() and await _stop_orphan():
            pass  # fall through and start a fresh one (new GPU context, known model)
        elif port_open():
            if not owned() or (want == current_model and not force):
                return True
            log.warning("restarting sd-server (%s -> %s)", current_model, want)
            _proc.terminate()
            try:
                _proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                _proc.kill()
            for _ in range(20):
                if not port_open():
                    break
                await asyncio.sleep(0.25)
        current_model = want
        exe = Path(_exe())
        if not exe.exists():
            log.error("sd-server not found at %s (run setup)", exe)
            return False
        logs = C.DATA_DIR / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        out = open(logs / "sd-server.log", "ab")
        out.write(f"\n===== start {time.ctime()} =====\n".encode())
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        log.warning("prefetched %s weights in %.0f s", want, await asyncio.to_thread(prefetch, want))
        log.warning("starting sd-server")
        _proc = subprocess.Popen(command(want), cwd=str(C.SDCPP_DIR), stdout=out, stderr=subprocess.STDOUT,
                                 creationflags=flags)
        t = time.time()
        while time.time() - t < timeout:
            if _proc.poll() is not None:
                log.error("sd-server exited with code %s", _proc.returncode)
                return False
            if port_open():
                return True
            await asyncio.sleep(0.5)
        return False


async def watchdog(is_busy) -> None:
    """Restart sd-server when it disappears (checked every 10 s while idle)."""
    while True:
        await asyncio.sleep(10)
        try:
            if not is_busy() and not port_open():
                log.warning("sd-server is down; restarting")
                await ensure_running()
        except Exception as e:  # noqa: BLE001
            log.warning("watchdog error: %s", e)


def stop_if_owned() -> None:
    if _proc and _proc.poll() is None:
        _proc.terminate()
