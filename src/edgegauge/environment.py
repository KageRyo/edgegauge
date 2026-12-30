"""Describe the machine and the installed runtime, so results can be read in context."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import sys
from pathlib import Path
from typing import Any

import psutil

from edgegauge.backends import BACKENDS
from edgegauge.errors import EdgeGaugeError
from edgegauge.gpu import open_monitor
from edgegauge.supervisor import run_worker

MIB = 1024 * 1024

# Parts of the description that must match before two results count as "same machine".
HARDWARE_KEYS = (
    "machine",
    "cpu",
    "logical_cores",
    "cpu_limit",
    "memory_gb",
    "memory_limit_mb",
    "container",
    "gpu_name",
    "power_mode",
)


def capture(*, timeout: float, memory_mb: int) -> dict[str, Any]:
    """Collect everything once. Starts worker processes, so it takes a second or two."""
    runtime, _ = run_worker({"task": "runtime"}, timeout=timeout, memory_mb=memory_mb)
    monitor = open_monitor()
    gpu = monitor.describe()
    monitor.close()
    backends = []
    for backend in BACKENDS.values():
        try:
            status, _ = run_worker(
                {"task": "probe", "backend": backend.id},
                timeout=timeout,
                memory_mb=memory_mb,
                gpu=backend.device == "gpu",
            )
        except EdgeGaugeError as error:
            status = {"available": False, "reason": error.message}
        backends.append(
            {"id": backend.id, "label": backend.label, "device": backend.device, **status}
        )

    described: dict[str, Any] = {
        "os": _os_name(),
        "machine": platform.machine(),
        "cpu": _cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "memory_gb": round(psutil.virtual_memory().total / 1024**3),
        "memory_limit_mb": _memory_limit_mb(),
        "container": _in_container(),
        "gpu": gpu,
        "gpu_name": gpu["name"] if gpu else None,
        "runtime": runtime,
        "backends": backends,
    }
    return current(described)


def current(described: dict[str, Any]) -> dict[str, Any]:
    """The description with everything that can change while a server is running read again."""
    updated = {
        **described,
        "logical_cores": psutil.cpu_count(),
        "cpu_limit": cpu_limit(),
        "power_mode": _power_mode(),
        "cpu_governor": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
    }
    updated["fingerprint"] = fingerprint(updated)
    return updated


def fingerprint(described: dict[str, Any]) -> str:
    values = {k: described.get(k) for k in HARDWARE_KEYS}
    if values["power_mode"] is None:
        del values["power_mode"]  # Added later. Fingerprints of other machines stay the same.
    text = json.dumps(values, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def cpu_limit() -> float | None:
    """Cores this process may use, when that is less than the machine has."""
    limits = []
    if hasattr(os, "sched_getaffinity"):
        limits.append(float(len(os.sched_getaffinity(0))))
    quota = _read("/sys/fs/cgroup/cpu.max")
    if quota and not quota.startswith("max"):
        limit, period = quota.split()
        limits.append(int(limit) / int(period))
    lowest = min(limits, default=math.inf)
    return round(lowest, 2) if lowest < (psutil.cpu_count() or 1) else None


def default_threads() -> int:
    """Thread count to use when the user did not choose one; 0 leaves it to ONNX Runtime.

    ONNX Runtime counts the cores of the machine. Inside a container with a CPU quota that
    starts too many threads, which then get throttled.
    """
    limit = cpu_limit()
    physical = psutil.cpu_count(logical=False) or 1
    return max(1, math.floor(limit)) if limit is not None and limit < physical else 0


def _os_name() -> str:
    name = f"{platform.system()} {platform.release()}"
    if "microsoft" in platform.release().lower():
        name += " (WSL2)"
    return name


def _cpu_name() -> str:
    if sys.platform == "linux":
        info = _read("/proc/cpuinfo") or ""
        pairs = (line.partition(":") for line in info.splitlines())
        fields = {key.strip(): value.strip() for key, _, value in pairs}
        # ARM boards have no "model name", or only a generic one. The device tree names the board.
        board = (_read("/proc/device-tree/model") or "").strip("\0")
        return board or fields.get("model name") or fields.get("Model") or platform.machine()
    if sys.platform == "win32":
        import winreg

        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    return platform.processor() or platform.machine()


def _power_mode() -> str | None:
    """Jetson only: the mode set with nvpmodel, which limits clocks and the number of cores."""
    active = re.search(r"pmode:(\d+)", _read("/var/lib/nvpmodel/status") or "")
    if not active:
        return None
    names = re.findall(r"POWER_MODEL ID=(\d+) NAME=(\S+)", _read("/etc/nvpmodel.conf") or "")
    number = int(active[1])
    return next((name for index, name in names if int(index) == number), f"mode {number}")


def _memory_limit_mb() -> int | None:
    limit = _read("/sys/fs/cgroup/memory.max")
    return round(int(limit) / MIB) if limit and limit != "max" else None


def _in_container() -> bool:
    return Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip() or None
    except OSError:
        return None
