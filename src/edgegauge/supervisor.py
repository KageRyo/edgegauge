"""Start worker processes, enforce limits on them, and watch what they use."""

from __future__ import annotations

import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import IO, Any

import psutil

from edgegauge.errors import EdgeGaugeError, readable
from edgegauge.gpu import GpuMonitor, open_monitor, read_temperature, thermal_zone

MIB = 1024 * 1024
SAMPLE_INTERVAL = 0.1
CANCEL_POLL_INTERVAL = 0.3
MAX_TIMELINE_POINTS = 300
# Names of the processor's sensor on Jetson, Raspberry Pi and PCs
CPU_SENSORS = ("CPU-therm", "cpu-thermal", "x86_pkg_temp")

# Workers get only what Python, the dynamic linker and CUDA need, so that tokens or other
# secrets in the server's environment are out of reach.
PASSED_VARIABLES = frozenset(
    {
        *("PATH", "LD_LIBRARY_PATH", "HOME", "LANG", "LC_ALL", "TZ", "TMPDIR"),
        *("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "OMP_NUM_THREADS"),
        *("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"),
        # Windows
        *("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "TEMP", "TMP", "USERPROFILE"),
        *("PROGRAMFILES", "PROGRAMDATA", "APPDATA", "LOCALAPPDATA", "NUMBER_OF_PROCESSORS"),
    }
)


class Cancelled(Exception):
    """The run was stopped on request."""


def run_worker(
    task: dict[str, Any],
    *,
    timeout: float,
    memory_mb: int,
    gpu: bool = False,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one task to its end. Returns the worker's result and the resources it used."""
    payload = {**task, "limit_mb": None if gpu else memory_mb}
    monitor = open_monitor() if gpu else None
    process = subprocess.Popen(
        [sys.executable, "-P", "-m", "edgegauge.worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        # CUDA numbers devices by speed unless told otherwise. NVML and nvidia-smi go by slot, and
        # the readings have to belong to the device that is measured.
        env={k: v for k, v in os.environ.items() if k.upper() in PASSED_VARIABLES}
        | {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
        text=True,
        encoding="utf-8",
        errors="replace",
        # Ctrl-C in a terminal should reach only the parent, which then ends the worker.
        start_new_session=os.name == "posix",
    )
    try:
        return _supervise(process, payload, timeout, memory_mb, monitor, on_event, should_stop)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream:
                with contextlib.suppress(OSError):
                    stream.close()
        if monitor:
            monitor.close()


def _supervise(
    process: subprocess.Popen[str],
    payload: dict[str, Any],
    timeout: float,
    memory_mb: int,
    monitor: GpuMonitor | None,
    on_event: Callable[[dict[str, Any]], None] | None,
    should_stop: Callable[[], bool] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    assert process.stdin and process.stdout and process.stderr
    lines: queue.Queue[str | None] = queue.Queue()
    log: deque[str] = deque(maxlen=20)
    threading.Thread(target=_read_events, args=(process.stdout, lines), daemon=True).start()
    drain = threading.Thread(target=_read_log, args=(process.stderr, log), daemon=True)
    drain.start()

    # If the worker died at once, the missing result is reported below.
    with contextlib.suppress(OSError):
        process.stdin.write(json.dumps(payload) + "\n")
        process.stdin.flush()

    watch = _Watch(monitor)
    started = time.monotonic()
    next_cancel_check = started
    while True:
        try:
            line = lines.get(timeout=SAMPLE_INTERVAL)
        except queue.Empty:
            line = ""
        if line is None:
            break
        if line:
            event = json.loads(line)
            if event["event"] == "result":
                return event["result"], watch.report(event["result"])
            if event["event"] == "error":
                raise EdgeGaugeError(event["code"], event["message"])
            if event["event"] == "started":
                watch.attach(event["pid"])
                continue
            if event["event"] == "phase":
                watch.phase = event["phase"]
            if on_event:
                on_event(event)

        now = time.monotonic()
        rss_mb = watch.sample(now)
        if rss_mb > memory_mb:
            raise EdgeGaugeError(
                "memory_limit",
                f"The worker used {rss_mb:.0f} MB and was stopped. The limit is {memory_mb} MB.",
            )
        if now - started > timeout:
            raise EdgeGaugeError(
                "timeout", f"The worker did not finish within {timeout:.0f} seconds."
            )
        if should_stop and now >= next_cancel_check:
            next_cancel_check = now + CANCEL_POLL_INTERVAL
            if should_stop():
                raise Cancelled

    code = process.wait(timeout=5)
    drain.join(timeout=1)
    reason = f"signal {-code}" if code < 0 else f"exit code {code}"
    tail = "".join(log).replace(payload.get("path") or "\0", "the model file")[-400:]
    raise EdgeGaugeError(
        "worker_crashed",
        readable(f"The worker process ended without a result ({reason}). {tail}"),
    )


def _read_events(stream: IO[str], lines: queue.Queue[str | None]) -> None:
    # Reading fails with one of these when the stream is closed after a kill.
    with contextlib.suppress(OSError, ValueError):
        for line in stream:
            lines.put(line)
    lines.put(None)


def _read_log(stream: IO[str], log: deque[str]) -> None:
    with contextlib.suppress(OSError, ValueError):
        log.extend(stream)


class _Watch:
    """Samples memory, CPU and GPU from outside, so sampling does not slow the worker down."""

    def __init__(self, monitor: GpuMonitor | None) -> None:
        self.phase = "starting"
        self._monitor = monitor
        self._cpu_sensor = thermal_zone(*CPU_SENSORS)
        self._gpu_before = monitor.memory_used_mb() if monitor else None
        self._started = time.monotonic()
        self._last = 0.0
        self._peak_mb = 0.0
        self._points: list[dict[str, Any]] = []
        self._process: psutil.Process | None = None

    def attach(self, pid: int) -> None:
        """Start watching. The worker reports its own process id, because on Windows the process
        we started is only a launcher, and the interpreter with the model is its child."""
        if self._process is None:
            with contextlib.suppress(psutil.Error):
                self._process = psutil.Process(pid)
                self._process.cpu_percent()

    def sample(self, now: float) -> float:
        """Record one point and return the current resident memory in MB."""
        if self._process is None:
            return 0.0
        try:
            rss_mb = self._process.memory_info().rss / MIB
            if not rss_mb:
                return 0.0  # The process has just ended.
            self._peak_mb = max(self._peak_mb, rss_mb)
            if now - self._last < SAMPLE_INTERVAL * 0.9:
                return rss_mb
            cpu = self._process.cpu_percent()
        except psutil.Error:
            return 0.0
        self._last = now
        point = {
            "t": round(now - self._started, 3),
            "phase": self.phase,
            "rss_mb": round(rss_mb, 1),
            "cpu_cores": round(cpu / 100, 2),
            "cpu_temp_c": read_temperature(self._cpu_sensor),
        }
        if self._monitor:
            point |= self._monitor.read()
        self._points.append(point)
        return rss_mb

    def report(self, result: dict[str, Any]) -> dict[str, Any]:
        if "cpu_ns" not in result:
            return {"memory": {"peak_mb": self._peak_mb}}
        cores = result["cpu_ns"] / result["inference"]["wall_ns"]

        def readings(field: str, *, measuring: bool = True) -> list[float]:
            points = (p for p in self._points if not measuring or p["phase"] == "measuring")
            return [p[field] for p in points if p.get(field) is not None]

        def mean(values: list[float]) -> float | None:
            return sum(values) / len(values) if values else None

        gpu = None
        if self._monitor and self._monitor.available:
            loads = readings("gpu_pct")
            gpu = {
                "utilization_mean_pct": mean(loads),
                "utilization_max_pct": max(loads, default=None),
                "memory_before_mb": self._gpu_before,
                "memory_peak_mb": max(readings("gpu_mem_mb", measuring=False), default=None),
                "clock_mean_mhz": mean(readings("gpu_mhz")),
                "temperature_max_c": max(readings("gpu_temp_c"), default=None),
                "power_mean_w": mean(readings("gpu_power_w")),
            }
        step = max(1, -(-len(self._points) // MAX_TIMELINE_POINTS))
        return {
            "cpu": {
                "cores_used": cores,
                "utilization_pct": cores / (psutil.cpu_count() or 1) * 100,
                "temperature_max_c": max(readings("cpu_temp_c"), default=None),
            },
            "memory": {
                "before_load_mb": result["before_load_mb"],
                "after_load_mb": result["after_load_mb"],
                "peak_mb": max(self._peak_mb, result["after_load_mb"]),
            },
            "gpu": gpu,
            "timeline": self._points[::step],
        }
