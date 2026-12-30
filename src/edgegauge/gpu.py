"""Readings of NVIDIA GPUs. Optional: everything degrades to "not available"."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Protocol

MIB = 1024 * 1024


class GpuMonitor(Protocol):
    """Values cover the whole device, not only this process."""

    available: bool

    def describe(self) -> dict[str, Any] | None: ...

    def memory_used_mb(self) -> float | None: ...

    def read(self) -> dict[str, float | None]: ...

    def close(self) -> None: ...


def open_monitor() -> GpuMonitor:
    """The GPU that CUDA uses: a Jetson through its drivers in /sys, any other through NVML."""
    jetson = TegraMonitor()
    return jetson if jetson.available else NvmlMonitor()


class NvmlMonitor:
    """Graphics cards, through the library behind nvidia-smi."""

    def __init__(self) -> None:
        self.available = False
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml: Any = pynvml
            self._handle = _first_cuda_device(pynvml)
            self.available = True
        except Exception:  # noqa: S110 - no package, no driver or no device: no readings
            pass

    def describe(self) -> dict[str, Any] | None:
        if not self.available:
            return None
        name = self._nvml.nvmlDeviceGetName(self._handle)
        driver = self._nvml.nvmlSystemGetDriverVersion()
        memory = self._value(lambda n, h: n.nvmlDeviceGetMemoryInfo(h).total / MIB)
        return {
            "name": name if isinstance(name, str) else name.decode(),
            "driver": driver if isinstance(driver, str) else driver.decode(),
            "memory_mb": None if memory is None else round(memory),
        }

    def memory_used_mb(self) -> float | None:
        used = self._value(lambda n, h: n.nvmlDeviceGetMemoryInfo(h).used / MIB)
        return None if used is None else round(used, 1)

    def read(self) -> dict[str, float | None]:
        if not self.available:
            return {}
        return {
            "gpu_pct": self._value(lambda n, h: n.nvmlDeviceGetUtilizationRates(h).gpu),
            "gpu_mem_mb": self.memory_used_mb(),
            "gpu_mhz": self._value(lambda n, h: n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM)),
            "gpu_temp_c": self._value(
                lambda n, h: n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU)
            ),
            "gpu_power_w": self._value(lambda n, h: n.nvmlDeviceGetPowerUsage(h) / 1000),
        }

    def _value(self, ask: Any) -> float | None:
        """One reading, or None if this device does not offer it."""
        if not self.available:
            return None
        try:
            return float(ask(self._nvml, self._handle))
        except self._nvml.NVMLError:
            return None

    def close(self) -> None:
        if self.available:
            self._nvml.nvmlShutdown()
            self.available = False


class TegraMonitor:
    """The GPU inside a Jetson module. It has no NVML before JetPack 6 and shares the memory of
    the CPU, so there is no separate figure for GPU memory."""

    def __init__(self, root: Path = Path("/")) -> None:
        self._root = root
        self._load = root / "sys/devices/gpu.0/load"
        self._clock = next(root.glob("sys/devices/gpu.0/devfreq/*/cur_freq"), None)
        self._temperature = thermal_zone("GPU-therm", root=root)
        self.available = _number(self._load) is not None

    def describe(self) -> dict[str, Any] | None:
        if not self.available:
            return None
        soc = (_text(self._root / "proc/device-tree/compatible") or "").strip("\0").split(",")[-1]
        release = re.search(
            r"R(\d+).*REVISION: ([\d.]+)", _text(self._root / "etc/nv_tegra_release") or ""
        )
        return {
            "name": f"NVIDIA {soc} integrated GPU",
            "driver": f"L4T {release[1]}.{release[2]}" if release else "unknown",
            "memory_mb": None,
        }

    def memory_used_mb(self) -> float | None:
        return None

    def read(self) -> dict[str, float | None]:
        load, clock = _number(self._load), _number(self._clock)
        return {
            "gpu_pct": None if load is None else load / 10,
            "gpu_mhz": None if clock is None else clock / 1e6,
            "gpu_temp_c": read_temperature(self._temperature),
        }

    def close(self) -> None:
        pass


def thermal_zone(*names: str, root: Path = Path("/")) -> Path | None:
    """Linux only: the sensor with one of these names."""
    for zone in sorted(root.glob("sys/class/thermal/thermal_zone*")):
        if (_text(zone / "type") or "").strip() in names:
            return zone / "temp"
    return None


def read_temperature(sensor: Path | None) -> float | None:
    value = _number(sensor)
    return None if value is None else value / 1000


def _number(path: Path | None) -> float | None:
    try:
        return float(path.read_text(encoding="ascii")) if path else None
    except (OSError, ValueError):
        return None


def _text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _first_cuda_device(nvml: Any) -> Any:
    """NVML ignores CUDA_VISIBLE_DEVICES, so look up the first device it names."""
    chosen = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    if chosen.startswith("MIG-"):
        return nvml.nvmlDeviceGetHandleByUUID(chosen)
    if chosen.startswith("GPU-"):
        # CUDA accepts the first characters of the id as well.
        for index in range(nvml.nvmlDeviceGetCount()):
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
            uuid = nvml.nvmlDeviceGetUUID(handle)
            if (uuid if isinstance(uuid, str) else uuid.decode()).startswith(chosen):
                return handle
        raise ValueError("CUDA_VISIBLE_DEVICES names a GPU that is not there")
    if not chosen.isdigit():
        raise ValueError("CUDA_VISIBLE_DEVICES hides every GPU")
    return nvml.nvmlDeviceGetHandleByIndex(int(chosen))
