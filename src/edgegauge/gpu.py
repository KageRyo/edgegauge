"""NVIDIA GPU readings through NVML. Optional: everything degrades to "not available"."""

from __future__ import annotations

from typing import Any

MIB = 1024 * 1024


class GpuMonitor:
    """Reads the first visible GPU. Values cover the whole device, not only this process."""

    def __init__(self) -> None:
        self.available = False
        self.reason = ""
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml: Any = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.available = True
        except ImportError:
            self.reason = "The nvidia-ml-py package is not installed."
        except Exception as error:
            self.reason = f"NVML is not usable: {error}"

    def describe(self) -> dict[str, Any] | None:
        if not self.available:
            return None
        name = self._nvml.nvmlDeviceGetName(self._handle)
        driver = self._nvml.nvmlSystemGetDriverVersion()
        return {
            "name": name if isinstance(name, str) else name.decode(),
            "driver": driver if isinstance(driver, str) else driver.decode(),
            "memory_mb": round(self._nvml.nvmlDeviceGetMemoryInfo(self._handle).total / MIB),
        }

    def memory_used_mb(self) -> float | None:
        if not self.available:
            return None
        try:
            return float(self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used) / MIB
        except self._nvml.NVMLError:
            return None

    def read(self) -> dict[str, float | None]:
        if not self.available:
            return {}
        try:
            load = float(self._nvml.nvmlDeviceGetUtilizationRates(self._handle).gpu)
        except self._nvml.NVMLError:
            load = None
        memory = self.memory_used_mb()
        return {"gpu_pct": load, "gpu_mem_mb": round(memory, 1) if memory is not None else None}

    def close(self) -> None:
        if self.available:
            self._nvml.nvmlShutdown()
            self.available = False
