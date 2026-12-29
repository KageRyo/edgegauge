"""NVIDIA GPU readings through NVML. Optional: everything degrades to "not available"."""

from __future__ import annotations

import os
from typing import Any

MIB = 1024 * 1024


class GpuMonitor:
    """Reads the GPU that CUDA uses. Values cover the whole device, not only this process."""

    def __init__(self) -> None:
        self.available = False
        self.reason = ""
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml: Any = pynvml
            self._handle = _first_cuda_device(pynvml)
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
        try:
            memory = round(self._nvml.nvmlDeviceGetMemoryInfo(self._handle).total / MIB)
        except self._nvml.NVMLError:
            memory = None  # GPUs that share memory with the CPU do not report it.
        return {
            "name": name if isinstance(name, str) else name.decode(),
            "driver": driver if isinstance(driver, str) else driver.decode(),
            "memory_mb": memory,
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
