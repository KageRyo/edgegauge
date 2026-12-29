"""CUDA. The first test needs the GPU package, the second one also needs a working device."""

import builders as b
import pytest

from edgegauge.gpu import GpuMonitor, _first_cuda_device
from edgegauge.schemas import RunStatus
from edgegauge.supervisor import run_worker

PROBE = {"task": "probe", "backend": "cuda"}


@pytest.fixture(scope="module")
def cuda_compiled_in():
    runtime, _ = run_worker({"task": "runtime"}, timeout=60, memory_mb=4096)
    if "CUDAExecutionProvider" not in runtime["providers_compiled_in"]:
        pytest.skip("the CPU package of ONNX Runtime is installed")


def test_silent_fallback_to_the_cpu_counts_as_unavailable(cuda_compiled_in, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    status, _ = run_worker(PROBE, timeout=60, memory_mb=4096, gpu=True)
    assert status["available"] is False
    assert "fell back to CPUExecutionProvider" in status["reason"]


def test_readings_follow_the_device_that_cuda_sees(monkeypatch):
    class Nvml:
        nvmlDeviceGetHandleByIndex = staticmethod(lambda index: index)
        nvmlDeviceGetCount = staticmethod(lambda: 3)
        nvmlDeviceGetUUID = staticmethod(lambda index: ("GPU-abc1", "GPU-def2", "GPU-abd3")[index])

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert _first_cuda_device(Nvml) == 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    assert _first_cuda_device(Nvml) == 2
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abd")  # Shortened, as CUDA allows.
    assert _first_cuda_device(Nvml) == 2
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert not GpuMonitor().available


@pytest.mark.gpu
def test_cuda_run_uses_the_device(cuda_compiled_in, service, register, fast_config):
    status, _ = run_worker(PROBE, timeout=60, memory_mb=4096, gpu=True)
    if not status["available"]:
        pytest.skip(status["reason"])
    service.refresh_environment()
    model = register(b.slow(repeats=20))
    assert model.check_for("cuda").placement.get("CUDA", 0) >= 20
    run = service.submit(model.id, fast_config(backend="cuda", iterations=200))
    service.execute()
    done = service.store.get_run(run.id)
    assert done.status is RunStatus.COMPLETED
    assert done.summary["resources"]["gpu"]["memory_peak_mb"] > 0
