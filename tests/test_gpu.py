"""CUDA. The first test needs the GPU package, the second one also needs a working device."""

import builders as b
import pytest

from edgegauge import environment
from edgegauge.gpu import NvmlMonitor, TegraMonitor, _first_cuda_device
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
    assert not NvmlMonitor().available


def test_jetson_readings_come_from_its_drivers(tmp_path):
    files = {
        "sys/devices/gpu.0/load": "874\n",
        "sys/devices/gpu.0/devfreq/57000000.gpu/cur_freq": "921600000\n",
        "sys/class/thermal/thermal_zone1/type": "CPU-therm\n",
        "sys/class/thermal/thermal_zone1/temp": "61000\n",
        "sys/class/thermal/thermal_zone2/type": "GPU-therm\n",
        "sys/class/thermal/thermal_zone2/temp": "54500\n",
        "proc/device-tree/compatible": "nvidia,jetson-nano\0nvidia,tegra210\0",
        "etc/nv_tegra_release": "# R32 (release), REVISION: 7.1, GCID: 1, BOARD: t210ref\n",
    }
    assert not TegraMonitor(tmp_path).available
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    monitor = TegraMonitor(tmp_path)
    assert monitor.available
    assert monitor.describe() == {
        "name": "NVIDIA tegra210 integrated GPU",
        "driver": "L4T 32.7.1",
        "memory_mb": None,
    }
    assert monitor.read() == {"gpu_pct": 87.4, "gpu_mhz": 921.6, "gpu_temp_c": 54.5}


def test_power_mode_of_a_jetson(monkeypatch):
    files = {
        "/var/lib/nvpmodel/status": "pmode:0001 fmode:fanNull",
        "/etc/nvpmodel.conf": "< POWER_MODEL ID=0 NAME=MAXN >\n< POWER_MODEL ID=1 NAME=5W >",
    }
    monkeypatch.setattr(environment, "_read", files.get)
    assert environment._power_mode() == "5W"
    files["/etc/nvpmodel.conf"] = ""
    assert environment._power_mode() == "mode 1"
    files.clear()
    assert environment._power_mode() is None


@pytest.mark.gpu
def test_cuda_run_uses_the_device(cuda_compiled_in, service, register, fast_config):
    status, _ = run_worker(PROBE, timeout=60, memory_mb=4096, gpu=True)
    if not status["available"]:
        pytest.skip(status["reason"])
    service.refresh_environment()
    model = register(b.slow(repeats=20))
    assert model.check_for("cuda").placement.get("CUDA", 0) >= 20
    run = service.submit(model.id, fast_config(backend="cuda", iterations=3000))
    service.execute()
    done = service.store.get_run(run.id)
    assert done.status is RunStatus.COMPLETED
    gpu = done.summary["resources"]["gpu"]
    assert gpu["memory_peak_mb"] > 0
    assert 10 < gpu["temperature_max_c"] < 120
    assert gpu["clock_mean_mhz"] > 100
