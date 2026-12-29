from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from edgegauge import environment
from edgegauge.schemas import RunConfig
from edgegauge.service import Service
from edgegauge.settings import Settings

FAST = {"warmup": 2, "iterations": 20, "rounds": 2}


@pytest.fixture(scope="session")
def cpu_environment():
    """The real environment, captured once. CUDA is switched off so tests behave the same anywhere."""
    found = environment.capture(timeout=60, memory_mb=4096)
    for backend in found["backends"]:
        if backend["id"] != "cpu":
            backend.update(available=False, reason="Switched off for tests.")
    return found


@pytest.fixture
def settings(tmp_path, monkeypatch) -> Settings:
    monkeypatch.chdir(tmp_path)  # Keeps a developer's .env file out of the tests.
    return Settings(data_dir=tmp_path / "data", lock_file=tmp_path / "execution.lock")


@pytest.fixture
def service(settings, cpu_environment) -> Service:
    made = Service(settings)
    made._environment = cpu_environment
    return made


@pytest.fixture
def register(service):
    def add(model, name="model", version="1", **options):
        content = model if isinstance(model, bytes) else model.SerializeToString()
        record, _ = service.register_model(
            io.BytesIO(content), name=name, version=version, **options
        )
        return record

    return add


@pytest.fixture
def fast_config():
    def make(**changes) -> RunConfig:
        return RunConfig(**{**FAST, **changes})

    return make
