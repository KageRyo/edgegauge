"""Runtime settings, read from EDGEGAUGE_* environment variables or a local .env file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import psutil
from platformdirs import user_cache_path, user_data_path
from pydantic import Field, field_validator
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

MIB = 1024 * 1024
# These open the server to others. A .env file is read from the current folder, which can be one
# that was downloaded together with a model, so it does not get to decide them.
ENVIRONMENT_ONLY = ("allow_remote", "allowed_hosts")


class _LocalFile(DotEnvSettingsSource):
    def __call__(self) -> dict[str, Any]:
        return {k: v for k, v in super().__call__().items() if k not in ENVIRONMENT_ONLY}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EDGEGAUGE_", env_file=".env", extra="ignore")

    data_dir: Path = Field(default_factory=lambda: user_data_path("edgegauge", appauthor=False))
    # One lock per user account, not per data directory: two benchmarks on one machine
    # disturb each other no matter where their results are stored.
    lock_file: Path = Field(
        default_factory=lambda: user_cache_path("edgegauge", appauthor=False) / "execution.lock"
    )

    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)
    allow_remote: bool = False
    allowed_hosts: str = "localhost,127.0.0.1,::1"

    max_model_mb: int = Field(default=512, ge=1, le=2048)
    max_input_mb: int = Field(default=256, ge=1)
    # A limit above the memory of a small board would not protect anything.
    max_memory_mb: int = Field(
        default_factory=lambda: min(8192, psutil.virtual_memory().total * 3 // 4 // MIB), ge=256
    )
    max_run_seconds: int = Field(default=1800, ge=1)
    check_timeout_seconds: int = Field(default=120, ge=1)
    max_queued_runs: int = Field(default=50, ge=1)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return init_settings, env_settings, _LocalFile(settings_cls)

    @field_validator("data_dir", "lock_file")
    @classmethod
    def _expand_home(cls, path: Path) -> Path:
        return path.expanduser()

    @property
    def database(self) -> Path:
        return self.data_dir / "edgegauge.db"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def engines_dir(self) -> Path:
        """Compiled models. Each one belongs to a run in progress and is deleted with it."""
        return self.data_dir / "engines"

    @property
    def allowed_host_set(self) -> frozenset[str]:
        return frozenset(h.strip().lower() for h in self.allowed_hosts.split(",") if h.strip())

    @property
    def is_loopback(self) -> bool:
        return self.host in {"127.0.0.1", "localhost", "::1"}

    def prepare(self) -> None:
        # Results and models are private to this account. An existing directory stays as it is.
        self.data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.models_dir.mkdir(exist_ok=True)
        self.engines_dir.mkdir(exist_ok=True)
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
