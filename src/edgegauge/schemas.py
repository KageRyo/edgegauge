"""Data shared by the store, the API, the CLI and the worker."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)

NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
MAX_TOTAL_SAMPLES = 200_000

Label = Annotated[str, Field(pattern=NAME_PATTERN)]
Dims = dict[str, Annotated[int, Field(ge=1, le=1_000_000)]]
# JSON has no infinity: such a value would be stored as null and could not be read again.
Ranges = dict[str, tuple[FiniteFloat, FiniteFloat]]


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def finished(self) -> bool:
        return self in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}


class TensorSpec(BaseModel):
    name: str
    dtype: str
    # An integer is a fixed size, a string is the name of a dynamic dimension.
    # None means the model does not declare a shape at all (outputs only).
    shape: list[int | str] | None


class BackendCheck(BaseModel):
    """Result of running one real inference of a model on one backend."""

    backend: str
    ok: bool
    message: str = ""
    # Number of graph nodes per execution provider. A "GPU" run can still place nodes on the CPU.
    placement: dict[str, int] = {}
    # The same nodes by operator, which explains why some of them stay on the CPU.
    operators: dict[str, dict[str, int]] = {}
    # How far the outputs are from those of the CPU, relative to their size. None: not compared.
    cpu_difference: float | None = None


class ModelRecord(BaseModel):
    id: str
    name: str
    version: str
    sha256: str
    size_bytes: int
    ir_version: int
    opsets: dict[str, int]
    producer: str
    node_count: int
    operators: dict[str, int]
    inputs: list[TensorSpec]
    outputs: list[TensorSpec]
    dims: Dims
    input_ranges: Ranges
    checks: list[BackendCheck]
    created_at: str

    @property
    def label(self) -> str:
        return f"{self.name}:{self.version}"

    def check_for(self, backend: str) -> BackendCheck | None:
        return next((c for c in self.checks if c.backend == backend), None)


class RunConfig(BaseModel):
    """Everything needed to repeat a measurement, apart from the model file and the machine."""

    model_config = ConfigDict(extra="forbid")

    backend: Annotated[str, Field(pattern=r"^[a-z0-9_-]{1,32}$")] = "cpu"
    batch_size: Annotated[int, Field(ge=1, le=4096)] = 1
    concurrency: Annotated[int, Field(ge=1, le=64)] = 1
    warmup: Annotated[int, Field(ge=0, le=10_000)] = 50
    iterations: Annotated[int, Field(ge=1, le=100_000)] = 200
    rounds: Annotated[int, Field(ge=1, le=10)] = 3
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)] = 42
    intra_op_threads: Annotated[int, Field(ge=0, le=256)] = 0
    graph_optimization: Literal["disabled", "basic", "extended", "all"] = "all"
    dims: Dims = {}
    input_ranges: Ranges = {}

    @field_validator("input_ranges")
    @classmethod
    def _ordered(cls, value: Ranges) -> Ranges:
        for name, (low, high) in value.items():
            if not low < high:
                raise ValueError(f"input range for '{name}' must have low < high")
        return value

    @model_validator(mode="after")
    def _bounded(self) -> RunConfig:
        if self.iterations * self.rounds > MAX_TOTAL_SAMPLES:
            raise ValueError(f"iterations x rounds must not exceed {MAX_TOTAL_SAMPLES}")
        if self.concurrency > self.iterations:
            raise ValueError("concurrency must not exceed iterations")
        return self


class RunRecord(BaseModel):
    id: str
    model_id: str
    model_name: str
    model_version: str
    model_sha256: str
    status: RunStatus
    config: RunConfig
    environment: dict[str, Any] | None = None
    input_digest: str | None = None
    summary: dict[str, Any] | None = None
    progress: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    cancel_requested: bool = False
    rerun_of: str | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None

    @property
    def label(self) -> str:
        return f"{self.model_name}:{self.model_version}"


class Thresholds(BaseModel):
    """How much worse a candidate may be, in percent, before it counts as a regression."""

    model_config = ConfigDict(extra="forbid")

    p50_pct: Annotated[float, Field(ge=0, le=1000)] = 10.0
    p95_pct: Annotated[float, Field(ge=0, le=1000)] = 20.0
    throughput_pct: Annotated[float, Field(ge=0, le=100)] = 10.0
    memory_pct: Annotated[float, Field(ge=0, le=1000)] | None = None
