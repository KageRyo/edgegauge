"""CSV and JSON files for use outside EdgeGauge."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable, Iterator
from typing import Any

from edgegauge import __version__
from edgegauge.compare import runtime_of
from edgegauge.schemas import RunRecord
from edgegauge.store import SAMPLE_COLUMNS, SampleRow

# Raised when the meaning of a value changes. In version 1 throughput included encoding.
FORMAT_VERSION = 2

RUN_COLUMNS = (
    "run_id",
    "model",
    "version",
    "model_sha256",
    "status",
    "backend",
    "batch_size",
    "concurrency",
    "warmup",
    "iterations",
    "rounds",
    "seed",
    "threads",
    "graph_optimization",
    "inference_p50_ms",
    "inference_p95_ms",
    "inference_p99_ms",
    "end_to_end_p50_ms",
    "end_to_end_p95_ms",
    "end_to_end_p99_ms",
    "engine_build_ms",
    "load_median_ms",
    "first_inference_median_ms",
    "items_per_second",
    "end_to_end_items_per_second",
    "error_rate",
    "cpu_cores_used",
    "peak_memory_mb",
    "gpu_utilization_mean_pct",
    "gpu_memory_peak_mb",
    "gpu_clock_mean_mhz",
    "gpu_power_mean_w",
    "gpu_temperature_max_c",
    "cpu_temperature_max_c",
    "machine",
    "cpu",
    "gpu",
    "power_mode",
    "runtime",
    "created_at",
    "error",
)


def run_to_json(
    run: RunRecord, samples: list[SampleRow], timeline: list[dict[str, Any]]
) -> dict[str, Any]:
    """Everything known about a run, including each measured inference."""
    return {
        "format": "edgegauge-run",
        "format_version": FORMAT_VERSION,
        "edgegauge": __version__,
        "run": run.model_dump(mode="json"),
        "timeline": timeline,
        "sample_columns": SAMPLE_COLUMNS,
        "samples": samples,
    }


def samples_to_csv(samples: Iterable[SampleRow]) -> Iterator[str]:
    return _csv(SAMPLE_COLUMNS, samples)


def runs_to_csv(runs: Iterable[RunRecord]) -> Iterator[str]:
    return _csv(RUN_COLUMNS, (_run_row(run) for run in runs))


def _run_row(run: RunRecord) -> list[Any]:
    config, summary, environment = run.config, run.summary or {}, run.environment or {}

    def value(*path: str) -> Any:
        node: Any = summary
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
        return node

    return [
        run.id,
        run.model_name,
        run.model_version,
        run.model_sha256,
        run.status.value,
        config.backend,
        config.batch_size,
        config.concurrency,
        config.warmup,
        config.iterations,
        config.rounds,
        config.seed,
        environment.get("effective_threads"),
        # TensorRT has no such setting.
        None if config.backend == "tensorrt" else config.graph_optimization,
        *(value("latency_ms", "inference", p) for p in ("p50", "p95", "p99")),
        *(value("latency_ms", "end_to_end", p) for p in ("p50", "p95", "p99")),
        value("build", "ms"),
        value("load_ms", "median"),
        value("first_inference_ms", "median"),
        value("throughput", "items_per_second"),
        value("throughput", "end_to_end_items_per_second"),
        value("errors", "rate"),
        value("resources", "cpu", "cores_used"),
        value("resources", "memory", "peak_mb"),
        value("resources", "gpu", "utilization_mean_pct"),
        value("resources", "gpu", "memory_peak_mb"),
        value("resources", "gpu", "clock_mean_mhz"),
        value("resources", "gpu", "power_mean_w"),
        value("resources", "gpu", "temperature_max_c"),
        value("resources", "cpu", "temperature_max_c"),
        environment.get("fingerprint"),
        environment.get("cpu"),
        environment.get("gpu_name"),
        environment.get("power_mode"),
        runtime_of(run) if environment else None,
        run.created_at,
        run.error_code,
    ]


def _csv(header: Iterable[str], rows: Iterable[Iterable[Any]]) -> Iterator[str]:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(header)
    for count, row in enumerate(rows, 1):
        writer.writerow(row)
        if count % 1000 == 0:
            yield buffer.getvalue()
            buffer.seek(0)
            buffer.truncate()
    yield buffer.getvalue()
