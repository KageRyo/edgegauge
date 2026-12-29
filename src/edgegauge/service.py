"""Use cases shared by the API and the CLI: register models, run and compare benchmarks."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import logging
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO

import psutil
from filelock import FileLock, Timeout

from edgegauge import environment, stats
from edgegauge import inputs as data
from edgegauge.backends import get_backend
from edgegauge.compare import compare_runs
from edgegauge.errors import EdgeGaugeError
from edgegauge.schemas import (
    NAME_PATTERN,
    BackendCheck,
    Dims,
    ModelRecord,
    Ranges,
    RunConfig,
    RunRecord,
    RunStatus,
    TensorSpec,
    Thresholds,
)
from edgegauge.settings import MIB, Settings
from edgegauge.store import SampleRow, Store, new_id, now, version_taken
from edgegauge.supervisor import Cancelled, run_worker

log = logging.getLogger("edgegauge")

COPY_CHUNK = 1024 * 1024
BUSY_HOST_PCT = 25.0

OnProgress = Callable[[RunRecord, dict[str, Any]], None]


class Service:
    def __init__(self, settings: Settings) -> None:
        if importlib.util.find_spec("onnxruntime") is None:
            raise EdgeGaugeError(
                "no_runtime",
                "ONNX Runtime is not installed. Install edgegauge with the 'cpu' or 'gpu' extra.",
                status=500,
            )
        settings.prepare()
        self.settings = settings
        self.store = Store(settings.database)
        self._lock = FileLock(settings.lock_file)
        self._environment: dict[str, Any] | None = None
        self._environment_guard = threading.Lock()

    # Environment

    def environment(self) -> dict[str, Any]:
        """Describe this machine. Detected on first use and then remembered."""
        with self._environment_guard:
            if self._environment is None:
                self._environment = environment.capture(
                    timeout=self.settings.check_timeout_seconds,
                    memory_mb=self.settings.max_memory_mb,
                )
            return self._environment

    def refresh_environment(self) -> dict[str, Any]:
        """Detect everything again. Loads the runtimes, so it must not overlap a benchmark."""
        with self.exclusive(timeout=2):
            self._environment = None
            return self.environment()

    def available_backends(self) -> list[str]:
        return [b["id"] for b in self.environment()["backends"] if b["available"]]

    @contextmanager
    def exclusive(self, timeout: float = -1) -> Iterator[None]:
        """Hold the machine for one benchmark. Anything that loads a model takes this lock."""
        try:
            self._lock.acquire(timeout=timeout)
        except Timeout as error:
            raise EdgeGaugeError(
                "benchmark_running",
                "A benchmark is running. This would disturb its timing, so try again when it "
                "has finished.",
                status=409,
            ) from error
        try:
            yield
        finally:
            self._lock.release()

    # Models

    def register_model(
        self,
        source: BinaryIO,
        *,
        name: str,
        version: str,
        dims: Dims | None = None,
        input_ranges: Ranges | None = None,
    ) -> tuple[ModelRecord, bool]:
        """Store and check a model. Returns the record and whether it was newly created.

        Registering the same file again under the same name and version returns the existing
        record, so a CI job can repeat the call safely.
        """
        for label, value in (("name", name), ("version", version)):
            if not re.fullmatch(NAME_PATTERN, value):
                raise EdgeGaugeError(
                    "invalid_label",
                    f"The {label} may use letters, digits, '.', '_' and '-', must start with a "
                    "letter or digit, and can have up to 64 characters.",
                    status=422,
                )
        descriptor, temporary = tempfile.mkstemp(dir=self.settings.models_dir, suffix=".upload")
        path = Path(temporary)
        try:
            with os.fdopen(descriptor, "wb") as target:
                sha256, size = self._copy(source, target)
            existing = self._find_version(name, version)
            if existing:
                if existing.sha256 != sha256:
                    raise version_taken(name, version)
                return existing, False

            with self.exclusive(timeout=10):
                record = self._check_upload(
                    path, name, version, sha256, size, dims or {}, input_ranges or {}
                )
            path.replace(self.model_path(sha256))
            self.store.add_model(record)
            return record, True
        finally:
            path.unlink(missing_ok=True)

    def _copy(self, source: BinaryIO, target: BinaryIO) -> tuple[str, int]:
        sha, size = hashlib.sha256(), 0
        while chunk := source.read(COPY_CHUNK):
            size += len(chunk)
            if size > self.settings.max_model_mb * MIB:
                raise EdgeGaugeError(
                    "model_too_large",
                    f"The file is larger than the limit of {self.settings.max_model_mb} MB.",
                    status=413,
                )
            sha.update(chunk)
            target.write(chunk)
        if not size:
            raise EdgeGaugeError("not_onnx", "The file is empty.", status=422)
        return sha.hexdigest(), size

    def _find_version(self, name: str, version: str) -> ModelRecord | None:
        try:
            return self.store.get_model(f"{name}:{version}")
        except EdgeGaugeError:
            return None

    def _check_upload(
        self,
        path: Path,
        name: str,
        version: str,
        sha256: str,
        size: int,
        dims: Dims,
        ranges: Ranges,
    ) -> ModelRecord:
        info = self._run_check({"task": "inspect", "path": str(path)})
        specs = [TensorSpec.model_validate(s) for s in info["inputs"]]
        batch = data.fixed_batch(specs) or 1
        self._check_inputs(specs, dims, ranges, batch)

        checks = []
        for backend_id in self.available_backends():
            config = RunConfig(backend=backend_id, dims=dims, input_ranges=ranges, batch_size=batch)
            task = {
                "task": "check",
                "path": str(path),
                "inputs": info["inputs"],
                "config": config.model_dump(mode="json"),
            }
            try:
                result = self._run_check(task, gpu=get_backend(backend_id).device == "gpu")
                checks.append(
                    BackendCheck(backend=backend_id, ok=True, placement=result["placement"])
                )
            except EdgeGaugeError as error:
                checks.append(BackendCheck(backend=backend_id, ok=False, message=error.message))
        if not any(c.ok for c in checks):
            raise EdgeGaugeError(
                "incompatible_model",
                "No backend on this machine could run the model. "
                + " ".join(f"{c.backend}: {c.message}" for c in checks),
                status=422,
                details={"checks": [c.model_dump() for c in checks]},
            )
        return ModelRecord(
            id=new_id(),
            name=name,
            version=version,
            sha256=sha256,
            size_bytes=size,
            dims=dims,
            input_ranges=ranges,
            checks=checks,
            created_at=now(),
            **info,
        )

    def _run_check(self, task: dict[str, Any], *, gpu: bool = False) -> dict[str, Any]:
        result, _ = run_worker(
            task,
            timeout=self.settings.check_timeout_seconds,
            memory_mb=self.settings.max_memory_mb,
            gpu=gpu,
        )
        return result

    def _check_inputs(
        self, specs: list[TensorSpec], dims: Dims, ranges: Ranges, batch_size: int
    ) -> None:
        shapes = data.resolve_shapes(specs, dims, batch_size)
        data.check_ranges(specs, ranges)
        needed = data.batch_bytes(specs, shapes) / MIB
        if needed > self.settings.max_input_mb:
            raise EdgeGaugeError(
                "input_too_large",
                f"One batch needs {needed:.0f} MB of input. "
                f"The limit is {self.settings.max_input_mb} MB.",
                status=422,
            )

    def model_path(self, sha256: str) -> Path:
        return self.settings.models_dir / f"{sha256}.onnx"

    def delete_model(self, ref: str) -> None:
        model = self.store.get_model(ref)
        if self.store.delete_model(model.id):
            self.model_path(model.sha256).unlink(missing_ok=True)

    # Runs

    def submit(
        self, model_ref: str, config: RunConfig, *, rerun_of: str | None = None
    ) -> RunRecord:
        """Validate a benchmark and put it in the queue."""
        model = self.store.get_model(model_ref)
        get_backend(config.backend)
        status = next(b for b in self.environment()["backends"] if b["id"] == config.backend)
        if not status["available"]:
            raise EdgeGaugeError(
                "backend_unavailable",
                f"{status['label']} is not available here. {status['reason']}",
                status=422,
            )
        check = model.check_for(config.backend)
        if check and not check.ok:
            raise EdgeGaugeError(
                "backend_failed_check",
                f"{model.label} failed its test on {config.backend}: {check.message}",
                status=422,
            )
        # Store the merged values, so that the saved configuration is complete by itself.
        config = config.model_copy(
            update={
                "dims": model.dims | config.dims,
                "input_ranges": model.input_ranges | config.input_ranges,
            }
        )
        self._check_inputs(model.inputs, config.dims, config.input_ranges, config.batch_size)
        return self.store.add_run(
            model.id, config, max_queued=self.settings.max_queued_runs, rerun_of=rerun_of
        )

    def rerun(self, run_id: str) -> RunRecord:
        run = self.store.get_run(run_id)
        return self.submit(run.model_id, run.config, rerun_of=run.id)

    def execute(
        self,
        run_ids: list[str] | None = None,
        *,
        stop: threading.Event | None = None,
        on_progress: OnProgress | None = None,
        lock_timeout: float = -1,
    ) -> bool:
        """Run the oldest queued benchmark, or the given ones with their rounds interleaved.

        Returns False if there was nothing to do.
        """
        with self.exclusive(timeout=lock_timeout):
            self.store.fail_stale_runs()
            claimed = [self.store.claim(i) for i in run_ids] if run_ids else [self.store.claim()]
            active = [_Execution(self, run) for run in claimed if run]
            if not active:
                return False
            try:
                _execute(active, stop or threading.Event(), on_progress)
            except BaseException as error:
                # Ctrl-C or a bug: never leave a run marked as running.
                for item in active:
                    self.store.end_run(
                        item.run.id, RunStatus.FAILED, "interrupted", f"Stopped: {error!r}"
                    )
                raise
            return True

    def compare(
        self, baseline_id: str, candidate_ids: list[str], thresholds: Thresholds
    ) -> dict[str, Any]:
        baseline = self.store.get_run(baseline_id)
        candidates = [self.store.get_run(i) for i in candidate_ids]
        models = {r.model_id: self.store.get_model(r.model_id) for r in [baseline, *candidates]}
        return compare_runs(baseline, candidates, thresholds, models)


class _Execution:
    """One claimed run and the rounds collected for it so far."""

    def __init__(self, service: Service, run: RunRecord) -> None:
        self.service = service
        self.run = run
        self.model = service.store.get_model(run.model_id)
        self.rounds: list[dict[str, Any]] = []
        self.seconds_left = float(service.settings.max_run_seconds)
        self.finished = False

    def record_environment(self) -> None:
        described = dict(self.service.environment())
        described["cpu_busy_before_pct"] = psutil.cpu_percent(interval=0.5)
        described["effective_threads"] = self._threads()
        self.service.store.set_environment(self.run.id, described)
        self.busy_pct = described["cpu_busy_before_pct"]

    def _threads(self) -> int:
        return self.run.config.intra_op_threads or environment.default_threads()

    def run_round(self, stop: threading.Event, on_progress: OnProgress | None) -> None:
        config = self.run.config
        number = len(self.rounds) + 1
        store = self.service.store

        def report(event: dict[str, Any]) -> None:
            done = event.get("done", 0)
            before = (number - 1) * config.iterations
            progress = {
                "phase": event.get("phase", "measuring"),
                "round": number,
                "rounds": config.rounds,
                "done": done,
                "iterations": config.iterations,
                "percent": round((before + done) / (config.rounds * config.iterations) * 100, 1),
            }
            store.set_progress(self.run.id, progress)
            if on_progress:
                on_progress(self.run, progress)

        started = time.monotonic()
        task = {
            "task": "round",
            "path": str(self.service.model_path(self.model.sha256)),
            "inputs": [s.model_dump() for s in self.model.inputs],
            "config": {**config.model_dump(mode="json"), "intra_op_threads": self._threads()},
        }
        result, resources = run_worker(
            task,
            timeout=max(self.seconds_left, 1),
            memory_mb=self.service.settings.max_memory_mb,
            gpu=get_backend(config.backend).device == "gpu",
            on_event=report,
            should_stop=lambda: stop.is_set() or store.cancel_requested(self.run.id),
        )
        self.seconds_left -= time.monotonic() - started
        self.rounds.append({**result, "resources": resources})

    def complete(self) -> None:
        if not any(any(r["ok"]) for r in self.rounds):
            message = next((m for r in self.rounds for m in r["errors"]), "unknown error")
            raise EdgeGaugeError("inference_failed", f"Every inference failed: {message}")
        timeline = [
            {"round": n, "points": r["resources"].pop("timeline")}
            for n, r in enumerate(self.rounds, 1)
        ]
        summary = stats.summarize(self.rounds, items_per_inference=self.run.config.batch_size)
        summary["input_pool"] = self.rounds[0]["pool_size"]
        if self.busy_pct > BUSY_HOST_PCT:
            summary["warnings"].append(
                {
                    "code": "busy_host",
                    "message": f"Other programs used {self.busy_pct:.0f}% of the CPU just before "
                    "this run. Close them and measure again.",
                }
            )
        self.service.store.complete_run(
            self.run.id,
            input_digest=self.rounds[0]["input_digest"],
            summary=summary,
            timeline=timeline,
            samples=self._samples(),
        )
        self.finished = True

    def _samples(self) -> Iterator[SampleRow]:
        for number, r in enumerate(self.rounds, 1):
            columns = zip(
                r["client"], r["start_ns"], r["infer_ns"], r["e2e_ns"], r["ok"], strict=True
            )
            for seq, (client, start, inference, total, ok) in enumerate(columns):
                yield number, seq, client, start, inference, total, int(ok)

    def end(self, status: RunStatus, code: str, message: str) -> None:
        self.service.store.end_run(self.run.id, status, code, message)
        self.finished = True


def _execute(
    items: list[_Execution], stop: threading.Event, on_progress: OnProgress | None
) -> None:
    for item in items:
        item.record_environment()
    for number in range(max(i.run.config.rounds for i in items)):
        # Reverse every other round (A B, B A, ...), so that slow drift of the machine does not
        # always hit the same run.
        for item in items if number % 2 == 0 else reversed(items):
            if item.finished or number >= item.run.config.rounds:
                continue
            try:
                item.run_round(stop, on_progress)
                if len(item.rounds) == item.run.config.rounds:
                    item.complete()
            except Cancelled:
                if stop.is_set():
                    item.end(
                        RunStatus.FAILED,
                        "interrupted",
                        "EdgeGauge stopped while this run was in progress.",
                    )
                else:
                    item.end(RunStatus.CANCELLED, "cancelled", "Cancelled on request.")
            except EdgeGaugeError as error:
                item.end(RunStatus.FAILED, error.code, error.message)


class Executor:
    """Background thread that works through the queue, one benchmark at a time."""

    def __init__(self, service: Service) -> None:
        self._service = service
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="executor", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def wake(self) -> None:
        self._wake.set()

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=10)

    def _loop(self) -> None:
        with contextlib.suppress(EdgeGaugeError):
            self._service.environment()  # Detect early, so the first page load does not wait.
        while not self._stop.is_set():
            # The CLI can add runs from another process, so look at the database regularly.
            self._wake.wait(timeout=1.0)
            self._wake.clear()
            while not self._stop.is_set() and self._service.store.has_queued():
                try:
                    if not self._service.execute(stop=self._stop, lock_timeout=1):
                        break
                except EdgeGaugeError as error:
                    if error.code != "benchmark_running":
                        log.warning("Run failed to start: %s", error.message)
                    break  # Try again on the next turn.
                except Exception:
                    log.exception("Unexpected error while running a benchmark")
                    break
