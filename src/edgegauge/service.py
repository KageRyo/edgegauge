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
from edgegauge.backends import CompilingBackend, get_backend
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
DETECTION_RETRY_SECONDS = 60.0
ABANDONED_AFTER_SECONDS = 3600.0
# Backends round differently, 8-bit models most of all: about 0.2. Wrong results are near 1.
WRONG_RESULT = 0.5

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
        # Held for moments only, to keep a model's file and its database entry together.
        self._files = FileLock(settings.data_dir / "models.lock")
        self._environment: dict[str, Any] | None = None

    # Environment

    def environment(self, *, timeout: float = 30) -> dict[str, Any]:
        """Describe this machine. Detected on first use and then remembered.

        Detection starts every backend, so it waits for a running benchmark to finish.
        """
        if self._environment is None:
            with self.exclusive(timeout):
                if self._environment is None:
                    self._tidy()
                    self._environment = environment.capture(
                        timeout=self.settings.check_timeout_seconds,
                        memory_mb=self.settings.max_memory_mb,
                    )
        return self._environment

    def refresh_environment(self) -> dict[str, Any]:
        with self.exclusive(timeout=2):
            self._environment = None
            return self.environment()

    def available_backends(self) -> list[str]:
        return [b["id"] for b in self.environment()["backends"] if b["available"]]

    @contextmanager
    def exclusive(self, timeout: float = -1) -> Iterator[None]:
        """Hold the machine for one benchmark. Anything that loads a model takes this lock.

        A thread that already holds it can take it again.
        """
        try:
            self._lock.acquire(timeout=timeout)
        except Timeout as error:
            raise EdgeGaugeError(
                "benchmark_running",
                "Another benchmark is running, and this would disturb its timing. "
                "Try again when it has finished.",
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
        dims, input_ranges = dims or {}, input_ranges or {}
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
            # A known file needs no check, so it does not have to wait for the machine.
            if existing := self._known_version(name, version, sha256, dims, input_ranges):
                return existing, False
            with self.exclusive(timeout=10):
                # Another upload of the same file can have finished in the meantime.
                if existing := self._known_version(name, version, sha256, dims, input_ranges):
                    return existing, False
                record = self._check_upload(path, name, version, sha256, size, dims, input_ranges)
                with self._files:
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

    def _known_version(
        self, name: str, version: str, sha256: str, dims: Dims, ranges: Ranges
    ) -> ModelRecord | None:
        try:
            existing = self.store.get_model(f"{name}:{version}")
        except EdgeGaugeError:
            return None
        if existing.sha256 != sha256:
            raise version_taken(name, version)
        # Settings that are left out mean "as before".
        if (dims and dims != existing.dims) or (ranges and ranges != existing.input_ranges):
            raise EdgeGaugeError(
                "version_exists",
                f"{name}:{version} is already registered with other dimensions or input ranges. "
                "Set them for the run, or use a new version name.",
                status=409,
            )
        return existing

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
        self._check_inputs(specs, dims, ranges, batch_size=1)

        checks: list[BackendCheck] = []
        answers = self.settings.engines_dir / f"{new_id()}.answers"
        backends = self.available_backends()
        for backend_id in backends:
            config = RunConfig(backend=backend_id, dims=dims, input_ranges=ranges)
            gpu = get_backend(backend_id).device == "gpu"
            task = {
                "path": str(path),
                "inputs": info["inputs"],
                "config": config.model_dump(mode="json"),
            }
            if gpu and answers.exists():
                task["answers"] = str(answers)
            try:
                result = self._run_check({**task, "task": "check"}, gpu=gpu)
                checks.append(
                    BackendCheck(
                        backend=backend_id,
                        ok=True,
                        placement=result["placement"],
                        operators=result["operators"],
                        cpu_difference=result["cpu_difference"],
                    )
                )
            except EdgeGaugeError as error:
                checks.append(BackendCheck(backend=backend_id, ok=False, message=error.message))
                continue
            if backend_id == "cpu" and len(backends) > 1:
                with contextlib.suppress(EdgeGaugeError):
                    self._run_check({**task, "task": "answer", "answers": str(answers)})
        answers.unlink(missing_ok=True)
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
        needed = data.batch_bytes(specs, shapes)
        if needed > self.settings.max_input_mb * MIB:
            raise EdgeGaugeError(
                "input_too_large",
                # Shapes in a file can be too large for a float.
                f"One batch needs {min(needed, 2**60) / MIB:.0f} MB of input. "
                f"The limit is {self.settings.max_input_mb} MB.",
                status=422,
            )

    def model_path(self, sha256: str) -> Path:
        return self.settings.models_dir / f"{sha256}.onnx"

    def delete_model(self, ref: str) -> None:
        model = self.store.get_model(ref)
        with self._files:
            if self.store.delete_model(model.id):
                self.model_path(model.sha256).unlink(missing_ok=True)

    def _tidy(self) -> None:
        """Remove what a killed process left behind. Only call this while holding the machine."""
        for file in self.settings.engines_dir.iterdir():
            file.unlink(missing_ok=True)
        # An upload that is still being received does not need the machine yet, so go by age.
        for upload in self.settings.models_dir.glob("*.upload"):
            with contextlib.suppress(OSError):
                if time.time() - upload.stat().st_mtime > ABANDONED_AFTER_SECONDS:
                    upload.unlink()

    # Runs

    def submit(
        self, model_ref: str, config: RunConfig, *, rerun_of: str | None = None
    ) -> RunRecord:
        """Validate a benchmark and put it in the queue."""
        self.recover()
        model = self.store.get_model(model_ref)
        if isinstance(get_backend(config.backend), CompilingBackend) and (
            config.intra_op_threads or config.graph_optimization != "all"
        ):
            raise EdgeGaugeError(
                "unused_setting",
                "Threads and graph optimization are settings of ONNX Runtime. "
                f"The backend '{config.backend}' does not have them.",
                status=422,
            )
        try:
            require_backend(self.environment(timeout=2), config.backend)
        except EdgeGaugeError as error:
            # Another process is measuring, so this one cannot look for backends yet. Queue the
            # run anyway. The backend is checked again when its turn comes.
            if error.code != "benchmark_running":
                raise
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

    def recover(self) -> None:
        """Close runs whose process is gone. Whoever holds the lock knows that nothing runs."""
        if self.store.has_running():
            with contextlib.suppress(EdgeGaugeError), self.exclusive(timeout=0):
                self.store.fail_stale_runs()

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
            finally:
                for item in active:
                    item.engine.unlink(missing_ok=True)
            return True

    def compare(
        self, baseline_id: str, candidate_ids: list[str], thresholds: Thresholds
    ) -> dict[str, Any]:
        baseline = self.store.get_run(baseline_id)
        candidates = [self.store.get_run(i) for i in candidate_ids]
        models = {r.model_id: self.store.get_model(r.model_id) for r in [baseline, *candidates]}
        return compare_runs(baseline, candidates, thresholds, models)


def require_backend(environment: dict[str, Any], backend_id: str) -> None:
    status = next(b for b in environment["backends"] if b["id"] == backend_id)
    if not status["available"]:
        raise EdgeGaugeError(
            "backend_unavailable",
            f"{status['label']} is not available here. {status['reason']}",
            status=422,
        )


class _Execution:
    """One claimed run and the rounds collected for it so far."""

    def __init__(self, service: Service, run: RunRecord) -> None:
        self.service = service
        self.run = run
        self.model = service.store.get_model(run.model_id)
        self.rounds: list[dict[str, Any]] = []
        self.seconds_left = float(service.settings.max_run_seconds)
        self.finished = False
        self.compiles = isinstance(get_backend(run.config.backend), CompilingBackend)
        self.engine = service.settings.engines_dir / f"{run.id}.engine"
        self.answers = service.settings.engines_dir / f"{run.id}.answers"
        self.build: dict[str, float] | None = None
        self.cpu_difference: float | None = None

    def record_environment(self) -> None:
        described = environment.current(self.service.environment())
        require_backend(described, self.run.config.backend)
        described["cpu_busy_before_pct"] = psutil.cpu_percent(interval=0.5)
        described["effective_threads"] = None if self.compiles else self._threads()
        self.service.store.set_environment(self.run.id, described)
        self.busy_pct = described["cpu_busy_before_pct"]

    def _threads(self) -> int:
        return self.run.config.intra_op_threads or environment.default_threads()

    def build_engine(self, stop: threading.Event, on_progress: OnProgress | None) -> None:
        """Compile the model once. Every round then loads the same engine."""
        result, resources = self._work(
            {"task": "build", "output": str(self.engine)},
            self.service.model_path(self.model.sha256),
            stop,
            on_progress,
        )
        self.build = {
            "ms": result["build_ns"] / 1e6,
            "engine_mb": result["engine_mb"],
            "peak_memory_mb": resources["memory"]["peak_mb"],
        }

    @property
    def loadable(self) -> Path:
        return self.engine if self.compiles else self.service.model_path(self.model.sha256)

    def compare_with_cpu(self, stop: threading.Event, on_progress: OnProgress | None) -> None:
        """Compare one result of what is going to be measured with the CPU.

        A runtime can be fast and wrong. This is extra information, so whatever goes wrong here,
        for example a model that is too large for the CPU, must not fail the run or use its time.
        """
        model, answers = self.service.model_path(self.model.sha256), {"answers": str(self.answers)}
        try:
            answer = {"task": "answer", **answers}
            self._work(answer, model, stop, on_progress, backend="cpu", extra=True)
            check = {"task": "check", "built": self.compiles, **answers}
            result, _ = self._work(check, self.loadable, stop, on_progress, extra=True)
            self.cpu_difference = result["cpu_difference"]
        except EdgeGaugeError as error:
            log.info("Run %s was not compared with the CPU: %s", self.run.id, error.message)
        finally:
            self.answers.unlink(missing_ok=True)

    def run_round(self, stop: threading.Event, on_progress: OnProgress | None) -> None:
        result, resources = self._work({"task": "round"}, self.loadable, stop, on_progress)
        self.rounds.append({**result, "resources": resources})

    def _work(
        self,
        task: dict[str, Any],
        path: Path,
        stop: threading.Event,
        on_progress: OnProgress | None,
        *,
        backend: str | None = None,
        extra: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Give one task to a worker, pass on its progress, and count its time.

        Extra work has a time limit of its own and does not count.
        """
        config = self.run.config
        settings = self.service.settings
        backend = backend or config.backend
        changed = {"backend": backend, "intra_op_threads": self._threads()}
        number = len(self.rounds) + 1
        store = self.service.store

        phase, part = "starting", 0.0

        def report(event: dict[str, Any]) -> None:
            nonlocal phase, part
            phase = event.get("phase", phase)
            if "done" in event:
                part = event["done"] / event["total"]
            progress = {
                "phase": phase,
                "round": number,
                "rounds": config.rounds,
                "percent": round((number - 1 + part) / config.rounds * 100, 1),
            }
            store.set_progress(self.run.id, progress)
            if on_progress:
                on_progress(self.run, progress)

        started = time.monotonic()
        found = run_worker(
            {
                **task,
                "path": str(path),
                "inputs": [s.model_dump() for s in self.model.inputs],
                "config": {**config.model_dump(mode="json"), **changed},
            },
            timeout=settings.check_timeout_seconds if extra else max(self.seconds_left, 1),
            memory_mb=settings.max_memory_mb,
            gpu=get_backend(backend).device == "gpu",
            on_event=report,
            should_stop=lambda: stop.is_set() or store.cancel_requested(self.run.id),
        )
        if not extra:
            self.seconds_left -= time.monotonic() - started
        return found

    def complete(self) -> None:
        if not any(any(r["inference"]["ok"]) for r in self.rounds):
            message = next((m for r in self.rounds for m in r["inference"]["errors"]), "unknown")
            raise EdgeGaugeError("inference_failed", f"Every inference failed: {message}")
        timeline = [
            {"round": n, "points": r["resources"].pop("timeline")}
            for n, r in enumerate(self.rounds, 1)
        ]
        summary = stats.summarize(self.rounds, items_per_inference=self.run.config.batch_size)
        summary["build"] = self.build
        summary["cpu_difference"] = self.cpu_difference
        if (self.cpu_difference or 0) > WRONG_RESULT:
            summary["warnings"].append(
                {
                    "code": "wrong_result",
                    "message": "The results are far from those of the CPU "
                    f"(difference {self.cpu_difference:.0%}). Make sure that this backend "
                    "calculates the model correctly before you use its speed.",
                }
            )
        summary["operators"] = operators = self.rounds[0]["operators"]
        nodes = {device: sum(kinds.values()) for device, kinds in operators.items()}
        on_cpu, total = nodes.get("CPU", 0), sum(nodes.values())
        if get_backend(self.run.config.backend).device == "gpu" and on_cpu * 2 > total:
            summary["warnings"].append(
                {
                    "code": "mostly_cpu",
                    "message": f"{on_cpu} of {total} nodes ran on the CPU, so this result says "
                    "little about the GPU.",
                }
            )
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
            for name in stats.STAGES:
                stage = r[name]
                columns = zip(
                    stage["client"],
                    stage["start_ns"],
                    stage["duration_ns"],
                    stage["ok"],
                    strict=True,
                )
                for seq, (client, start, duration, ok) in enumerate(columns):
                    yield name, number, seq, client, start, duration, int(ok)

    def end(self, status: RunStatus, code: str, message: str) -> None:
        self.service.store.end_run(self.run.id, status, code, message)
        self.finished = True


def _execute(
    items: list[_Execution], stop: threading.Event, on_progress: OnProgress | None
) -> None:
    for item in items:
        with _outcome(item, stop):
            item.record_environment()
            if item.compiles:
                item.build_engine(stop, on_progress)
            if get_backend(item.run.config.backend).device == "gpu":
                item.compare_with_cpu(stop, on_progress)
    for number in range(max(i.run.config.rounds for i in items)):
        # Reverse every other round (A B, B A, ...), so that slow drift of the machine does not
        # always hit the same run.
        for item in items if number % 2 == 0 else reversed(items):
            if item.finished or number >= item.run.config.rounds:
                continue
            with _outcome(item, stop):
                item.run_round(stop, on_progress)
                if len(item.rounds) == item.run.config.rounds:
                    item.complete()


@contextmanager
def _outcome(item: _Execution, stop: threading.Event) -> Iterator[None]:
    """End the run if its work was cancelled or failed. Other runs continue."""
    try:
        yield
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
        self._detect_after = 0.0

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def start(self) -> None:
        self._thread.start()

    def wake(self) -> None:
        self._wake.set()

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=10)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._turn()
            except EdgeGaugeError as error:
                # Another process holds the machine. Try again on the next turn.
                if error.code != "benchmark_running":
                    log.warning("Benchmark not started: %s", error.message)
            except Exception:
                # A full disk or a locked database must not stop the queue for good.
                log.exception("Unexpected error in the benchmark queue")
            # The CLI can add runs from another process, so look at the database regularly.
            self._wake.wait(timeout=1.0)
            self._wake.clear()

    def _turn(self) -> None:
        self._service.recover()
        self._detect()
        while not self._stop.is_set() and self._service.store.has_queued():
            self._service.execute(stop=self._stop, lock_timeout=1)

    def _detect(self) -> None:
        """Look for backends before anyone asks, so that the first page load is quick."""
        if time.monotonic() < self._detect_after:
            return
        try:
            self._service.environment(timeout=1)
        except EdgeGaugeError as error:
            if error.code != "benchmark_running":
                # It would fail again right away, and each attempt disturbs other benchmarks.
                self._detect_after = time.monotonic() + DETECTION_RETRY_SECONDS
                log.warning("Could not look for backends: %s", error.message)
