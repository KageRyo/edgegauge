"""Child process that touches model files and measures inference.

It reads one JSON task from stdin and writes JSON events to stdout. Keeping this work out of
the main process means a crash, a hang or a memory blow-up in a model cannot take down the
server, a run can be cancelled by ending the process, and every round starts equally cold.
"""

from __future__ import annotations

import contextlib
import gc
import io
import itertools
import json
import os
import sys
import threading
import time
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import psutil

from edgegauge import inputs as data
from edgegauge.backends import BackendUnavailable, CompilingBackend, Session, get_backend
from edgegauge.errors import EdgeGaugeError, readable
from edgegauge.schemas import RunConfig, TensorSpec

MIB = 1024 * 1024
POOL_BUDGET_BYTES = 256 * MIB
PROGRESS_INTERVAL = 0.5

Emit = Callable[[dict[str, Any]], None]


def run_round(task: dict[str, Any], emit: Emit) -> dict[str, Any]:
    """Load the model once, warm it up, and measure `iterations` inferences in two stages.

    The first stage calls nothing but the runtime. The second one adds decoding the request and
    encoding the answer. They are separate because that extra work holds Python's global lock:
    in one loop with several clients it would slow down the inferences it is measured with.
    """
    config = RunConfig.model_validate(task["config"])
    specs = [TensorSpec.model_validate(s) for s in task["inputs"]]
    backend = get_backend(config.backend)

    emit({"event": "phase", "phase": "preparing"})
    batches = make_pool(specs, config)
    payloads = [_encode(list(b.values())) for b in batches]
    names = [s.name for s in specs]
    backend.prepare()

    process = psutil.Process()
    before_load = process.memory_info().rss
    emit({"event": "phase", "phase": "loading"})
    started = time.perf_counter_ns()
    session = _load(backend, Path(task["path"]), config)
    load_ns = time.perf_counter_ns() - started
    after_load = process.memory_info().rss

    def infer(i: int) -> None:
        session.run(batches[i % len(batches)])

    def serve(i: int) -> None:
        arrays = _decode(payloads[i % len(payloads)])
        _encode(session.run(dict(zip(names, arrays, strict=True))))

    first_ns = None
    if config.warmup:
        emit({"event": "phase", "phase": "warmup"})
        # The very first inference allocates memory and compiles kernels, so it is timed alone.
        first_ns = _first(drive(infer, count=1, clients=1))
        if config.warmup > 1:
            clients = min(config.concurrency, config.warmup - 1)
            drive(infer, count=config.warmup - 1, clients=clients)

    def report(offset: int) -> Callable[[int], None]:
        total = 2 * config.iterations
        return lambda done: emit({"event": "progress", "done": offset + done, "total": total})

    gc.collect()
    gc.disable()
    emit({"event": "phase", "phase": "measuring"})
    cpu_before = time.process_time_ns()
    inference = drive(infer, config.iterations, config.concurrency, report(0))
    cpu_ns = time.process_time_ns() - cpu_before
    emit({"event": "phase", "phase": "end_to_end"})
    end_to_end = drive(serve, config.iterations, config.concurrency, report(config.iterations))
    gc.enable()
    emit({"event": "phase", "phase": "finishing"})

    return {
        "inference": inference,
        "end_to_end": end_to_end,
        "load_ns": load_ns,
        "first_ns": first_ns if config.warmup else _first(inference),
        "cpu_ns": cpu_ns,
        "before_load_mb": before_load / MIB,
        "after_load_mb": after_load / MIB,
        "input_digest": data.digest(batches),
        "operators": session.placement(),
    }


def make_pool(specs: list[TensorSpec], config: RunConfig) -> list[data.Feeds]:
    shapes = data.resolve_shapes(specs, config.dims, config.batch_size)
    size = max(data.batch_bytes(specs, shapes), 1)
    count = max(1, min(data.POOL_SIZE, POOL_BUDGET_BYTES // size))
    return [
        data.make_batch(specs, shapes, seed=config.seed, index=i, ranges=config.input_ranges)
        for i in range(count)
    ]


def _load(backend: Any, path: Path | bytes, config: RunConfig) -> Session:
    try:
        session: Session = backend.load(
            path,
            threads=config.intra_op_threads,
            optimization=config.graph_optimization,
            clients=config.concurrency,
        )
        return session
    except BackendUnavailable:
        raise
    except Exception as error:
        raise _failure("load_failed", error) from error


def drive(
    request: Callable[[int], None],
    count: int,
    clients: int,
    progress: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Closed-loop load: each client sends its next request as soon as the last one returns."""
    # Plain lists: storing into them is several times faster than into NumPy arrays.
    start_ns, duration_ns, client_of = [0] * count, [0] * count, [0] * count
    ok = [False] * count
    errors: list[str] = []
    ticket = itertools.count()
    barrier = threading.Barrier(clients + 1)
    clock = time.perf_counter_ns

    def client(ident: int) -> None:
        barrier.wait()
        while (i := next(ticket)) < count:
            begin = clock()
            try:
                request(i)
                end = clock()
                ok[i] = True
            except Exception as error:
                end = clock()
                message = _describe(error)
                if len(errors) < 5 and message not in errors:
                    errors.append(message)
            start_ns[i] = begin
            duration_ns[i] = end - begin
            client_of[i] = ident

    threads = [threading.Thread(target=client, args=(n,), daemon=True) for n in range(clients)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        while thread.is_alive():
            thread.join(PROGRESS_INTERVAL)
            if progress and thread.is_alive():
                progress(count - start_ns.count(0))

    begin = min(start_ns)
    return {
        "wall_ns": max(s + d for s, d in zip(start_ns, duration_ns, strict=True)) - begin,
        "start_ns": [s - begin for s in start_ns],
        "duration_ns": duration_ns,
        "client": client_of,
        "ok": ok,
        "errors": errors,
    }


def _first(stage: dict[str, Any]) -> int | None:
    """Duration of the first inference, or None if it failed."""
    return stage["duration_ns"][0] if stage["ok"][0] else None


def _encode(arrays: list[np.ndarray[Any, Any]]) -> list[bytes]:
    encoded = []
    for array in arrays:
        buffer = io.BytesIO()
        np.save(buffer, array.astype(str) if array.dtype == object else array, allow_pickle=False)
        encoded.append(buffer.getvalue())
    return encoded


def _decode(payload: list[bytes]) -> list[np.ndarray[Any, Any]]:
    return [np.load(io.BytesIO(item), allow_pickle=False) for item in payload]


def build_engine(task: dict[str, Any], emit: Emit) -> dict[str, Any]:
    """Compile the model for this device and write the result to `output`."""
    config = RunConfig.model_validate(task["config"])
    specs = [TensorSpec.model_validate(s) for s in task["inputs"]]
    backend = get_backend(config.backend)
    backend.prepare()
    emit({"event": "phase", "phase": "building"})
    started = time.perf_counter_ns()
    engine = _build(backend, Path(task["path"]), specs, config)
    build_ns = time.perf_counter_ns() - started
    Path(task["output"]).write_bytes(engine)
    return {"build_ns": build_ns, "engine_mb": len(engine) / MIB}


def _build(backend: Any, path: Path, specs: list[TensorSpec], config: RunConfig) -> bytes:
    shapes = data.resolve_shapes(specs, config.dims, config.batch_size)
    names = [s.name for s in specs]
    try:
        engine: bytes = backend.build(path, dict(zip(names, shapes, strict=True)))
        return engine
    except BackendUnavailable:
        raise
    except Exception as error:
        raise _failure("build_failed", error) from error


def check_model(task: dict[str, Any], emit: Emit) -> dict[str, Any]:
    """Run one inference to prove that this model works on this backend."""
    config = RunConfig.model_validate(task["config"])
    specs = [TensorSpec.model_validate(s) for s in task["inputs"]]
    backend = get_backend(config.backend)
    backend.prepare()
    path = Path(task["path"])
    feeds = make_pool(specs, config)[0]
    expected = _on_the_cpu(path, feeds) if backend.device == "gpu" else None
    compiles = isinstance(backend, CompilingBackend)
    session = _load(backend, _build(backend, path, specs, config) if compiles else path, config)
    try:
        outputs = session.run(feeds)
    except Exception as error:
        raise _failure("inference_failed", error) from error
    operators = session.placement()
    return {
        "placement": {device: sum(found.values()) for device, found in operators.items()},
        "operators": operators,
        "cpu_difference": _difference(expected, outputs),
    }


def compare_with_cpu(task: dict[str, Any], emit: Emit) -> dict[str, Any]:
    """Run one inference with exactly what is going to be measured, and the same on the CPU.

    A runtime can be fast and wrong. A process of its own keeps this out of the measurement.
    """
    config = RunConfig.model_validate(task["config"])
    specs = [TensorSpec.model_validate(s) for s in task["inputs"]]
    emit({"event": "phase", "phase": "checking"})
    feeds = make_pool(specs, config)[0]
    expected = _on_the_cpu(Path(task["model"]), feeds)
    backend = get_backend(config.backend)
    backend.prepare()
    session = _load(backend, Path(task["path"]), config)
    try:
        return {"cpu_difference": _difference(expected, session.run(feeds))}
    except Exception:
        return {"cpu_difference": None}  # The rounds will count and report the failure.


def _on_the_cpu(path: Path, feeds: data.Feeds) -> list[np.ndarray[Any, Any]] | None:
    try:
        backend = get_backend("cpu")
        backend.prepare()
        return backend.load(path).run(feeds)
    except Exception:
        return None  # Some models work on one backend only.


def _difference(
    expected: list[np.ndarray[Any, Any]] | None, found: list[np.ndarray[Any, Any]]
) -> float | None:
    """The worst output's distance from the expected one, relative to the larger of the two."""
    if expected is None:
        return None
    worst = 0.0
    for a, b in zip(expected, found, strict=True):
        if a.dtype.kind not in "biuf":
            continue
        x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
        usable = np.isfinite(x)
        if x.shape != y.shape or not np.array_equal(usable, np.isfinite(y)):
            return 1.0
        x, y = x[usable], y[usable]
        size = max(float(np.linalg.norm(x)), float(np.linalg.norm(y)))
        if size:
            worst = max(worst, float(np.linalg.norm(x - y)) / size)
    return worst


def probe_backend(task: dict[str, Any], emit: Emit) -> dict[str, Any]:
    backend = get_backend(task["backend"])
    try:
        backend.probe()
    except BackendUnavailable as error:
        return {"available": False, "reason": str(error)}
    except Exception as error:
        return {"available": False, "reason": _describe(error)}
    return {"available": True, "reason": "", "version": backend.version()}


def describe_runtime(task: dict[str, Any], emit: Emit) -> dict[str, Any]:
    import onnxruntime as ort

    package = "unknown"
    for name in ("onnxruntime-gpu", "onnxruntime"):
        try:
            metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
        package = name
        break
    return {
        "onnxruntime": ort.__version__,
        "onnxruntime_package": package,
        "providers_compiled_in": ort.get_available_providers(),
        "numpy": np.__version__,
        "onnx": metadata.version("onnx"),
        "python": sys.version.split()[0],
    }


def inspect(task: dict[str, Any], emit: Emit) -> dict[str, Any]:
    from edgegauge.inspect_model import inspect_model

    return inspect_model(Path(task["path"]))


TASKS: dict[str, Callable[[dict[str, Any], Emit], dict[str, Any]]] = {
    "build": build_engine,
    "compare": compare_with_cpu,
    "round": run_round,
    "check": check_model,
    "probe": probe_backend,
    "runtime": describe_runtime,
    "inspect": inspect,
}


def _failure(code: str, error: Exception) -> EdgeGaugeError:
    text = _describe(error)
    hints = ("allocate memory", "bad_alloc", "bad allocation", "out_of_memory")
    if any(hint in text.lower() for hint in hints):
        return EdgeGaugeError(
            "memory_limit",
            "The model asked for more memory than it can have. Try a smaller batch size or smaller "
            "dimensions. EDGEGAUGE_MAX_MEMORY_MB raises the limit for the CPU.",
        )
    return EdgeGaugeError(code, text)


def _describe(error: BaseException) -> str:
    return readable(str(error)) or type(error).__name__


def _limit_memory(limit_mb: int | None) -> None:
    """Hard stop below the supervisor's own check. Linux only; CUDA reserves too much for it."""
    if sys.platform != "linux":
        return
    import resource

    # If the whole machine runs out of memory, the kernel should end this process and not a
    # service that happens to run next to it.
    with contextlib.suppress(OSError):
        Path("/proc/self/oom_score_adj").write_text("1000", encoding="ascii")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if limit_mb:
        limit = (limit_mb + 2048) * MIB
        resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))


def _exit_with_parent(stdin: TextIO) -> None:
    """The parent keeps stdin open. End of file means that it is gone."""
    stdin.read()
    os._exit(3)


def main() -> None:
    # Keep the event channel private: native code that prints to stdout must not corrupt it.
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    lock = threading.Lock()

    def emit(event: dict[str, Any]) -> None:
        with lock:
            channel.write(json.dumps(event) + "\n")
            channel.flush()

    def fail(code: str, message: str) -> None:
        # Errors are stored and exported. Where the file lies is nobody else's business.
        files = {"path": "the model file", "model": "the model file", "output": "the engine file"}
        for key, name in files.items():
            message = message.replace(task.get(key) or "\0", name)
        emit({"event": "error", "code": code, "message": readable(message)})

    emit({"event": "started", "pid": os.getpid()})
    task = json.loads(sys.stdin.readline())
    threading.Thread(target=_exit_with_parent, args=(sys.stdin,), daemon=True).start()
    _limit_memory(task.get("limit_mb"))
    try:
        emit({"event": "result", "result": TASKS[task["task"]](task, emit)})
    except EdgeGaugeError as error:
        fail(error.code, error.message)
    except BackendUnavailable as error:
        fail("backend_unavailable", str(error))
    except MemoryError:
        fail("memory_limit", "The model ran out of memory.")
    except Exception as error:
        fail("worker_error", _describe(error))
    channel.flush()
    # Skip interpreter shutdown: GPU libraries sometimes crash there after a good result.
    os._exit(0)


if __name__ == "__main__":
    main()
