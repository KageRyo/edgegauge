"""Child process that touches model files and measures inference.

It reads one JSON task from stdin and writes JSON events to stdout. Keeping this work out of
the main process means a crash, a hang or a memory blow-up in a model cannot take down the
server, a run can be cancelled by ending the process, and every round starts equally cold.
"""

from __future__ import annotations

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
from edgegauge.backends import BackendUnavailable, Session, get_backend
from edgegauge.errors import EdgeGaugeError
from edgegauge.schemas import RunConfig, TensorSpec

MIB = 1024 * 1024
POOL_BUDGET_BYTES = 256 * MIB
PROGRESS_INTERVAL = 0.5

Emit = Callable[[dict[str, Any]], None]


def run_round(task: dict[str, Any], emit: Emit) -> dict[str, Any]:
    """Load the model once, warm it up, and measure `iterations` inferences."""
    config = RunConfig.model_validate(task["config"])
    specs = [TensorSpec.model_validate(s) for s in task["inputs"]]
    backend = get_backend(config.backend)

    emit({"event": "phase", "phase": "preparing"})
    batches = make_pool(specs, config)
    payloads = [_encode(list(b.values())) for b in batches]
    input_digest = data.digest(batches)
    names = [s.name for s in specs]
    del batches
    backend.prepare()

    process = psutil.Process()
    before_load = process.memory_info().rss
    emit({"event": "phase", "phase": "loading"})
    started = time.perf_counter_ns()
    session = _load(backend, task["path"], config)
    load_ns = time.perf_counter_ns() - started
    after_load = process.memory_info().rss

    emit({"event": "phase", "phase": "warmup"})
    first_ns: int | None = None
    if config.warmup:
        # The very first inference allocates memory and compiles kernels, so it is timed alone.
        warm = _drive(session, names, payloads, count=1, clients=1)
        first_ns = int(warm["infer_ns"][0])
        if config.warmup > 1:
            clients = min(config.concurrency, config.warmup - 1)
            _drive(session, names, payloads, count=config.warmup - 1, clients=clients)

    emit({"event": "phase", "phase": "measuring"})
    gc.collect()
    gc.disable()
    cpu_before = time.process_time_ns()
    result = _drive(
        session,
        names,
        payloads,
        count=config.iterations,
        clients=config.concurrency,
        progress=lambda done: emit({"event": "progress", "done": done}),
    )
    cpu_ns = time.process_time_ns() - cpu_before
    gc.enable()
    emit({"event": "phase", "phase": "finishing"})

    if first_ns is None:
        first_ns = int(result["infer_ns"][0])
    return {
        **{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in result.items()},
        "load_ns": load_ns,
        "first_ns": first_ns,
        "cpu_ns": cpu_ns,
        "before_load_mb": before_load / MIB,
        "after_load_mb": after_load / MIB,
        "input_digest": input_digest,
        "pool_size": len(payloads),
    }


def make_pool(specs: list[TensorSpec], config: RunConfig) -> list[data.Feeds]:
    shapes = data.resolve_shapes(specs, config.dims, config.batch_size)
    size = max(data.batch_bytes(specs, shapes), 1)
    count = max(1, min(data.POOL_SIZE, POOL_BUDGET_BYTES // size))
    return [
        data.make_batch(specs, shapes, seed=config.seed, index=i, ranges=config.input_ranges)
        for i in range(count)
    ]


def _load(backend: Any, path: str, config: RunConfig) -> Session:
    try:
        session: Session = backend.load(
            Path(path), threads=config.intra_op_threads, optimization=config.graph_optimization
        )
        return session
    except BackendUnavailable:
        raise
    except Exception as error:
        raise _failure("load_failed", error) from error


def _drive(
    session: Session,
    names: list[str],
    payloads: list[list[bytes]],
    *,
    count: int,
    clients: int,
    progress: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Closed-loop load: each client sends its next request as soon as the last one returns."""
    start_ns = np.zeros(count, dtype=np.int64)
    infer_ns = np.zeros(count, dtype=np.int64)
    e2e_ns = np.zeros(count, dtype=np.int64)
    client_of = np.zeros(count, dtype=np.int64)
    ok = np.zeros(count, dtype=bool)
    errors: list[str] = []
    ticket = itertools.count()
    barrier = threading.Barrier(clients + 1)
    clock = time.perf_counter_ns

    def client(ident: int) -> None:
        barrier.wait()
        while (i := next(ticket)) < count:
            payload = payloads[i % len(payloads)]
            t0 = clock()
            t1 = t2 = t0
            try:
                feeds = dict(zip(names, _decode(payload), strict=True))
                t1 = clock()
                outputs = session.run(feeds)
                t2 = clock()
                _encode(outputs)
                ok[i] = True
            except Exception as error:
                message = _describe(error)
                if len(errors) < 5 and message not in errors:
                    errors.append(message)
            t3 = clock()
            start_ns[i] = t0
            infer_ns[i] = t2 - t1
            e2e_ns[i] = t3 - t0
            client_of[i] = ident

    threads = [threading.Thread(target=client, args=(n,), daemon=True) for n in range(clients)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        while thread.is_alive():
            thread.join(PROGRESS_INTERVAL)
            if progress and thread.is_alive():
                progress(int(np.count_nonzero(start_ns)))

    begin = int(np.min(start_ns))
    return {
        "wall_ns": int(np.max(start_ns + e2e_ns)) - begin,
        "start_ns": start_ns - begin,
        "infer_ns": infer_ns,
        "e2e_ns": e2e_ns,
        "client": client_of,
        "ok": ok,
        "errors": errors,
    }


def _encode(arrays: list[np.ndarray[Any, Any]]) -> list[bytes]:
    encoded = []
    for array in arrays:
        buffer = io.BytesIO()
        np.save(buffer, array.astype(str) if array.dtype == object else array, allow_pickle=False)
        encoded.append(buffer.getvalue())
    return encoded


def _decode(payload: list[bytes]) -> list[np.ndarray[Any, Any]]:
    return [np.load(io.BytesIO(item), allow_pickle=False) for item in payload]


def check_model(task: dict[str, Any], emit: Emit) -> dict[str, Any]:
    """Run one inference to prove that this model works on this backend."""
    config = RunConfig.model_validate(task["config"])
    specs = [TensorSpec.model_validate(s) for s in task["inputs"]]
    backend = get_backend(config.backend)
    backend.prepare()
    session = _load(backend, task["path"], config)
    feeds = make_pool(specs, config)[0]
    try:
        outputs = session.run(feeds)
    except Exception as error:
        raise _failure("inference_failed", error) from error
    return {"placement": session.placement(), "output_shapes": [list(o.shape) for o in outputs]}


def probe_backend(task: dict[str, Any], emit: Emit) -> dict[str, Any]:
    backend = get_backend(task["backend"])
    try:
        backend.probe()
    except BackendUnavailable as error:
        return {"available": False, "reason": str(error)}
    except Exception as error:
        return {"available": False, "reason": _describe(error)}
    return {"available": True, "reason": ""}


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
    "round": run_round,
    "check": check_model,
    "probe": probe_backend,
    "runtime": describe_runtime,
    "inspect": inspect,
}


def _failure(code: str, error: Exception) -> EdgeGaugeError:
    text = _describe(error)
    if any(hint in text.lower() for hint in ("allocate memory", "bad_alloc", "bad allocation")):
        return EdgeGaugeError(
            "memory_limit",
            "The model asked for more memory than it can have. Try a smaller batch size or smaller "
            "dimensions. EDGEGAUGE_MAX_MEMORY_MB raises the limit for the CPU.",
        )
    return EdgeGaugeError(code, text)


def _describe(error: BaseException) -> str:
    text = " ".join(str(error).split())
    return text[:500] or type(error).__name__


def _limit_memory(limit_mb: int | None) -> None:
    """Hard stop below the supervisor's own check. Linux only; CUDA reserves too much for it."""
    if sys.platform != "linux":
        return
    import resource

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

    emit({"event": "started", "pid": os.getpid()})
    task = json.loads(sys.stdin.readline())
    threading.Thread(target=_exit_with_parent, args=(sys.stdin,), daemon=True).start()
    _limit_memory(task.get("limit_mb"))
    try:
        emit({"event": "result", "result": TASKS[task["task"]](task, emit)})
    except EdgeGaugeError as error:
        emit({"event": "error", **error.to_dict()})
    except BackendUnavailable as error:
        emit({"event": "error", "code": "backend_unavailable", "message": str(error)})
    except MemoryError:
        emit({"event": "error", "code": "memory_limit", "message": "The model ran out of memory."})
    except Exception as error:
        emit({"event": "error", "code": "worker_error", "message": _describe(error)})
    channel.flush()
    # Skip interpreter shutdown: GPU libraries sometimes crash there after a good result.
    os._exit(0)


if __name__ == "__main__":
    main()
