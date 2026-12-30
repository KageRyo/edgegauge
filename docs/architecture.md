# Architecture

EdgeGauge is one Python package with a web server, a command line and a worker. There is no message broker, no separate database server and no front-end build.

```mermaid
flowchart LR
    browser["Browser<br/>Preact, no build step"] -->|HTTP on 127.0.0.1| api["api.py<br/>FastAPI"]
    cli["cli.py<br/>commands, CI gate"] --> service
    api --> service["service.py<br/>register, submit, execute, compare"]
    service --> store[("SQLite<br/>models, runs, samples, queue")]
    service --> files[("Model files<br/>named by SHA-256")]
    service --> supervisor["supervisor.py<br/>limits, cancel, CPU / memory / GPU sampling"]
    supervisor -->|"one new process per round<br/>JSON over pipes"| worker["worker.py<br/>loads the model, measures"]
    worker --> backends["backends/<br/>ONNX Runtime CPU and CUDA, TensorRT"]
```

| Module | Responsibility |
|---|---|
| `api.py`, `security.py` | HTTP routes, and the checks that keep other websites and oversized requests out |
| `cli.py` | The same functions without a server, plus `gate` and `reproduce` |
| `service.py` | The use cases. Everything the API and the CLI share |
| `store.py` | SQLite tables and every change of a run's state |
| `supervisor.py`, `gpu.py` | Starts workers, enforces limits, samples resources from outside. Reads graphics cards through NVML and a Jetson through its drivers |
| `worker.py` | Runs in a child process: inspects files, checks models, builds engines, measures |
| `inspect_model.py` | Static checks of an untrusted file before a runtime sees it |
| `inputs.py`, `stats.py`, `compare.py` | Pure functions: input data, statistics, verdicts |
| `backends/` | The interface to an inference runtime, and its implementations for ONNX Runtime and TensorRT |
| `web/` | Static files. Preact and the B612 font are included, nothing is loaded from the internet |

The server process never imports ONNX Runtime or TensorRT. Only workers do.

## Data model

| Table | Content |
|---|---|
| `models` | Name and version (unique together), SHA-256, size, inputs, outputs, operators, chosen dimensions, result of the check on each backend |
| `runs` | Status, complete settings, environment, digest of the input data, summary, resource timeline, error, link to the run it repeats |
| `samples` | One row per measured call: stage (inference or end to end), round, sequence number, client, start, duration, success |

Models with the same content share one file. Settings and summaries are stored as JSON, because they are read and written as a whole.

## Life of a run

```mermaid
stateDiagram-v2
    [*] --> queued: submit
    queued --> cancelled: cancel
    queued --> running: claim (one process wins)
    running --> running: build the engine (TensorRT), compare with the CPU (GPU)
    running --> completed: all rounds measured
    running --> failed: error, limit, crash, shutdown
    running --> cancelled: cancel, worker is killed
    completed --> [*]
    failed --> [*]
    cancelled --> [*]
```

- **The database is the queue.** A run is claimed with one `UPDATE … WHERE status = 'queued'`, so the server and a command line can work on the same data directory and each run is executed once.
- **One benchmark at a time.** A lock file per user account covers all data directories. Checking a new model and looking for backends take the same lock, because both would disturb a measurement.
- **Restarts are safe.** Whoever holds the lock knows that nothing else is running, so a run still marked as running belongs to a dead process and is closed as `interrupted`. Waiting runs stay in the queue.
- **No duplicates.** Submitting settings that are already waiting or running returns the existing run (409). Measuring again after it has finished is allowed.
- **No partial results.** A cancelled or failed run keeps its reason and no numbers.

## Decisions

**Why ONNX Runtime.** It runs the same file on x86, ARM and NVIDIA GPUs, on Linux and Windows, and ships as a Python package. That makes "same model, other device" a change of one setting. EdgeGauge does not implement inference. It adds what the runtime leaves out: a registry, repeatable settings, stored samples and a verdict.

**Why a new process per round.** Threads would be simpler, but a process gives three things at once. A model that crashes, hangs or eats memory cannot take the server down. Cancel works at any moment, also inside a native call. And every round starts equally cold: in our tests the first CUDA session in a process took 671 ms to load and the next one 44 ms, so rounds in one process would not measure the same thing. The price is about half a second of start-up per round.

**Why the supervisor samples resources.** A sampling thread inside the worker would compete for Python's global lock with the code being measured. The supervisor reads CPU time, memory and NVML from outside.

**Why a backend is probed.** ONNX Runtime lists CUDA as available whenever the package was built with it. Without a usable GPU it prints a message and continues on the CPU. EdgeGauge creates a session, checks which provider is really active, and runs one inference. Every run also stores which operators ended up on which device, and says so when most of them were on the CPU. A "CUDA" session can do that without an error.

**Why a run on a GPU is compared with the CPU first.** The first measurements on the Jetson looked fine until the outputs were compared: TensorRT 8.2 had calculated wrong results with 16-bit weights. A benchmark that only takes the time cannot notice this. The comparison runs in processes of its own before the first round, so it does not touch the numbers, and a model that is too large for the CPU can still be measured on the GPU.

**Why TensorRT is a backend of its own.** ONNX Runtime has a TensorRT provider, but it hands operators that TensorRT does not support to CUDA or the CPU, and it compiles inside the load step. Called directly, TensorRT either runs the whole model on the GPU or fails with a reason, and compiling can be timed alone. The engine is built once per run for the exact input shape, every round loads the same file, and it is deleted with the run. It is not kept for later runs: which kernels the compiler picks can change from one build to the next, and a cache would hide that.

**Why precision is not a setting.** Old versions of TensorRT have a switch that allows 16-bit kernels, version 11 has none, and ONNX Runtime never had one. In EdgeGauge the model file decides on every backend, so a 16-bit or an 8-bit model is simply another version of the model, with its own SHA-256.

**Why SQLite.** There is one writer at a time and one machine. A server database would only add a step to the installation.

**Why no front-end framework with a build.** The interface has six pages. Preact with tagged templates is one 13 KB file, and small devices need no Node.js.

## Add a backend

A backend implements [`Backend`](../src/edgegauge/backends/base.py): `prepare`, `version`, `probe`, and `load`, which returns a session with `run` and `placement`. `run` takes and returns NumPy arrays. Then it gets one entry in `BACKENDS` in `backends/__init__.py`. The API, command line, form and comparison pick it up from there.

A runtime that compiles a model first also implements `build`, as [`trt.py`](../src/edgegauge/backends/trt.py) does. EdgeGauge then times that step on its own and gives the result to `load`.

Two rules keep the numbers honest: never fall back to another device silently, and say in `placement` what ran where.

## Security

EdgeGauge is a tool for one person on one machine and has no login. Models are treated as untrusted.

| Risk | Handling |
|---|---|
| A model refers to other files | Every tensor in the file is checked, in any nesting. External data is refused |
| A model needs native code | Only operators built into ONNX Runtime are accepted. No custom operator library is ever loaded |
| A model hangs, crashes or uses too much memory | Separate process with a time limit and a memory limit. On Linux the kernel enforces a second memory limit |
| Oversized upload | Counted while it arrives, not only from the declared length. Any other request may have 1 MB |
| Another website calls the local server | `Origin`, `Sec-Fetch-Site` and `Host` are checked, which also covers DNS rebinding |
| Accidental exposure | Refuses to listen beyond the local machine without an explicit setting, which a `.env` file in the current folder cannot make. Compose publishes on 127.0.0.1 |
| Other accounts on the machine | A new data directory can be read by its owner only |
| The machine runs out of memory | On Linux the worker volunteers to be stopped first, so that other services survive |
| Secrets in the environment | Workers get a short list of variables only |
| Text from a model file | Names with control characters are refused, and messages are cleaned, because terminals and CI systems act on them. The web page shows text as text, under a strict content security policy |
| Private details in exports | Messages do not contain the path of the model file. Host and user names are never recorded |

The container also runs as a normal user with a read-only file system and without capabilities. This limits the damage of a bug in the native code of a runtime. It does not make the parser itself safe, so use the container for files from strangers.
