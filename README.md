# EdgeGauge

[![CI](https://github.com/KageRyo/edgegauge/actions/workflows/ci.yml/badge.svg)](https://github.com/KageRyo/edgegauge/actions/workflows/ci.yml)

Is the new version of your model faster on *your* device, and by how much?

EdgeGauge measures ONNX models on your own hardware, keeps every result, and tells you whether a change made them slower. You can compare model versions, runtimes (ONNX Runtime on CPU and CUDA, TensorRT) and batch sizes, in a web interface, on the command line, or as a check in CI. It runs on Linux and Windows, from a PC with a graphics card down to a Jetson Nano.

[中文說明](README.zh-TW.md)

![Comparison of a 32-bit and an 8-bit model, with the verdict, all metrics and the values of each round](docs/images/compare.png)

## Quick start

You need [uv](https://docs.astral.sh/uv/). It also installs Python if necessary.

```console
$ git clone https://github.com/KageRyo/edgegauge && cd edgegauge
$ uv sync --extra cpu
$ uv run --no-sync python examples/fetch_models.py
```

The last line downloads three public models (Apache-2.0, 17 MB) and checks their SHA-256. Without internet access, `examples/make_models.py` creates two small ones.

| Hardware | Install |
|---|---|
| CPU | `uv sync --extra cpu` |
| NVIDIA GPU | `uv sync --extra gpu` |
| NVIDIA GPU with TensorRT, Linux only | `uv sync --extra gpu --extra tensorrt` (4 GB more) |
| Jetson Nano, JetPack 4.6 | [EdgeGauge on a Jetson](docs/jetson.md) |

### Web interface

```console
$ uv run --no-sync edgegauge serve
```

Open <http://127.0.0.1:8765>, add `data/models/mobilenetv2-12.onnx`, choose a backend and start a benchmark. Do the same with `mobilenetv2-12-int8.onnx`, then select both runs on the Runs page to compare them.

With Docker instead:

```console
$ docker compose up --build                                          # CPU
$ docker compose -f compose.yaml -f compose.gpu.yaml up --build      # NVIDIA GPU
```

### Command line

```console
$ uv run --no-sync edgegauge models add data/models/mobilenetv2-12.onnx --name mobilenetv2 --version fp32
$ uv run --no-sync edgegauge models add data/models/mobilenetv2-12-int8.onnx --name mobilenetv2 --version int8
$ uv run --no-sync edgegauge run mobilenetv2:fp32
$ uv run --no-sync edgegauge run mobilenetv2:int8
$ uv run --no-sync edgegauge runs list
$ uv run --no-sync edgegauge compare BASELINE_RUN CANDIDATE_RUN
```

It uses the same data as the web interface. [All commands](docs/usage.md)

## Fail a CI job when a model gets slower

`gate` measures two model files alternately on the same machine and ends with exit code 1 if the second one is slower than the limits allow. Nothing has to be stored between jobs.

```console
$ uvx --from "edgegauge[cpu] @ git+https://github.com/KageRyo/edgegauge@v0.1.0" \
    edgegauge gate released.onnx candidate.onnx
```

With the 8-bit MobileNetV2 as the released model and the 32-bit one as the candidate, it prints:

```text
┏━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━┓
┃ Metric               ┃ Baseline ┃ Candidate ┃  Change ┃ Limit ┃ Result     ┃
┡━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━┩
│ Inference p50 (ms)   │     1.20 │      2.14 │  +78.7% │   10% │ regression │
│ Inference p95 (ms)   │     1.64 │      2.93 │  +78.3% │   20% │ regression │
│ Inference p99 (ms)   │     2.42 │      3.65 │  +51.0% │       │            │
│ End-to-end p50 (ms)  │     1.40 │      2.41 │  +72.8% │       │            │
│ Throughput (items/s) │   794.58 │    446.86 │  -43.8% │   10% │ regression │
│ Model load (ms)      │    24.22 │     90.80 │ +274.8% │       │            │
│ Peak memory (MB)     │   103.37 │    126.52 │  +22.4% │       │            │
└──────────────────────┴──────────┴───────────┴─────────┴───────┴────────────┘
Regression: slower than the limits allow.
```

[Limits, exit codes and a GitHub Actions example](docs/usage.md#gate-a-model-in-ci)

## What it does

- **Checks models before use.** Name, version, SHA-256, inputs and outputs, and one real inference on every backend. Damaged files, custom operators and links to other files are refused.
- **Separates the times that matter:** building the TensorRT engine, loading, first inference, inference, and end to end. With p50, p95, p99, throughput, error rate, CPU, memory and GPU use, and temperature, clock and power where the hardware reports them.
- **Shows where a model really runs.** ONNX Runtime can report a CUDA session while most operators run on the CPU, or fall back to the CPU without an error. EdgeGauge shows the first, operator by operator, and refuses the second.
- **Checks that a GPU calculates correctly.** Before every measurement on a GPU, one result is compared with the CPU, and the run warns if they have little in common.
- **Judges changes carefully.** A regression has to pass your limit *and* show in every round. If the rounds disagree, the answer is "not clear yet". If the work or the machine was different, there is no verdict.
- **Repeats results.** Settings, environment, input digest and every sample are stored and can be exported. `edgegauge reproduce` repeats an exported run on another machine.
- **Stays in control.** Each round is a separate process with limits for time and memory. Runs wait in a queue, can be cancelled, and survive a restart.

![A run on a Jetson Nano: latency table, engine build, loading, first inference, resources, and the distribution of all samples](docs/images/run.png)

## How it works

```mermaid
flowchart LR
    web["Web interface<br/>and HTTP API"] --> service["Service<br/>checks, queue, verdict"]
    cli["Command line"] --> service
    service --> db[("SQLite<br/>models, runs, samples")]
    service --> worker["Worker process<br/>new for every round"]
    worker --> ort["ONNX Runtime<br/>CPU, CUDA"]
    worker --> trt["TensorRT"]
```

The server and the command line share one service and one database. Only worker processes load a model, one benchmark at a time, so a model that crashes or takes too much memory ends its own run and nothing else. Each round measures loading, the first inference, warm-up, inference, and end to end including encoding and decoding. With TensorRT, the engine is built once before the first round and timed on its own.

[Architecture and design decisions](docs/architecture.md), [how EdgeGauge measures](docs/methodology.md)

## Results

MobileNetV2, one image per inference. The numbers are the median time of an inference (p50), without building or loading. Both machines ran the same files with the same input data, 5 rounds of 500 inferences.

**Desktop PC:** Intel Core i7-12700KF, NVIDIA RTX 3090, ONNX Runtime 1.32, TensorRT 11.5

| Weights | CPU | CUDA | TensorRT |
|---|---:|---:|---:|
| 32-bit | 2.05 ms | 1.30 ms | 0.62 ms |
| 16-bit | | 1.24 ms | 0.62 ms |
| 8-bit, QOperator format | 1.17 ms | 1.58 ms, 65 of 68 nodes on the CPU | refused |
| 8-bit, QDQ format | 5.15 ms | 3.60 ms | 0.60 ms |

**Jetson Nano 2 GB:** 4 Cortex-A57 cores, Maxwell GPU, JetPack 4.6.1, power mode MAXN, ONNX Runtime 1.28, TensorRT 8.2

| Weights | CPU | TensorRT | CUDA, separate script ¹ |
|---|---:|---:|---:|
| 32-bit | 42.9 ms | 14.2 ms | 24.6 ms |
| 16-bit | | 14.0 ms | 22.6 ms |
| 8-bit, QOperator format | 20.9 ms | refused | 40.7 ms, 71 of 76 nodes on the CPU |
| 8-bit, QDQ format | 43.3 ms | no 8-bit support in this GPU | 356 ms |

¹ Not a backend of EdgeGauge on this board, because current versions of ONNX Runtime have no CUDA build for it. [`ort_cuda.py`](scripts/jetson/ort_cuda.py) repeats the same procedure with ONNX Runtime 1.10 (100 inferences per round for the QDQ model).

**Until the first answer**, a program also has to wait for these steps. The 32-bit model:

| Machine | Backend | Build the engine, once | Load | First inference | Every further inference |
|---|---|---:|---:|---:|---:|
| Desktop PC | CPU | | 50 ms | 4.1 ms | 2.05 ms |
| Desktop PC | CUDA | | 293 ms | 255 ms | 1.30 ms |
| Desktop PC | TensorRT | 27.6 s | 135 ms | 2.1 ms | 0.62 ms |
| Jetson Nano | CPU | | 95 ms | 56 ms | 42.9 ms |
| Jetson Nano | TensorRT | 74.3 s | 10.6 s | 7.6 s | 14.2 ms |

- **An 8-bit model "on CUDA" can be slower than on the CPU.** ONNX Runtime has no CUDA version of the operators in the QOperator format, so most of the model stays on the CPU. EdgeGauge shows this before you measure:

![Page of the 8-bit model: 65 of 68 nodes stay on the CPU when CUDA is selected](docs/images/model.png)

- **Fast can be wrong.** TensorRT 8.2 accepted the 16-bit model on the Jetson and returned wrong results at full speed. EdgeGauge now works around that, and compares one result with the CPU before every measurement on a GPU.

[All results](docs/results.md) add p95, p99, throughput, memory, temperature and power, batch sizes, several clients, and repeatability. The [raw data](results) has every sample.

## Compared with other tools

These tools each cover a part of this:

| Tool | Good at | What is left to you |
|---|---|---|
| [`onnxruntime_perf_test`](https://github.com/microsoft/onnxruntime/tree/main/onnxruntime/test/perftest) | Timing one model in ONNX Runtime | Keeping results, comparing them, deciding whether a change is real |
| [MLPerf Inference](https://github.com/mlcommons/inference) | Official, audited results with fixed tasks and scenarios | Quick checks of your own model during development |
| [Triton Perf Analyzer](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/docs/cli.html) | Load tests of a model server | Models that run inside an application, without a server |
| [Bencher](https://github.com/bencherdev/bencher) | Tracking any benchmark over time | Everything specific to models: inputs, devices, warm-up |

EdgeGauge leaves inference to ONNX Runtime and TensorRT and adds a model registry, repeatable runs, stored samples and a verdict you can question.

## Documentation

- [Command line, CI and API](docs/usage.md)
- [How EdgeGauge measures](docs/methodology.md), and when it calls something a regression
- [Architecture](docs/architecture.md), design decisions, security, and how to add a backend
- [EdgeGauge on a Jetson](docs/jetson.md)
- [Full benchmark results](docs/results.md), with [raw data](results) and the script to repeat them

## Limits

- Measures speed and memory, **not accuracy**.
- Backends: ONNX Runtime on CPU and CUDA, and TensorRT. OpenVINO and others are [not built yet](docs/architecture.md#add-a-backend).
- TensorRT needs outputs of a fixed size, and the containers do not include it.
- Input data is random. Upload of your own samples is not supported.
- Models must be one file with tensor inputs. External weights, text inputs, sequences and maps are refused.
- One user, one machine, no login. Do not open it to a network.
- GPU load and memory cover the whole device.

Tested on WSL2 with Python 3.11 and 3.13, on Windows 11 without WSL (CPU), in both containers, and on a Jetson Nano 2 GB with JetPack 4.6.1. TensorRT was tested in versions 8.2.1, 10.16 and 11.5. Newer Jetson boards have not been tried.

## Development

```console
$ uv sync --extra cpu --group browser
$ uv run --no-sync playwright install chromium-headless-shell
$ uv run --no-sync pytest                       # all tests
$ uv run --no-sync pytest --ignore tests/browser
$ uv run --no-sync ruff check . && uv run --no-sync mypy
```

After a change to the API, run `uv run --no-sync python scripts/write_openapi.py`.

## License

[MIT](LICENSE). Included files keep their own licenses: [Preact and htm](src/edgegauge/web/vendor/htm-preact.LICENSE), [B612 font](src/edgegauge/web/vendor/b612.LICENSE).
