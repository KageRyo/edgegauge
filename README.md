# EdgeGauge

Is the new version of your model faster on *your* device, and by how much?

EdgeGauge registers ONNX models, measures them under repeatable settings, and compares versions, runtimes, or batch sizes. It runs on your own machine, from a PC with a graphics card down to a Jetson Nano, with a web interface, an HTTP API and a command line that can fail a CI job when a model gets slower.

[中文說明](README.zh-TW.md)

![Comparison of a 32-bit and an 8-bit model, with the verdict, all metrics and the values of each round](docs/images/compare.png)

## Why another benchmark tool

There are good tools for parts of this:

| Tool | Good at | What is left to you |
|---|---|---|
| [`onnxruntime_perf_test`](https://github.com/microsoft/onnxruntime/tree/main/onnxruntime/test/perftest) | Timing one model in ONNX Runtime | Keeping results, comparing them, deciding whether a change is real |
| [MLPerf Inference](https://github.com/mlcommons/inference) | Official, audited results with fixed tasks and scenarios | Quick checks of your own model during development |
| [Triton Perf Analyzer](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/docs/cli.html) | Load tests of a model server | Models that run inside an application, without a server |
| [Bencher](https://github.com/bencherdev/bencher) | Tracking any benchmark over time | Everything specific to models: inputs, devices, warm-up |

EdgeGauge covers the step in between. It uses ONNX Runtime and TensorRT for inference and adds a model registry, repeatable runs, stored samples and a verdict you can question.

## Quick start

You need [uv](https://docs.astral.sh/uv/). It also installs Python if necessary.

```console
$ git clone https://github.com/KageRyo/edgegauge && cd edgegauge
$ uv sync --extra cpu            # NVIDIA GPU: --extra gpu, and --extra tensorrt on Linux (4 GB)
$ uv run --no-sync python examples/fetch_models.py
$ uv run --no-sync edgegauge serve
```

Open <http://127.0.0.1:8765>, add `data/models/mobilenetv2-12.onnx`, and start a benchmark.

`fetch_models.py` downloads three public models (Apache-2.0, 17 MB) and checks their SHA-256. Without internet access, `examples/make_models.py` creates two small ones.

**On a Jetson:** see [EdgeGauge on a Jetson](docs/jetson.md).

**With Docker:**

```console
$ docker compose up --build                                          # CPU
$ docker compose -f compose.yaml -f compose.gpu.yaml up --build      # NVIDIA GPU
```

**Without the web interface:**

```console
$ uv run --no-sync edgegauge gate data/models/mobilenetv2-12.onnx data/models/mobilenetv2-12-int8.onnx
```

## What it does

- **Checks models before use.** Name, version, SHA-256, inputs and outputs, and one real inference on every backend. Damaged files, custom operators and links to other files are refused.
- **Separates the times that matter:** building the TensorRT engine, loading, first inference, inference, and end to end. With p50, p95, p99, throughput, error rate, CPU, memory and GPU use, and temperature, clock and power where the hardware reports them.
- **Shows where a model really runs.** ONNX Runtime can report a CUDA session while most operators run on the CPU, or fall back to the CPU without an error. EdgeGauge shows the first, operator by operator, and refuses the second.
- **Checks that a GPU calculates correctly.** Before every measurement on a GPU, one result is compared with the CPU, and the run warns if they have little in common.
- **Judges changes carefully.** A regression has to pass your limit *and* show in every round. If the rounds disagree, the answer is "not clear yet". If the work or the machine was different, there is no verdict.
- **Repeats results.** Settings, environment, input digest and every sample are stored and can be exported. `edgegauge reproduce` repeats an exported run on another machine.
- **Stays in control.** Each round is a separate process with limits for time and memory. Runs wait in a queue, can be cancelled, and survive a restart.

![A run on a Jetson Nano: latency table, engine build, loading, first inference, resources, and the distribution of all samples](docs/images/run.png)

## Results

MobileNetV2, one image per inference, median of 5 rounds with 500 inferences each. Both machines ran the same files with the same input data.

**Desktop PC:** Intel Core i7-12700KF, NVIDIA RTX 3090, ONNX Runtime 1.32, TensorRT 11.5

| Weights | CPU | CUDA | TensorRT |
|---|---:|---:|---:|
| 32-bit | 2.05 ms | 1.30 ms | 0.62 ms |
| 16-bit | | 1.24 ms | 0.62 ms |
| 8-bit, QOperator format | 1.17 ms | 1.58 ms, 65 of 68 nodes on the CPU | refused |
| 8-bit, QDQ format | 5.15 ms | 3.60 ms | 0.60 ms |

**Jetson Nano 2 GB:** 4 Cortex-A57 cores, Maxwell GPU, JetPack 4.6.1, power mode MAXN, ONNX Runtime 1.28, TensorRT 8.2

| Weights | CPU | CUDA ¹ | TensorRT |
|---|---:|---:|---:|
| 32-bit | 42.9 ms | 24.6 ms | 14.2 ms |
| 16-bit | | 22.6 ms | 14.0 ms |
| 8-bit, QOperator format | 20.9 ms | 40.7 ms, mostly on the CPU | refused |
| 8-bit, QDQ format | 43.3 ms | 356 ms | no 8-bit support in this GPU |

¹ Measured [with a separate script](docs/jetson.md#cuda) and ONNX Runtime 1.10, because newer versions have no CUDA build for this board.

- **TensorRT is the fastest choice on both machines, but it starts slowly.** Building the engine takes 28 s on the PC and 74 s on the Jetson. There, opening the engine and the first inference take another 18 s.
- **An 8-bit model "on CUDA" can be slower than on the CPU.** In the QOperator format, 65 of its 68 nodes have no GPU version and stay on the CPU. EdgeGauge shows this before you measure:

![Page of the 8-bit model: 65 of 68 nodes stay on the CPU when CUDA is selected](docs/images/model.png)

- **Fast can be wrong.** TensorRT 8.2 accepted the 16-bit model on the Jetson and returned wrong results at full speed. EdgeGauge now works around that, and compares one result with the CPU before every measurement on a GPU.

[All results](docs/results.md) have p95, p99, throughput, load times, memory, temperature and power, and cover batch sizes, several clients, a container with two CPUs, repeatability, and a check against plain calls to ONNX Runtime.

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
