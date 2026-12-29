# EdgeGauge

Is the new version of your model faster on *your* device, and by how much?

EdgeGauge registers ONNX models, measures them under repeatable settings, and compares versions, CPU and GPU, or batch sizes. It runs on your own machine, with a web interface, an HTTP API and a command line that can fail a CI job when a model gets slower.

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

EdgeGauge covers the step in between. It uses ONNX Runtime for inference and adds a model registry, repeatable runs, stored samples and a verdict you can question.

## Quick start

You need [uv](https://docs.astral.sh/uv/). It also installs Python if necessary.

```console
$ git clone https://github.com/KageRyo/edgegauge && cd edgegauge
$ uv sync --extra cpu            # with an NVIDIA GPU: --extra gpu
$ uv run --no-sync python examples/fetch_models.py
$ uv run --no-sync edgegauge serve
```

Open <http://127.0.0.1:8765>, add `data/models/mobilenetv2-12.onnx`, and start a benchmark.

`fetch_models.py` downloads three public models (Apache-2.0, 17 MB) and checks their SHA-256. Without internet access, `examples/make_models.py` creates two small ones.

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
- **Separates the times that matter:** loading, first inference, inference, and end to end. With p50, p95, p99, throughput, error rate, CPU, memory and GPU use.
- **Shows where a model really runs.** ONNX Runtime can report a CUDA session while most operators run on the CPU, or fall back to the CPU without an error. EdgeGauge shows the first and refuses the second.
- **Judges changes carefully.** A regression has to pass your limit *and* show in every round. If the rounds disagree, the answer is "not clear yet". If the work or the machine was different, there is no verdict.
- **Repeats results.** Settings, environment, input digest and every sample are stored and can be exported. `edgegauge reproduce` repeats an exported run on another machine.
- **Stays in control.** Each round is a separate process with limits for time and memory. Runs wait in a queue, can be cancelled, and survive a restart.

![Result of one run: latency table, resources, and the distribution of all samples](docs/images/run.png)

## Results

MobileNetV2 on an Intel Core i7-12700KF and an NVIDIA RTX 3090, one image per inference:

| Weights | Backend | p50 | p99 | Images/s | Load time | Verdict against the first row |
|---|---|---:|---:|---:|---:|---|
| 32-bit | CPU | 1.98 ms | 3.80 ms | 479 | 28 ms | |
| 8-bit | CPU | 1.16 ms | 2.42 ms | 809 | 16 ms | Faster |
| 32-bit | CUDA | 1.27 ms | 2.50 ms | 731 | 285 ms | Faster |
| 8-bit | CUDA | 1.54 ms | 2.89 ms | 618 | 268 ms | Faster, but slower than on the CPU |

The last row is the kind of result EdgeGauge is for. The 8-bit model "runs on CUDA", yet 65 of its 68 operators have no GPU version and stay on the CPU, so the copies only cost time. The model page shows it before you measure:

![Page of the 8-bit model: 65 of 68 nodes stay on the CPU when CUDA is selected](docs/images/model.png)

In a container limited to two CPUs, the same 32-bit model reaches 311 images/s. With the default thread count of ONNX Runtime it would be 24, because ten threads fight for two CPUs. EdgeGauge adjusts the count and records it.

[All results](docs/results.md) also cover batch sizes, several clients, repeatability, and a check against plain calls to ONNX Runtime.

## Documentation

- [Command line, CI and API](docs/usage.md)
- [How EdgeGauge measures](docs/methodology.md), and when it calls something a regression
- [Architecture](docs/architecture.md), design decisions, security, and how to add TensorRT
- [Full benchmark results](docs/results.md)

## Limits

- Measures speed and memory, **not accuracy**.
- Backends: ONNX Runtime on CPU and CUDA. TensorRT, OpenVINO and others are [not built yet](docs/architecture.md#add-a-backend).
- Input data is random. Upload of your own samples is not supported.
- Models must be one file with tensor inputs. External weights, text inputs, sequences and maps are refused.
- One user, one machine, no login. Do not open it to a network.
- GPU load and memory cover the whole device.

Tested on WSL2 with Python 3.11 and 3.13, on Windows 11 without WSL, in both containers, and on ARM64 under emulation. A physical ARM board such as a Raspberry Pi or Jetson has not been tested yet.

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
