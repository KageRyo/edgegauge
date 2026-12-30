# EdgeGauge on a Jetson

Tested on one board: a **Jetson Nano 2 GB** with JetPack 4.6.1 (L4T 32.7.1, Ubuntu 18.04, CUDA 10.2, TensorRT 8.2.1). Newer boards and JetPack versions have not been tried.

No system package is installed or changed, and `sudo` is not needed. uv keeps its Python and downloaded packages in your home folder.

## What works on this board

| | 32-bit | 16-bit | 8-bit |
|---|---|---|---|
| CPU, ONNX Runtime | yes | no: the CPU has no 16-bit arithmetic | yes |
| TensorRT | yes | yes, TensorRT keeps some layers in 32 bits | no: "requires hardware with Int8 support" |
| CUDA, ONNX Runtime | [outside EdgeGauge](#cuda) | [outside EdgeGauge](#cuda) | [outside EdgeGauge](#cuda) |

The results are in [results.md](results.md#jetson-nano-2-gb).

### 16-bit models

TensorRT 8.2.1 accepts a model with 16-bit weights and calculates wrong results with it. For MobileNetV2 the cosine similarity with the outputs of the CPU was 0.25 instead of 1. EdgeGauge therefore gives TensorRT before version 10 the same weights in 32 bits and allows it to use 16-bit kernels. The results are then right. Each run [checks that](methodology.md#are-the-results-right).

## Install

**1. On a PC with Docker**, build the Python bindings of TensorRT. JetPack has them only for its own Python 3.6, and EdgeGauge needs 3.11. The [recipe](../scripts/jetson/Dockerfile) compiles NVIDIA's sources of version 8.2.1. One of the files needs 1 GB of memory to compile, which is why this does not happen on the board.

```console
$ docker build --output dist scripts/jetson
$ scp -r dist BOARD:edgegauge-dist
```

**2. On the Jetson**, install [uv](https://docs.astral.sh/uv/), then:

```console
$ git clone https://github.com/KageRyo/edgegauge && cd edgegauge
$ uv venv --python 3.11
$ uv pip install "onnxruntime==1.28.0" -e .
$ uv pip install ~/edgegauge-dist/tensorrt-8.2.1-*.whl
$ export EDGEGAUGE_CHECK_TIMEOUT_SECONDS=600
$ .venv/bin/edgegauge env
```

`uv sync` does not work here. The lock file holds a newer ONNX Runtime, and 1.28 is the last version that runs with the C library of Ubuntu 18.04.

**3. Measure.** Make the 16-bit and 8-bit models on the PC and copy them, so that both machines measure the same files.

```console
$ .venv/bin/python examples/fetch_models.py
$ .venv/bin/python examples/benchmark.py results/my-jetson
```

To look at the results on another computer, start `edgegauge serve` on the board and forward the port: `ssh -L 8765:127.0.0.1:8765 BOARD`. The server does not have to listen on the network for that.

## If the board also does other work

- Start measurements with `nice -n 5`. Without competition this changes nothing, and other services go first.
- Building an engine takes 1.2 GB for MobileNetV2, so pages of idle programs move to swap. If memory runs out completely, the kernel stops the worker of EdgeGauge first, because it volunteers for that.
- EdgeGauge does not change the power mode or the clocks. It records the mode, and the temperatures and GPU clock while measuring.

## What the board cannot tell

- **Power.** The 2 GB model has no power sensor. The value stays empty.
- **GPU memory.** CPU and GPU share one memory. What a model takes through CUDA is only partly visible in the memory of the process.

## CUDA

EdgeGauge needs ONNX Runtime 1.24 or newer. For JetPack 4.6 there is no such build with CUDA, only older ones for Python 3.6. To have a number for comparison, [`ort_cuda.py`](../scripts/jetson/ort_cuda.py) repeats the procedure of EdgeGauge with one of those: the same input data, a new process per round, warm-up, then single calls. It prints the digest of the input data, which must match the one EdgeGauge shows.

The [results](results.md#cuda-for-comparison) come from ONNX Runtime 1.10.0, the wheel in the image `dustynv/onnxruntime:r32.7.1`, with NumPy 1.19.4, both unpacked into a folder of their own.

```console
$ PYTHONPATH=site python3 scripts/jetson/ort_cuda.py data/models/mobilenetv2-12.onnx --iterations 500
```
