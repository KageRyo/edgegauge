# Benchmark results

Two machines, measured with EdgeGauge 0.1.0 on 2026-12-30. They are kept apart on purpose: numbers from two machines never say that a model got slower.

- [Desktop PC](#desktop-pc) with an Intel Core i7-12700KF and an RTX 3090
- [Jetson Nano 2 GB](#jetson-nano-2-gb)

The folder [`results/`](../results) has the raw data: one JSON file per run, with settings, environment and every single sample. `edgegauge reproduce` repeats any of them. To get the same tables for your machine:

```console
$ uv run --no-sync python examples/fetch_models.py
$ uv run --no-sync python examples/convert_models.py
$ uv run --no-sync python examples/benchmark.py results/my-machine
```

The models are [MobileNetV2-12](https://huggingface.co/onnxmodelzoo/mobilenetv2-12) and its [8-bit version](https://huggingface.co/onnxmodelzoo/mobilenetv2-12-int8) from the ONNX Model Zoo (Apache-2.0), and two files that `convert_models.py` makes from the first: `fp16` with 16-bit weights, and `int8-qdq`, a second 8-bit version for GPUs. The last one is calibrated on random data, so it shows the speed and is useless as a classifier.

## Desktop PC

| | |
|---|---|
| CPU | Intel Core i7-12700KF, 20 threads visible |
| GPU | NVIDIA GeForce RTX 3090, driver 610.88 |
| System | WSL2, Linux 6.18, 31 GB of memory |
| Runtime | ONNX Runtime 1.32.0, TensorRT 11.5.0, Python 3.13, NumPy 2.6 |
| Settings | 5 rounds, 50 warm-up inferences, seed 42, default threads unless noted |

### Precision and backend

MobileNetV2, one image per inference, 500 iterations per round. [Raw data](../results/rtx-3090)

| Model | Backend | p50 ms | p95 ms | p99 ms | End to end p50 ms | Images/s | Engine build s | Load ms | First inference ms | Peak memory MB | GPU load | GPU power W |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | CPU | 2.05 | 2.54 | 3.41 | 2.33 | 472 |  | 50.2 | 4.11 | 127 |  |  |
| `fp32` | CUDA | 1.30 | 2.33 | 2.73 | 1.43 | 675 |  | 293 | 255 | 966 | 49% | 174 |
| `fp32` | TensorRT | 0.62 | 1.01 | 1.34 | 0.73 | 1,485 | 27.6 | 135 | 2.11 | 537 | 51% | 183 |
| `fp16` | CUDA | 1.24 | 2.12 | 2.62 | 1.37 | 718 |  | 272 | 1,038 | 1,285 | 43% | 164 |
| `fp16` | TensorRT | 0.62 | 0.99 | 1.30 | 0.75 | 1,452 | 22.4 | 126 | 52.3 | 625 | 28% | 170 |
| `int8` | CPU | 1.17 | 1.53 | 2.10 | 1.34 | 816 |  | 18.2 | 2.57 | 103 |  |  |
| `int8` | CUDA | 1.58 | 2.22 | 2.93 | 1.77 | 599 |  | 278 | 5.43 | 519 | 10% | 124 |
| `int8-qdq` | CPU | 5.15 | 6.63 | 8.25 | 5.49 | 187 |  | 78.9 | 8.61 | 124 |  |  |
| `int8-qdq` | CUDA | 3.60 | 4.96 | 6.70 | 3.86 | 265 |  | 337 | 270 | 977 | 50% | 187 |
| `int8-qdq` | TensorRT | 0.60 | 0.99 | 1.28 | 0.71 | 1,518 | 24.7 | 137 | 4.91 | 548 | 34% | 164 |

- TensorRT needs less than half the time of CUDA for the same 32-bit model. The price is an engine build of 28 s, once per run.
- **Lower precision does not help TensorRT here.** All three versions take 0.60 to 0.62 ms, and the GPU is busy for 28 to 51% of the time. The rest is starting the work and copying one image, and that does not get shorter.
- CUDA needs about 6 times as long to load as the CPU, and its first inference takes 255 ms. A service that starts on demand would feel that more than the time per image.
- One of the five CUDA rounds of `fp32` took 1.52 ms, the others 1.25 to 1.30 ms. This PC switches between two speeds, see [the same model twice](#the-same-model-twice).
- The outputs on the GPU agree with those of the CPU to within 0.3% for the 32-bit and 16-bit models. For `int8-qdq` they are 18% off with CUDA and 20% with TensorRT, probably because every backend rounds differently in every layer. [How this is checked](methodology.md#are-the-results-right)

![Three backends compared for the 32-bit model](images/compare-backends.png)

### Why the 8-bit model does not use the GPU

There are two ways to store an 8-bit model, and they behave differently:

| File | Format | Backend | Where it runs | p50 ms |
|---|---|---|---|---:|
| `int8` | QOperator: operators such as `QLinearConv` | CPU | CPU | 1.17 |
| | | CUDA | **65 of 68 nodes on the CPU** | 1.58 |
| | | TensorRT | Refused, zero points must be 0 | |
| `int8-qdq` | QDQ: normal operators between `QuantizeLinear` and `DequantizeLinear` | CPU | CPU | 5.15 |
| | | CUDA | 365 of 418 nodes on the GPU | 3.60 |
| | | TensorRT | All 68 layers on the GPU, 65 of them in 8 bits | 0.60 |

- **QOperator with CUDA:** the CUDA part of ONNX Runtime has no version of `QLinearConv` (52 nodes), `QLinearAdd` (11), `QLinearGlobalAveragePool` (1) and `QLinearMatMul` (1). These 65 nodes stay on the CPU. Only the conversion at the start and the end, and a reshape, reach the GPU, so the copies come on top.
- **QDQ with CUDA:** now the convolutions do run on the GPU, but in 32 bits. ONNX Runtime converts from 8 to 32 bits before each one and back afterwards. That takes more than twice as long as the plain 32-bit model.
- **QDQ with TensorRT:** the pairs of conversions are merged into convolutions that calculate in 8 bits.
- **QDQ on the CPU:** TensorRT wants signed values with a zero point of 0. With those, ONNX Runtime can merge only 37 of the 52 convolutions into 8-bit ones. The same model with unsigned values gets all 52 and takes 1.2 ms. One file does not serve both.

The model page of EdgeGauge shows these counts before anything is measured.

### Batch size

MobileNetV2 with 32-bit weights, 200 iterations per round.

| Backend | Batch | p50 ms | p95 ms | p99 ms | End to end p50 ms | Items/s | Load ms | First inference ms | Peak memory MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 8 | 16.1 | 19.6 | 22.7 | 17.1 | 484 | 54.7 | 80.1 | 271 |
| CPU | 32 | 82.7 | 95.0 | 101 | 86.6 | 383 | 65.7 | 149 | 772 |
| CUDA | 8 | 2.84 | 3.67 | 5.80 | 3.41 | 2,630 | 292 | 390 | 1,138 |
| CUDA | 32 | 9.38 | 10.3 | 13.9 | 13.6 | 3,353 | 323 | 402 | 1,384 |

Batches do not help this CPU. The GPU handles about 5 times as many images per second with a batch of 32 as with single images. At that size the runtime is no longer the only cost: end to end reaches 2,255 images per second, because encoding 19 MB of input takes time too.

### A very small model

MNIST, 26 KB, 2,000 iterations per round.

| Backend | p50 ms | p95 ms | p99 ms | End to end p50 ms | Items/s | Load ms | First inference ms | Peak memory MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 0.040 | 0.098 | 0.26 | 0.091 | 14,119 | 3.81 | 0.37 | 81.1 |
| CUDA | 0.16 | 0.25 | 0.40 | 0.28 | 5,743 | 290 | 161 | 800 |

The CPU is about 4 times as fast, since the GPU spends its time on transfers. The CPU rounds differ a lot here (0.026 to 0.048 ms), and EdgeGauge marks the run with a drift note: at this size, waking up threads probably takes as long as the work.

### Clients

MobileNetV2 with 8-bit weights on the CPU, one thread per inference, 400 iterations per round.

| Clients | p50 ms | p95 ms | p99 ms | End to end p50 ms | Items/s | Load ms | First inference ms | Peak memory MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.02 | 3.63 | 4.89 | 3.19 | 318 | 13.0 | 4.38 | 103 |
| 2 | 3.00 | 3.55 | 4.66 | 3.23 | 646 | 12.7 | 4.18 | 107 |
| 4 | 3.11 | 3.86 | 5.11 | 3.62 | 1,236 | 13.4 | 4.38 | 121 |
| 8 | 3.33 | 7.16 | 12.6 | 4.28 | 2,006 | 12.6 | 4.12 | 138 |

Throughput grows almost in step up to 4 clients. With 8 it is still 6.3 times the single client, and p99 rises from 4.89 to 12.6 ms. This processor has 8 fast and 4 slow cores, so some requests probably land on a slow one.

### Two CPUs and 2 GB of memory

The CPU container with `EDGEGAUGE_CONTAINER_CPUS=2` and `EDGEGAUGE_CONTAINER_MEMORY=2g`, 300 iterations per round. This shows the effect of a limit. It is not a stand-in for a real board, whose cores are much slower.

| Weights | Threads | p50 ms | p95 ms | p99 ms | End to end p50 ms | Items/s | Load ms | First inference ms | Peak memory MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32-bit | 2 (chosen by EdgeGauge) | 3.06 | 3.88 | 5.56 | 3.27 | 311 | 27.8 | 4.90 | 127 |
| 8-bit | 2 (chosen by EdgeGauge) | 1.68 | 2.10 | 2.78 | 1.83 | 572 | 13.1 | 2.70 | 102 |
| 32-bit | 10 (one per physical core) | 6.06 | 123 | 202 | 6.39 | 23.9 | 249 | 95.4 | 129 |

The last row shows what happens without the automatic thread count (200 iterations per round): ten threads share two CPUs, the container is throttled, and throughput falls to 8%.

![History of the runs on the desktop PC](images/runs.png)

### How repeatable is this?

The 32-bit model on the CPU, measured three times within two minutes:

| Run | p50 of each round, ms | p50 ms | p95 ms | Items/s |
|---|---|---:|---:|---:|
| 1 | 1.96, 2.00, 1.98, 1.98, 1.99 | 1.98 | 2.72 | 479 |
| 2 | 2.02, 2.00, 1.98, 2.00, 2.02 | 2.01 | 2.75 | 471 |
| 3 | 1.98, 2.01, 2.00, 2.00, 2.03 | 2.00 | 2.57 | 478 |

Between these runs, p50 varied by 1.4%, throughput by 1.7% and p95 by 7.0%. The default limits of 10%, 10% and 20% leave room for that.

### The same model twice

On the GPU the inferences are shorter and the picture is less steady. The 32-bit model was measured four times on each GPU backend ([raw data](../results/rtx-3090/same-model)):

| Backend | p50 of the four runs, ms | Difference |
|---|---|---:|
| CUDA | 1.27, 1.29, 1.43, 1.46 | 15% |
| TensorRT | 0.60, 0.63, 0.67, 0.67 | 10% |

With CUDA whole rounds take either about 1.25 or about 1.47 ms. The reason was not found. Tying the thread to a single core made no lasting difference, and in WSL2 it is Windows that decides which physical core does the work.

What does EdgeGauge say when a model is compared with itself? The right answers are "no change" or "not clear".

| How | Comparisons | No change | Not clear | Wrong verdict |
|---|---:|---:|---:|---:|
| Separate runs, plain limits | 24 | 8 | 6 | **10** |
| Separate runs, twice the limits | 24 | 8 | 16 | 0 |
| `edgegauge gate`, alternating rounds | 8 | 7 | 1 | 0 |

EdgeGauge therefore asks for twice the limits when runs were measured separately. To decide about a small difference, use `gate`.

Two of the four TensorRT comparisons by `gate` still show 5 and 6% between equal models with rounds that agree. Each side builds its own engine, and two builds are not always equally fast.

### Check against the runtime alone

To see whether EdgeGauge itself distorts the result, a plain loop of threads that only call `session.run` was timed next to it. Small convolutional networks, one thread per inference, 3,000 inferences:

| Input | Layers | Clients | EdgeGauge, items/s | `session.run` alone, items/s | Ratio |
|---|---:|---:|---:|---:|---:|
| 224 px | 1 | 1 | 2,756 | 2,900 | 0.95 |
| 224 px | 1 | 4 | 11,054 | 11,285 | 0.98 |
| 224 px | 1 | 8 | 17,265 | 18,206 | 0.95 |
| 64 px | 6 | 1 | 4,493 | 4,453 | 1.01 |
| 64 px | 6 | 4 | 17,546 | 16,848 | 1.04 |
| 64 px | 6 | 8 | 32,108 | 27,810 | 1.15 |

Both numbers come from single measurements, so differences of 15% in either direction are noise.

## Jetson Nano 2 GB

| | |
|---|---|
| Board | NVIDIA Jetson Nano 2GB Developer Kit: 4 Cortex-A57 cores, Maxwell GPU with 128 cores, 2 GB shared by both |
| System | JetPack 4.6.1 (L4T 32.7.1), Ubuntu 18.04, CUDA 10.2 |
| Power mode | MAXN, clocks left to the system: CPU up to 1.48 GHz, GPU at 922 MHz while measuring |
| Runtime | ONNX Runtime 1.28.0, TensorRT 8.2.1, Python 3.11 |
| Settings | 5 rounds of 500 inferences, 50 warm-up inferences, seed 42, one image per inference |

The board also runs another service, which was idle. The measurements ran with `nice -n 5`. How to set this up: [EdgeGauge on a Jetson](jetson.md). [Raw data](../results/jetson-nano-2gb)

| Model | Backend | p50 ms | p95 ms | p99 ms | End to end p50 ms | Images/s | Engine build s | Load ms | First inference ms | Peak memory MB | CPU °C | GPU °C |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | CPU | 42.9 | 49.8 | 102 | 44.1 | 22.1 |  | 95.2 | 56.4 | 115 | 67.5 |  |
| `fp32` | TensorRT | 14.2 | 14.4 | 14.6 | 15.5 | 70.2 | 74.3 | 10,625 | 7,564 | 1,191 | 66.5 | 64.5 |
| `fp16` | TensorRT | 14.0 | 14.2 | 14.5 | 15.2 | 71.2 | 87.1 | 10,273 | 7,734 | 1,195 | 66.0 | 64.5 |
| `int8` | CPU | 20.9 | 24.3 | 51.7 | 22.2 | 45.2 |  | 92.4 | 27.2 | 97.3 | 73.5 |  |
| `int8-qdq` | CPU | 43.3 | 50.8 | 101 | 44.6 | 22.1 |  | 378 | 49.8 | 123 | 77.0 |  |

- **TensorRT is 3 times as fast as the CPU** for the 32-bit model, and leaves the CPU nearly free (0.3 instead of 3.9 cores).
- **The first answer takes much longer.** Building the engine needs 74 s and 1.2 GB of memory, opening it 11 s, and the first inference another 8 s. An application on this board should build the engine once, keep the file, and warm up before it takes requests.
- **16 bits bring little, and not always the same.** This engine takes 14.0 instead of 14.2 ms. TensorRT 8 chooses for each layer what was fastest while it built the engine, so every build is a little different. Two more engines, measured in shorter runs, had a p50 of 13.2 and 14.3 ms, with 20 and 44 layers in 16 bits. The engine above has 25. In 32 bits three engines took between 14.2 and 14.3 ms. [Raw data](../results/jetson-nano-2gb/new-engines)
- The 16-bit engine is smaller: 8.3 instead of 13.8 MB.
- **8 bits halve the time on the CPU**, from 42.9 to 20.9 ms. The GPU of this board cannot calculate in 8 bits, and TensorRT says so: "Networks with QuantizeLayer/DequantizeLayer layers require hardware with Int8 support".
- The outputs of TensorRT match those of the CPU: identical to six digits in 32 bits, 0.4% off in 16 bits. That was not always so, see [16-bit models](jetson.md#16-bit-models).
- The p50 of the five TensorRT rounds lies between 14.18 and 14.29 ms. On the CPU the slowest 1% take twice as long as the median, probably because four threads share four cores with the rest of the system.
- The highest temperature was 77 °C, and no round got slower towards its end. The system starts to throttle the CPU at 97 °C.
- Power is missing because this board has no sensor for it.

### CUDA, for comparison

EdgeGauge cannot use CUDA on this board, because it needs a newer ONNX Runtime than there is for JetPack 4.6. A [separate script](jetson.md#cuda) repeats the same procedure with ONNX Runtime 1.10.0 and the same input data. [Raw data](../results/jetson-nano-2gb/cuda)

| Model | p50 ms | p95 ms | p99 ms | Images/s | Load ms | First inference ms | Nodes on the GPU | Differs from CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | 24.6 | 25.0 | 26.4 | 40.5 | 7,603 | 12,656 | 101 of 104 | 0.0% |
| `fp16` | 22.6 | 22.9 | 24.3 | 44.1 | 6,835 | 13,961 | 103 of 106 | 0.2% |
| `int8` | 40.7 | 41.6 | 44.1 | 24.5 | 4,355 | 49.1 | 5 of 76 | 0.0% |
| `int8-qdq` | 356 | 365 | 377 | 2.80 | 8,505 | 14,517 | 101 of 357 | 16.8% |

`int8-qdq` ran 100 instead of 500 inferences per round.

- For the 32-bit model TensorRT needs 14.2 ms where CUDA needs 24.6 ms, 42% less.
- The 8-bit models show the same as on the desktop, only more clearly. In the QOperator format 71 of 76 nodes stay on the CPU, and one image takes 40.7 ms. On the CPU alone, with the newer ONNX Runtime, it takes 20.9 ms.
- In the QDQ format the convolutions run on the GPU in 32 bits, but this version of ONNX Runtime has the conversions between 8 and 32 bits on the CPU: 253 nodes. The data goes back and forth all the time, and one image takes 356 ms.
