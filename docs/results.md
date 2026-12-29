# Benchmark results

Measured with EdgeGauge 0.1.0 on 2026-12-30. The numbers describe this machine and these models. Run `examples/demo.py` to get your own.

| | |
|---|---|
| CPU | Intel Core i7-12700KF, 20 threads visible |
| GPU | NVIDIA GeForce RTX 3090, driver 610.88 |
| System | WSL2, Linux 6.18, 31 GB of memory |
| Runtime | ONNX Runtime 1.32.0, Python 3.13, NumPy 2.6 |
| Models | [MobileNetV2-12](https://huggingface.co/onnxmodelzoo/mobilenetv2-12), its [8-bit version](https://huggingface.co/onnxmodelzoo/mobilenetv2-12-int8) and [MNIST-12](https://huggingface.co/onnxmodelzoo/mnist-12), all Apache-2.0 |
| Settings | 5 rounds, 50 warm-up inferences, seed 42, default threads unless noted |

## Version and device

MobileNetV2, one image per inference, 500 iterations per round.

| Weights | Backend | p50 ms | p95 ms | p99 ms | End to end p50 ms | Items/s | Load ms | First inference ms | Peak memory MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32-bit | CPU | 1.98 | 2.72 | 3.80 | 2.22 | 479 | 28.4 | 3.46 | 127 |
| 8-bit | CPU | 1.16 | 1.66 | 2.42 | 1.33 | 809 | 16.1 | 4.08 | 104 |
| 32-bit | CUDA | 1.27 | 1.76 | 2.50 | 1.42 | 731 | 285 | 279 | 965 |
| 8-bit | CUDA | 1.54 | 2.07 | 2.89 | 1.74 | 618 | 268 | 6.11 | 517 |

- On the CPU the 8-bit model needs 41% less time per image than the 32-bit model.
- **The 8-bit model is slower with CUDA than without.** ONNX Runtime places 65 of its 68 operators on the CPU anyway, and the copies come on top. The model page shows this split before anything is measured.
- CUDA needs about 10 times as long to load, and its first inference takes 279 ms. A service that starts on demand would feel that more than the time per image.

![Four runs compared](images/compare-four.png)

## Batch size

MobileNetV2 with 32-bit weights, 200 iterations per round.

| Backend | Batch | p50 ms | p95 ms | p99 ms | End to end p50 ms | Items/s | Load ms | First inference ms | Peak memory MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 8 | 16.1 | 19.6 | 22.7 | 17.1 | 484 | 54.7 | 80.1 | 271 |
| CPU | 32 | 82.7 | 95.0 | 101 | 86.6 | 383 | 65.7 | 149 | 772 |
| CUDA | 8 | 2.84 | 3.67 | 5.80 | 3.41 | 2,630 | 292 | 390 | 1,138 |
| CUDA | 32 | 9.38 | 10.3 | 13.9 | 13.6 | 3,353 | 323 | 402 | 1,384 |

Batches do not help this CPU. The GPU handles 4.6 times as many images per second with a batch of 32 as with single images. At that size the runtime is no longer the only cost: end to end reaches 2,255 images per second, because encoding 19 MB of input takes time too.

## A very small model

MNIST, 26 KB, 2,000 iterations per round.

| Backend | p50 ms | p95 ms | p99 ms | End to end p50 ms | Items/s | Load ms | First inference ms | Peak memory MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 0.040 | 0.098 | 0.26 | 0.091 | 14,119 | 3.81 | 0.37 | 81.1 |
| CUDA | 0.16 | 0.25 | 0.40 | 0.28 | 5,743 | 290 | 161 | 800 |

The CPU is about 4 times as fast, since the GPU spends its time on transfers. The CPU rounds differ a lot here (0.026 to 0.048 ms), and EdgeGauge marks the run with a drift note: at this size, waking up threads probably takes as long as the work.

## Clients

MobileNetV2 with 8-bit weights on the CPU, one thread per inference, 400 iterations per round.

| Clients | p50 ms | p95 ms | p99 ms | End to end p50 ms | Items/s | Load ms | First inference ms | Peak memory MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.02 | 3.63 | 4.89 | 3.19 | 318 | 13.0 | 4.38 | 103 |
| 2 | 3.00 | 3.55 | 4.66 | 3.23 | 646 | 12.7 | 4.18 | 107 |
| 4 | 3.11 | 3.86 | 5.11 | 3.62 | 1,236 | 13.4 | 4.38 | 121 |
| 8 | 3.33 | 7.16 | 12.6 | 4.28 | 2,006 | 12.6 | 4.12 | 138 |

Throughput grows almost in step up to 4 clients. With 8 it is still 6.3 times the single client, and p99 rises from 4.89 to 12.6 ms. This processor has 8 fast and 4 slow cores, so some requests probably land on a slow one.

## Two CPUs and 2 GB of memory

The CPU container with `EDGEGAUGE_CONTAINER_CPUS=2` and `EDGEGAUGE_CONTAINER_MEMORY=2g`, 300 iterations per round. This shows the effect of a limit. It is not a stand-in for a real board, whose cores are much slower.

| Weights | Threads | p50 ms | p95 ms | p99 ms | End to end p50 ms | Items/s | Load ms | First inference ms | Peak memory MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32-bit | 2 (chosen by EdgeGauge) | 3.06 | 3.88 | 5.56 | 3.27 | 311 | 27.8 | 4.90 | 127 |
| 8-bit | 2 (chosen by EdgeGauge) | 1.68 | 2.10 | 2.78 | 1.83 | 572 | 13.1 | 2.70 | 102 |
| 32-bit | 10 (one per physical core) | 6.06 | 123 | 202 | 6.39 | 23.9 | 249 | 95.4 | 129 |

The last row shows what happens without the automatic thread count (200 iterations per round): ten threads share two CPUs, the container is throttled, and throughput falls to 8%.

![History of all runs on this page](images/runs.png)

## How repeatable is this?

The first configuration was measured three times within two minutes:

| Run | p50 of each round, ms | p50 ms | p95 ms | Items/s |
|---|---|---:|---:|---:|
| 1 | 1.96, 2.00, 1.98, 1.98, 1.99 | 1.98 | 2.72 | 479 |
| 2 | 2.02, 2.00, 1.98, 2.00, 2.02 | 2.01 | 2.75 | 471 |
| 3 | 1.98, 2.01, 2.00, 2.00, 2.03 | 2.00 | 2.57 | 478 |

Between runs, p50 varied by 1.4%, throughput by 1.7% and p95 by 7.0%. The default limits of 10%, 10% and 20% leave room for that. An earlier comparison of the 32-bit and 8-bit model ran while other programs were busy. It showed a change of 35% with overlapping rounds, and ended as "inconclusive".

## Check against the runtime alone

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
