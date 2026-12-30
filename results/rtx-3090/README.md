# 12th Gen Intel(R) Core(TM) i7-12700KF

Written by `examples/benchmark.py`. Each JSON file next to this one holds the settings, the environment and every sample of one run.

| | |
|---|---|
| CPU | 12th Gen Intel(R) Core(TM) i7-12700KF, 20 threads, 31 GB |
| GPU | NVIDIA GeForce RTX 3090, driver 610.88 |
| System | Linux 6.18.33.2-microsoft-standard-WSL2 (WSL2), x86_64 |
| Runtime | ONNX Runtime 1.32.0, TensorRT 11.5.0.63, Python 3.13.15 |
| Settings | batch 1, 1 client, 5 rounds of 500 inferences, 50 warm-up, seed 42 |
| Measured | 2026-12-30 |

| Model | Backend | p50 ms | p95 ms | p99 ms | Images/s | End to end p50 ms | Engine build s | Load ms | First inference ms | Memory MB | CPU cores | GPU load | Hottest °C | GPU power W | Differs from CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [fp32](fp32-cpu.json) | CPU | 2.05 | 2.54 | 3.41 | 472 | 2.33 |  | 50.2 | 4.11 | 127 | 9.90 |  |  |  |  |
| [fp32](fp32-cuda.json) | CUDA | 1.30 | 2.33 | 2.73 | 675 | 1.43 |  | 293 | 255 | 966 | 0.99 | 49% | 64 | 174 | 0.2% |
| [fp32](fp32-tensorrt.json) | TensorRT | 0.62 | 1.01 | 1.34 | 1,485 | 0.73 | 27.6 | 135 | 2.11 | 537 | 0.99 | 51% | 67 | 183 | 0.2% |
| [fp16](fp16-cuda.json) | CUDA | 1.24 | 2.12 | 2.62 | 718 | 1.37 |  | 272 | 1,038 | 1,285 | 1.00 | 43% | 66 | 164 | 0.1% |
| [fp16](fp16-tensorrt.json) | TensorRT | 0.62 | 0.99 | 1.30 | 1,452 | 0.75 | 22.4 | 126 | 52.3 | 625 | 0.99 | 28% | 65 | 170 | 0.2% |
| [int8](int8-cpu.json) | CPU | 1.17 | 1.53 | 2.10 | 816 | 1.34 |  | 18.2 | 2.57 | 103 | 9.51 |  |  |  |  |
| [int8](int8-cuda.json) | CUDA | 1.58 | 2.22 | 2.93 | 599 | 1.77 |  | 278 | 5.43 | 519 | 9.64 | 10% | 61 | 124 | 0.0% |
| [int8-qdq](int8-qdq-cpu.json) | CPU | 5.15 | 6.63 | 8.25 | 187 | 5.49 |  | 78.9 | 8.61 | 124 | 9.84 |  |  |  |  |
| [int8-qdq](int8-qdq-cuda.json) | CUDA | 3.60 | 4.96 | 6.70 | 265 | 3.86 |  | 337 | 270 | 977 | 1.00 | 50% | 64 | 187 | 18.3% |
| [int8-qdq](int8-qdq-tensorrt.json) | TensorRT | 0.60 | 0.99 | 1.28 | 1,518 | 0.71 | 24.7 | 137 | 4.91 | 548 | 0.99 | 34% | 65 | 164 | 20.3% |

Differs from CPU: how far the outputs for one input are from those of the same model file on the CPU, relative to their size.

## What ran where

| Model | Backend | |
|---|---|---|
| fp32 | CPU | **CPU**: 52 Conv, 35 Clip, 10 Add, 1 GlobalAveragePool, 1 Reshape, 1 Gemm |
| fp32 | CUDA | **CUDA**: 52 Conv, 35 Clip, 10 Add, 1 GlobalAveragePool, 1 Reshape, 1 Gemm |
| fp32 | TensorRT | **TensorRT**: 30 CaskGemmConvolution FP32, 22 CaskConvolution FP32, 1 Reformat FP32, 1 CaskPooling FP32, 1 NoOp FP32, 1 gemm FP32 |
| fp16 | CUDA | **CUDA**: 52 Conv, 35 Clip, 10 Add, 2 Cast, 1 GlobalAveragePool, 1 Reshape, 1 Gemm |
| fp16 | TensorRT | **TensorRT**: 26 CaskConvolution FP16, 26 CaskGemmConvolution FP16, 3 NoOp FP16, 1 Reformat FP16, 1 CaskPooling FP16, 1 gemm FP16, 1 kgen FP32 |
| int8 | CPU | **CPU**: 52 QLinearConv, 11 QLinearAdd, 1 QuantizeLinear, 1 QLinearGlobalAveragePool, 1 Reshape, 1 QLinearMatMul, 1 DequantizeLinear |
| int8 | CUDA | **CUDA**: 1 QuantizeLinear, 1 Reshape, 1 DequantizeLinear; **CPU**: 52 QLinearConv, 11 QLinearAdd, 1 QLinearGlobalAveragePool, 1 QLinearMatMul |
| int8-qdq | CPU | **CPU**: 217 DequantizeLinear, 101 QuantizeLinear, 52 Conv, 35 Clip, 10 Add, 1 GlobalAveragePool, 1 Reshape, 1 Gemm |
| int8-qdq | CUDA | **CUDA**: 164 DequantizeLinear, 101 QuantizeLinear, 52 Conv, 35 Clip, 10 Add, 1 GlobalAveragePool, 1 Reshape, 1 Gemm; **CPU**: 53 DequantizeLinear |
| int8-qdq | TensorRT | **TensorRT**: 52 CaskConvolution INT8, 11 kgen INT8, 1 Reformat INT8, 1 Reformat FP32, 1 CaskPooling FP32, 1 gemm INT8, 1 kgen FP32 |

## Not measured

| Model | Backend | Reason |
|---|---|---|
| fp16 | CPU | The CPU has no 16-bit arithmetic. This would time conversions. |
| int8 | TensorRT | TensorRT cannot read this model. Operator QuantizeLinear: Assertion failed: shiftIsAllZeros(zeroPoint): Non-zero zero point is not supported. Please set kENABLE_UINT8_AND_ASYMMETRIC_QUANTIZATION_DLA t |

## Models

| Model | SHA-256 |
|---|---|
| fp32 | `c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5` |
| fp16 | `9d56572946bec298ec6f92b3f867c42ab04695ed248fd46204cad88e920335b0` |
| int8 | `cc028fe6cae7bc11a4ff53cfc9b79c920e8be65ce33a904ec3e2a8f66d77f95f` |
| int8-qdq | `f2e606c8564994be6ef577895a5fccad59e3326c836b00f84ed227147fc13025` |
