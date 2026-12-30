# NVIDIA Jetson Nano 2GB Developer Kit

Written by `examples/benchmark.py`. Each JSON file next to this one holds the settings, the environment and every sample of one run.

| | |
|---|---|
| CPU | NVIDIA Jetson Nano 2GB Developer Kit, 4 threads, 2 GB |
| GPU | NVIDIA tegra210 integrated GPU, driver L4T 32.7.1 |
| System | Linux 4.9.253-tegra, aarch64 |
| Power mode | MAXN |
| Runtime | ONNX Runtime 1.28.0, TensorRT 8.2.1, Python 3.11.18 |
| Settings | batch 1, 1 client, 5 rounds of 500 inferences, 50 warm-up, seed 42 |
| Measured | 2026-12-30 |

| Model | Backend | p50 ms | p95 ms | p99 ms | Images/s | End to end p50 ms | Engine build s | Load ms | First inference ms | Memory MB | CPU cores | GPU load | Hottest °C | GPU power W | Differs from CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [fp32](fp32-cpu.json) | CPU | 42.9 | 49.8 | 102 | 22.1 | 44.1 |  | 95.2 | 56.4 | 115 | 3.86 |  | 68 |  |  |
| [fp32](fp32-tensorrt.json) | TensorRT | 14.2 | 14.4 | 14.6 | 70.2 | 15.5 | 74.3 | 10,625 | 7,564 | 1,191 | 0.26 | 95% | 66 |  | 0.0% |
| [fp16](fp16-tensorrt.json) | TensorRT | 14.0 | 14.2 | 14.5 | 71.2 | 15.2 | 87.1 | 10,273 | 7,734 | 1,195 | 0.32 | 94% | 66 |  | 0.4% |
| [int8](int8-cpu.json) | CPU | 20.9 | 24.3 | 51.7 | 45.2 | 22.2 |  | 92.4 | 27.2 | 97.3 | 3.87 |  | 74 |  |  |
| [int8-qdq](int8-qdq-cpu.json) | CPU | 43.3 | 50.8 | 101 | 22.1 | 44.6 |  | 378 | 49.8 | 123 | 3.84 |  | 77 |  |  |

Differs from CPU: how far the outputs for one input are from those of the same model file on the CPU, relative to their size.

## What ran where

| Model | Backend | |
|---|---|---|
| fp32 | CPU | **CPU**: 52 Conv, 35 Clip, 10 Add, 1 GlobalAveragePool, 1 Shape, 1 Gather, 1 Unsqueeze, 1 Concat, 1 Reshape, 1 Gemm |
| fp32 | TensorRT | **TensorRT**: 33 CaskConvolution FP32, 13 CudaDepthwiseConvolution FP32, 4 CudnnConvolution FP32, 2 FusedConvActConvolution FP32, 1 CudnnPooling FP32, 1 CublasConvolution FP32, 1 NoOp FP32 |
| fp16 | TensorRT | **TensorRT**: 25 CaskConvolution FP32, 12 CudaDepthwiseConvolution FP32, 9 Reformat FP16, 7 CaskConvolution FP16, 5 CudnnConvolution FP16, 3 NoOp FP32, 3 FusedConvActConvolution FP16, 2 Reformat FP32, 1 CudnnConvolution FP32, 1 CudaPooling FP16 |
| int8 | CPU | **CPU**: 52 QLinearConv, 11 QLinearAdd, 2 DequantizeLinear, 1 QuantizeLinear, 1 QLinearGlobalAveragePool, 1 Shape, 1 Gather, 1 Unsqueeze, 1 Concat, 1 Reshape, 1 QLinearMatMul |
| int8-qdq | CPU | **CPU**: 218 DequantizeLinear, 101 QuantizeLinear, 52 Conv, 35 Clip, 10 Add, 1 GlobalAveragePool, 1 Shape, 1 Gather, 1 Unsqueeze, 1 Concat, 1 Reshape, 1 Gemm |

## Not measured

| Model | Backend | Reason |
|---|---|---|
| fp32 | CUDA | The installed ONNX Runtime package was built without CUDAExecutionProvider. |
| fp16 | CPU | The CPU has no 16-bit arithmetic. This would time conversions. |
| fp16 | CUDA | The installed ONNX Runtime package was built without CUDAExecutionProvider. |
| int8 | CUDA | The installed ONNX Runtime package was built without CUDAExecutionProvider. |
| int8 | TensorRT | TensorRT cannot read this model. Operator QuantizeLinear: Assertion failed: shiftIsAllZeros(zeroPoint) && "TRT only supports symmetric quantization - zeroPt must be all zeros" |
| int8-qdq | CUDA | The installed ONNX Runtime package was built without CUDAExecutionProvider. |
| int8-qdq | TensorRT | TensorRT cannot compile this model. 9: [standardEngineBuilder.cpp::buildEngine::1631] Error Code 9: Internal Error (Networks with QuantizeLayer/DequantizeLayer layers require hardware with Int8 suppor |

## Models

| Model | SHA-256 |
|---|---|
| fp32 | `c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5` |
| fp16 | `9d56572946bec298ec6f92b3f867c42ab04695ed248fd46204cad88e920335b0` |
| int8 | `cc028fe6cae7bc11a4ff53cfc9b79c920e8be65ce33a904ec3e2a8f66d77f95f` |
| int8-qdq | `f2e606c8564994be6ef577895a5fccad59e3326c836b00f84ed227147fc13025` |
