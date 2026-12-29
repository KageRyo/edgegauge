# How EdgeGauge measures

## What is timed

| Value | From | To |
|---|---|---|
| Model load | Before the session is created | Session is ready. Includes reading the file, graph optimization and starting the provider. Excludes importing Python packages |
| First inference | Before the first call | After it. Reported alone, because it allocates memory and compiles kernels |
| Inference | Before the call into the runtime | Outputs are in host memory. With CUDA this includes copying inputs to the GPU and outputs back |
| End to end | Before the request is decoded | After the answer is encoded. Request and answer are `.npy` bytes in memory. No network |

All four use `time.perf_counter_ns`.

## What one run does

Each round starts a new process and repeats these steps:

1. Create up to 8 different input batches from the seed and encode them.
2. Load the model.
3. Run the warm-up inferences. The first one is timed on its own.
4. Run the measured inferences. Python's garbage collector is paused.

Rounds repeat this because results differ more between process launches than within one: memory layout, thread placement and CPU frequency change. Three rounds are the default. Use five or more to compare small differences.

**Concurrency** is a closed loop: every client sends its next request when the last one is answered. All clients share one session, as in a real service. This shows the capacity at a given number of clients. It does not show latency under a fixed arrival rate, where requests would also wait in a queue.

**Throughput** is the number of successful items divided by the time from the first start to the last end.

## Statistics

- Percentiles are computed over the samples of all rounds together, with linear interpolation. Averaging the percentiles of rounds would give a value that no inference had.
- Failed inferences count in the error rate and are left out of latency.
- p95 with fewer than 20 samples and p99 with fewer than 100 get a note, because one or two samples decide them.
- *Drift* compares the median of the last third of a round with the first third. More than 10% gets a note. The usual reasons are too little warm-up, thermal throttling, or other programs.

## Fair comparison

Two runs get a verdict only if they did the same work on the same machine:

| Must match | Because |
|---|---|
| Batch size, clients, dynamic dimensions | They define the work |
| Input data (SHA-256 of all batches) | Some models depend on the values. A version that takes another input type gets a note instead |
| Machine: CPU, cores, limits, memory, GPU, container | Numbers from two machines do not show a regression |

Otherwise the values are shown side by side without a verdict. If more than one thing changed, for example model and backend, the comparison says so.

Benchmarks run one after another. The CPU load of other programs is measured just before each run, and more than 25% gets a note. `edgegauge gate` alternates the two models round by round (A B, B A, …), so that a machine that slowly gets warmer or busier affects both alike. Runs started one by one, also from the web page, do not have this protection.

## When is it a regression?

A metric counts as worse when both are true:

1. The change is larger than the limit. Defaults: p50 +10%, p95 +20%, throughput −10%. A limit for peak memory is optional.
2. The rounds agree: every round of the candidate is worse than every round of the baseline.

If only the first is true, the result is *inconclusive* and more rounds are needed. If all rounds were random draws from the same distribution, three against three would separate this way in 1 of 20 cases, and five against five in 1 of 252. The limit comes on top of that.

A higher error rate is always a regression.

The comparison covers speed and memory. A quantized model can be faster and worse at its task, so check accuracy separately on real data.

## Limits of the numbers

- **Input values are random.** Models whose work depends on the content, such as detectors with a variable number of boxes, need realistic data.
- **CPU load** is process time divided by wall time during the measurement. A value above the physical core count means that hardware threads are used.
- **GPU load and memory** come from NVML and cover the whole device, including other programs. The load is a sample every 0.1 s, so it is rough for short runs.
- **Memory** is resident memory of the worker, which includes Python and the runtime. The value before loading is listed for that reason.
- **The operating system stays noisy.** EdgeGauge does not pin threads, fix the CPU frequency or change priorities. It records the CPU governor where Linux shows it.
- **Containers with a CPU limit**: ONNX Runtime would start one thread per physical core and then be throttled. EdgeGauge sets the thread count to the limit and records it.
