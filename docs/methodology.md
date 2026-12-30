# How EdgeGauge measures

## What is timed

| Value | From | To |
|---|---|---|
| Engine build | Before the model is given to the compiler | The engine is ready. TensorRT only, once per run |
| Model load | Before the session is created | Session is ready. Includes reading the file, graph optimization and starting the provider. Excludes importing Python packages. With TensorRT it means starting CUDA and opening the finished engine |
| First inference | Before the first call | After it. Reported alone, because it allocates memory and compiles kernels |
| Inference | Before the call into the runtime | Outputs are in host memory. With CUDA and TensorRT this includes copying inputs to the GPU and outputs back |
| End to end | Before the request is decoded | After the answer is encoded. Request and answer are `.npy` bytes in memory. No network |

All of them use `time.perf_counter_ns`.

## What one run does

With TensorRT, a run first compiles the model for this GPU and this input shape. On every GPU backend, one result is then [compared with the CPU](#are-the-results-right). After that, each round starts a new process and repeats these steps:

1. Create up to 8 different input batches from the seed.
2. Load the model.
3. Run the warm-up inferences. The first one is timed on its own.
4. **Inference stage:** measure the calls into the runtime and nothing else.
5. **End-to-end stage:** repeat the same number of requests, now with decoding and encoding.

The two stages are separate on purpose. Decoding and encoding hold Python's global lock. In one loop with several clients they would slow down the inferences they are measured with. An early version did that, and reported 3,900 items/s for a small network with 8 clients where plain calls into the runtime reached 16,800.

Python's garbage collector is paused during both stages.

Rounds repeat this because results differ more between process launches than within one: memory layout, thread placement and CPU frequency change. Three rounds are the default. Use five or more to compare small differences.

**Concurrency** is a closed loop: every client sends its next request when the last one is answered. All clients share one session, as in a real service. This shows the capacity at a given number of clients. It does not show latency under a fixed arrival rate, where requests would also wait in a queue.

**Throughput** is the number of successful items divided by the time from the first start to the last end. Each stage has its own. The value for inference is what the runtime can do, and the one for end to end is what a Python service with this encoding could deliver.

**Items** are inferences times the batch size. A model with a fixed input counts one item per inference unless you enter the size of its first axis, because the file does not say whether `[3, 224, 224]` is one image or three of something.

## Are the results right?

A backend can be fast and wrong. Before the first round of a run on a GPU, one process calculates the first input on the CPU, and another one calculates it with exactly what is about to be measured. The run stores how far the two results are apart: the length of the difference divided by the length of the larger result, for the worst output.

| Difference | What it means |
|---|---|
| Below 1% | Normal for 32-bit and 16-bit models |
| Around 20% | Seen with 8-bit models. Probably every backend rounds differently in every layer |
| Above 50% | The run gets a warning, because the results have little in common |

This found a real problem: TensorRT 8.2 on the Jetson Nano accepted a model with 16-bit weights, was fast, and returned wrong results. EdgeGauge now [passes the weights in another form](jetson.md#16-bit-models).

Only outputs with decimal numbers are compared. There is no distance between two class numbers, for example. The value stays empty if the CPU cannot run the model, if the model gives another result every time, or if the comparison takes longer than one check of a model may take. The run then continues without it.

The check says whether a backend calculates the model correctly. It does not say how good the model is.

## Statistics

- Percentiles are computed over the samples of all rounds together, with linear interpolation. Averaging the percentiles of rounds would give a value that no inference had.
- Failed inferences count in the error rate, over both stages, and are left out of latency.
- p95 with fewer than 20 samples and p99 with fewer than 100 get a note, because one or two samples decide them.
- *Drift* compares the median of the last third of a round with the first third. More than 10% gets a note. The usual reasons are too little warm-up, thermal throttling, or other programs.

## Fair comparison

Two runs get a verdict only if they did the same work on the same machine:

| Must match | Because |
|---|---|
| Batch size, clients, dynamic dimensions | They define the work |
| Input data (SHA-256 of all batches, without names) | Some models depend on the values. A version that takes another input type gets a note instead |
| Machine: CPU, cores, limits, memory, GPU, container, power mode of a Jetson | Numbers from two machines do not show a regression |

Otherwise the values are shown side by side without a verdict. If more than one thing changed, for example model and backend, the comparison says so.

Benchmarks run one after another. The CPU load of other programs is measured just before each run, and more than 25% gets a note. `edgegauge gate` alternates the two models round by round (A B, B A, …), so that a machine that slowly gets warmer or busier affects both alike. Runs started one by one, also from the web page, do not have this protection, and get a more careful verdict.

## When is it a regression?

A metric counts as worse when both are true:

1. The change is larger than the limit. Defaults: p50 +10%, p95 +20%, throughput −10%. A limit for peak memory is optional.
2. The rounds agree: every round of the candidate is worse than every round of the baseline.

If only the first is true, the result is *inconclusive* and more rounds are needed.

**Runs that were measured one after the other need twice the limit.** The rounds of one run resemble each other more than two runs do, because temperature, clocks and the placement on processor cores change slowly. On the desktop PC of the [results](results.md#the-same-model-twice), a model of 0.6 ms compared with itself differed by up to 15%, with rounds that agreed. With the plain limit, 10 of 24 such comparisons ended with a wrong verdict. With twice the limit none did, and neither did any of 8 comparisons by `gate`, which alternates the rounds and therefore keeps the plain limit.

How often would pure chance satisfy the second rule? If all rounds were draws from the same distribution, three against three would separate this way in 1 of 20 cases per metric, and five against five in 1 of 252. Alternating rounds come close to that. The verdict looks at three metrics, so with three rounds chance alone is not that rare. The limit filters most of it. For decisions that matter use `gate` with five rounds, its default.

A higher error rate is always a regression.

A run on a GPU backend with more than half of its nodes on the CPU gets a note, because it says little about the GPU.

The comparison covers speed and memory. A quantized model can be faster and worse at its task, so check accuracy separately on real data.

## Limits of the numbers

- **Very small models** are partly a measurement of the Python interface of the runtime. On the test machine a call that adds one number to itself takes 0.003 ms with one client and 0.005 ms with four. The loop of EdgeGauge itself adds less than 0.0001 ms to a measured time.
- **Input values are random.** Models whose work depends on the content, such as detectors with a variable number of boxes, need realistic data.
- **CPU load** is process time divided by wall time during the inference stage. A value above the physical core count means that hardware threads are used.
- **GPU load and memory** come from NVML and cover the whole device, including other programs. The load is a sample every 0.1 s, so it is rough for short runs.
- **Memory** is resident memory of the worker, which includes Python and the runtime. The value before loading is listed for that reason. A Jetson has one memory for CPU and GPU. What a model takes there through CUDA is only partly in this number.
- **Temperature, clock and power** are read every 0.1 s where the hardware offers them: temperature, clock and power of a graphics card through NVML, CPU and GPU temperature and GPU clock on a Jetson, CPU temperature on Linux boards. A missing value means there is no sensor, never an estimate.
- **TensorRT chooses kernels by timing them** while it builds, so two builds of the same model can differ. Before version 10 it may also keep single layers of a 16-bit model in 32 bits when they were faster. Every run stores its list of layers with their precision.
- **The operating system stays noisy.** EdgeGauge does not pin threads, fix the CPU frequency or change priorities. It records the CPU governor and the power mode of a Jetson.
- **Containers with a CPU limit**: ONNX Runtime would start one thread per physical core and then be throttled. EdgeGauge sets the thread count to the limit and records it.
