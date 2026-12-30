"""Measure the CUDA provider of ONNX Runtime on JetPack 4.6, outside EdgeGauge.

EdgeGauge needs Python 3.11 and ONNX Runtime 1.24. For JetPack 4.6 there are only builds up to
1.11 with CUDA, for the Python 3.6 of the system. This script therefore repeats the procedure of
EdgeGauge by itself: the same input data, a fresh process per round, a warm-up, then one call after
the other. The input digest it prints is the one EdgeGauge shows for a run with the same settings.

    python3.6 ort_cuda.py model.onnx --rounds 5 --iterations 300 --output result.json
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

POOL_SIZE = 8


def make_inputs(shape, seed):
    pool = []
    for index in range(POOL_SIZE):
        rng = np.random.default_rng([seed, index])
        pool.append(rng.random(size=shape, dtype=np.float64).astype(np.float32))
    sha = hashlib.sha256()
    for array in pool:
        sha.update(f"{array.dtype.str}{array.shape}".encode())
        sha.update(array.tobytes())
    return pool, sha.hexdigest()


def open_session(path, provider, verbose=False):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 0 if verbose else 3
    session = ort.InferenceSession(path, options, providers=[provider])
    if provider not in session.get_providers():
        sys.exit(f"{provider} did not start")
    return session


def measure(args):
    pool, digest = make_inputs([args.batch_size, 3, 224, 224], args.seed)
    clock = time.perf_counter
    began = clock()
    session = open_session(args.model, args.provider)
    load = clock() - began
    name = session.get_inputs()[0].name

    def infer(i):
        start = clock()
        session.run(None, {name: pool[i % POOL_SIZE]})
        return clock() - start

    first = infer(0)
    for i in range(args.warmup - 1):
        infer(i)
    began = clock()
    samples = [infer(i) for i in range(args.iterations)]
    wall = clock() - began
    print(
        json.dumps(
            {
                "load_ms": load * 1e3,
                "first_inference_ms": first * 1e3,
                "items_per_second": args.iterations * args.batch_size / wall,
                "samples_ms": [round(s * 1e3, 4) for s in samples],
                "input_digest": digest,
            }
        )
    )


def placement(args):
    """Which operators run where, from the log that ONNX Runtime writes while it loads."""
    command = [sys.executable, __file__, args.model, "--provider", args.provider, "--child", "log"]
    log = subprocess.run(command, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, check=True)
    text = log.stderr.decode(errors="replace")
    found = {}
    everything = re.search(r"All nodes have been placed on \[(\w+?)ExecutionProvider\]", text)
    if everything:
        return {everything.group(1): "all"}
    for provider, nodes in re.findall(r"Provider: \[(\w+?)ExecutionProvider\]: \[(.*?)\]\n", text):
        counts = found.setdefault(provider, {})
        for operator in re.findall(r"(\w+) \(", nodes):
            counts[operator] = counts.get(operator, 0) + 1
    return found


def difference(args):
    """How far the first output for one input is from that of the CPU, relative to its size."""
    pool, _ = make_inputs([args.batch_size, 3, 224, 224], args.seed)
    results = []
    for provider in ("CPUExecutionProvider", args.provider):
        session = open_session(args.model, provider)
        output = session.run(None, {session.get_inputs()[0].name: pool[0]})[0]
        results.append(output.astype(np.float64).ravel())
    distance = np.linalg.norm(results[0] - results[1])
    share = distance / max(np.linalg.norm(r) for r in results)
    print(json.dumps(share if np.isfinite(share) else None))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--provider", default="CUDAExecutionProvider")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output")
    parser.add_argument("--child", choices=("round", "log", "difference"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child == "round":
        return measure(args)
    if args.child == "log":
        open_session(args.model, args.provider, verbose=True)
        return None

    if args.child == "difference":
        return difference(args)

    import onnxruntime as ort

    def child(task, required=True):
        command = [sys.executable, __file__, *sys.argv[1:], "--child", task]
        done = subprocess.run(command, stdout=subprocess.PIPE, check=required)
        return json.loads(done.stdout.decode() or "null")

    rounds = []
    for number in range(1, args.rounds + 1):
        rounds.append(child("round"))
        print("round", number, "p50 {:.2f} ms".format(np.median(rounds[-1]["samples_ms"])))
    samples = np.concatenate([r["samples_ms"] for r in rounds])
    sha256 = hashlib.sha256(Path(args.model).read_bytes()).hexdigest()
    result = {
        "format": "ort-cuda-reference",
        "runtime": f"ONNX Runtime {ort.__version__}",
        "provider": args.provider,
        "model_sha256": sha256,
        "input_digest": rounds[0]["input_digest"],
        "batch_size": args.batch_size,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "p50_ms": float(np.percentile(samples, 50)),
        "p95_ms": float(np.percentile(samples, 95)),
        "p99_ms": float(np.percentile(samples, 99)),
        "items_per_second": float(np.mean([r["items_per_second"] for r in rounds])),
        "load_ms": float(np.median([r["load_ms"] for r in rounds])),
        "first_inference_ms": float(np.median([r["first_inference_ms"] for r in rounds])),
        "cpu_difference": child("difference", required=False),
        "placement": placement(args),
        "rounds": rounds,
    }
    if args.output:
        Path(args.output).write_text(json.dumps(result), encoding="ascii")
    print(json.dumps({k: v for k, v in result.items() if k != "rounds"}, indent=2))
    return None


if __name__ == "__main__":
    main()
