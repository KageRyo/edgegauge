"""Measure MobileNetV2 in every precision on every backend of this machine.

    python examples/fetch_models.py && python examples/convert_models.py
    python examples/benchmark.py results/my-machine

Combinations that a backend cannot run are skipped and listed with the reason. The folder gets
one export per run, with every sample, and a README.md with the table. Any of the exports can be
repeated with "edgegauge reproduce". `--report` only writes the table again.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

VERSIONS = {
    "fp32": "mobilenetv2-12.onnx",
    "fp16": "mobilenetv2-12-fp16.onnx",
    "int8": "mobilenetv2-12-int8.onnx",
    "int8-qdq": "mobilenetv2-12-int8-qdq.onnx",
}
BACKENDS = {"cpu": "CPU", "cuda": "CUDA", "tensorrt": "TensorRT"}
# These processors calculate in 32 bits anyway, and ONNX Runtime converts back and forth.
POINTLESS = {("fp16", "cpu"): "The CPU has no 16-bit arithmetic. This would time conversions."}


def edgegauge(*arguments: str) -> str:
    command = [sys.executable, "-m", "edgegauge.cli", *arguments]
    done = subprocess.run(command, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    if done.returncode:
        sys.exit(f"edgegauge {' '.join(arguments)} failed")
    return done.stdout


def measure(folder: Path, models: Path, options: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    environment = json.loads(edgegauge("env", "--json"))
    skipped = []
    for version, file in VERSIONS.items():
        print(f"Checking {file}", flush=True)
        arguments = ("--name", "mobilenetv2", "--version", version, "--json")
        model = json.loads(edgegauge("models", "add", str(models / file), *arguments))
        checks = {c["backend"]: c for c in model["checks"]}
        for status in environment["backends"]:
            backend = status["id"]
            check = checks.get(backend)
            reason = POINTLESS.get((version, backend))
            if not status["available"]:
                reason = status["reason"]
            elif check and not check["ok"]:
                reason = check["message"]
            if reason:
                skipped.append({"version": version, "backend": backend, "reason": reason})
                continue
            print(f"Measuring {version} on {backend}", flush=True)
            label = f"mobilenetv2:{version}"
            run = json.loads(edgegauge("run", label, "--backend", backend, *options, "--json"))
            export = folder / f"{version}-{backend}.json"
            edgegauge("runs", "export", run["id"], "--output", str(export))
            # What ran where belongs to the model, so an export does not have it.
            content = json.loads(export.read_text(encoding="utf-8"))
            content["operators"] = check["operators"] if check else {}
            export.write_text(json.dumps(content), encoding="utf-8")
    text = json.dumps(skipped, indent=2)
    (folder / "skipped.json").write_text(text + "\n", encoding="utf-8")


def report(folder: Path) -> str:
    exports = [
        json.loads(path.read_text(encoding="utf-8"))
        for version in VERSIONS
        for backend in BACKENDS
        if (path := folder / f"{version}-{backend}.json").exists()
    ]
    runs = [e["run"] for e in exports]
    first, config = runs[0]["environment"], runs[0]["config"]
    gpu, runtimes = first["gpu"], {}
    for run in runs:
        for backend in run["environment"]["backends"]:
            if backend["id"] == run["config"]["backend"]:
                runtimes[backend["version"]] = None
    lines = [
        f"# {first['cpu']}",
        "",
        "Written by `examples/benchmark.py`. Each JSON file next to this one holds the settings, "
        "the environment and every sample of one run.",
        "",
        "| | |",
        "|---|---|",
        f"| CPU | {first['cpu']}, {first['logical_cores']} threads, {first['memory_gb']} GB |",
        f"| GPU | {gpu['name']}, driver {gpu['driver']} |" if gpu else "| GPU | none |",
        f"| System | {first['os']}, {first['machine']} |",
        *([f"| Power mode | {first['power_mode']} |"] if first.get("power_mode") else []),
        f"| Runtime | {', '.join(runtimes)}, Python {first['runtime']['python']} |",
        f"| Settings | batch {config['batch_size']}, {config['concurrency']} client, "
        f"{config['rounds']} rounds of {config['iterations']} inferences, "
        f"{config['warmup']} warm-up, seed {config['seed']} |",
        f"| Measured | {runs[0]['started_at'][:10]} |",
        "",
        "| Model | Backend | p50 ms | p95 ms | p99 ms | Images/s | End to end p50 ms | "
        "Engine build s | Load ms | First inference ms | Memory MB | CPU cores | GPU load | "
        "Hottest °C | GPU power W |",
        "|---|---|" + "---:|" * 13,
    ]
    for run in runs:
        s = run["summary"]
        cpu, gpu = s["resources"]["cpu"], s["resources"]["gpu"] or {}
        temperatures = [cpu.get("temperature_max_c"), gpu.get("temperature_max_c")]
        known = [t for t in temperatures if t is not None]
        values = [
            *(s["latency_ms"]["inference"][p] for p in ("p50", "p95", "p99")),
            s["throughput"]["items_per_second"],
            s["latency_ms"]["end_to_end"]["p50"],
            s["build"]["ms"] / 1000 if s.get("build") else None,
            s["load_ms"]["median"],
            s["first_inference_ms"]["median"],
            s["resources"]["memory"]["peak_mb"],
            cpu["cores_used"],
        ]
        load = gpu.get("utilization_mean_pct")
        cells = [
            f"[{run['model_version']}]({run['model_version']}-{run['config']['backend']}.json)",
            BACKENDS[run["config"]["backend"]],
            *map(number, values),
            "" if load is None else f"{load:.0f}%",
            f"{max(known):.0f}" if known else "",
            number(gpu.get("power_mean_w")),
        ]
        lines.append(f"| {' | '.join(cells)} |")
    lines += ["", "## What ran where", "", "| Model | Backend | |", "|---|---|---|"]
    for export in exports:
        run = export["run"]
        places = "; ".join(
            f"**{device}**: " + ", ".join(f"{n} {kind}" for kind, n in kinds.items())
            for device, kinds in export.get("operators", {}).items()
        )
        lines.append(
            f"| {run['model_version']} | {BACKENDS[run['config']['backend']]} | {places} |"
        )
    skipped = json.loads((folder / "skipped.json").read_text(encoding="utf-8"))
    lines += ["", "## Not measured", "", "| Model | Backend | Reason |", "|---|---|---|"]
    lines += [
        f"| {s['version']} | {BACKENDS[s['backend']]} | {s['reason'][:200]} |" for s in skipped
    ]
    lines += ["", "## Models", "", "| Model | SHA-256 |", "|---|---|"]
    files = {r["model_version"]: r["model_sha256"] for r in runs}
    lines += [f"| {version} | `{sha256}` |" for version, sha256 in files.items()]
    return "\n".join(lines) + "\n"


def number(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:,.0f}" if value >= 100 else f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--models", type=Path, default=Path("data/models"))
    parser.add_argument("--iterations", default="500")
    parser.add_argument("--rounds", default="5")
    parser.add_argument("--report", action="store_true", help="Only write the table again.")
    args = parser.parse_args()
    if not args.report:
        options = ["--iterations", args.iterations, "--rounds", args.rounds]
        measure(args.folder, args.models, options)
    text = report(args.folder)
    (args.folder / "README.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
