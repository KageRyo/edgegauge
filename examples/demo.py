"""Walk through the whole API: register, measure, look up, compare and export.

Needs a running server and model files from fetch_models.py or make_models.py. Uses only the
standard library, so it also shows how to call EdgeGauge from any other program.

    python examples/demo.py [--url http://127.0.0.1:8765] [--models data/models]
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

PUBLIC = {"mobilenetv2:fp32": "mobilenetv2-12.onnx", "mobilenetv2:int8": "mobilenetv2-12-int8.onnx"}
OFFLINE = {"tiny-cnn:v1": "tiny-cnn-v1.onnx", "tiny-cnn:v2": "tiny-cnn-v2.onnx"}


class Api:
    def __init__(self, url: str) -> None:
        self.base = url.rstrip("/") + "/api/v1"

    def call(self, method: str, path: str, body: bytes | None = None, kind: str = "") -> bytes:
        request = urllib.request.Request(self.base + path, data=body, method=method)
        if kind:
            request.add_header("content-type", kind)
        try:
            with urllib.request.urlopen(request, timeout=180) as reply:
                return reply.read()
        except urllib.error.HTTPError as error:
            sys.exit(f"{method} {path}: {json.load(error)['error']['message']}")

    def get(self, path: str) -> dict:
        return json.loads(self.call("GET", path))

    def post(self, path: str, content: dict) -> dict:
        return json.loads(self.call("POST", path, json.dumps(content).encode(), "application/json"))

    def upload(self, path: Path, name: str, version: str) -> dict:
        mark = uuid.uuid4().hex
        parts = b""
        for key, value in (("name", name), ("version", version)):
            head = f'--{mark}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'
            parts += head.encode()
        head = f'--{mark}\r\nContent-Disposition: form-data; name="file"; filename="m.onnx"\r\n\r\n'
        parts += head.encode() + path.read_bytes() + f"\r\n--{mark}--\r\n".encode()
        kind = f"multipart/form-data; boundary={mark}"
        return json.loads(self.call("POST", "/models", parts, kind))

    def measure(self, model: str, **config: object) -> dict:
        run = self.post("/runs", {"model": model, "config": config})
        while run["status"] in {"queued", "running"}:
            time.sleep(0.5)
            run = self.get(f"/runs/{run['id']}")
        if run["status"] != "completed":
            sys.exit(f"Run {run['id']} {run['status']}: {run['error_message']}")
        return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--models", type=Path, default=Path("data/models"))
    parser.add_argument("--output", type=Path, default=Path("data/demo"))
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--rounds", type=int, default=5)
    options = parser.parse_args()
    api = Api(options.url)

    files = next(
        (s for s in (PUBLIC, OFFLINE) if all((options.models / f).exists() for f in s.values())),
        None,
    )
    if files is None:
        sys.exit(f"No example models in {options.models}. Run examples/fetch_models.py first.")

    environment = api.get("/environment")
    usable = [b["id"] for b in environment["backends"] if b["available"]]
    print(f"{environment['cpu']}, GPU: {environment['gpu_name'] or 'none'}")
    print(f"ONNX Runtime {environment['runtime']['onnxruntime']}, usable: {', '.join(usable)}\n")

    for label, file in files.items():
        model = api.upload(options.models / file, *label.split(":"))
        print(f"Registered {label}, SHA-256 {model['sha256'][:12]}")

    first, second = files
    plan = [(first, "cpu", 1), (second, "cpu", 1), (first, "cpu", 8)]
    if "cuda" in usable:
        plan += [(first, "cuda", 1), (first, "cuda", 8), (second, "cuda", 1)]
    runs = []
    columns = "".join(f"{c:>9}" for c in ("p50 ms", "p95 ms", "p99 ms", "items/s"))
    print(f"\n{'Model':<18}{'Backend':<9}{'Batch':>5}{columns}")
    for label, backend, batch in plan:
        run = api.measure(
            label,
            backend=backend,
            batch_size=batch,
            iterations=options.iterations,
            rounds=options.rounds,
        )
        runs.append(run)
        latency = run["summary"]["latency_ms"]["inference"]
        speed = run["summary"]["throughput"]["items_per_second"]
        numbers = "".join(f"{latency[p]:>9.2f}" for p in ("p50", "p95", "p99"))
        print(f"{label:<18}{backend:<9}{batch:>5}{numbers}{speed:>9.0f}")

    print()
    options.output.mkdir(parents=True, exist_ok=True)
    for candidate in runs[1:]:
        query = urllib.parse.urlencode({"baseline": runs[0]["id"], "candidate": candidate["id"]})
        result = api.get(f"/compare?{query}")["candidates"][0]
        changed = ", ".join(f"{c['factor']} {c['candidate']}" for c in result["changed"])
        print(f"Against {first} on cpu, {changed}: {result['verdict'].replace('_', ' ')}")
    for run in runs:
        path = options.output / f"run-{run['id']}.json"
        path.write_bytes(api.call("GET", f"/runs/{run['id']}/export.json"))
    (options.output / "runs.csv").write_bytes(api.call("GET", "/runs/export.csv"))
    print(f"\nExports are in {options.output}")


if __name__ == "__main__":
    main()
