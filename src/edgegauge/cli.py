"""Command line interface. Works on the same data directory as the server, without needing it."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from edgegauge import __version__, export
from edgegauge.errors import EdgeGaugeError
from edgegauge.schemas import ModelRecord, RunConfig, RunRecord, RunStatus, Thresholds
from edgegauge.service import Service
from edgegauge.settings import Settings

EXIT_REGRESSION = 1
EXIT_ERROR = 2

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
    help="Benchmark ONNX models on your own hardware and compare the results.",
)
models_app = typer.Typer(no_args_is_help=True, help="Register and list models.")
runs_app = typer.Typer(no_args_is_help=True, help="Look at, repeat and export finished runs.")
app.add_typer(models_app, name="models")
app.add_typer(runs_app, name="runs")

out = Console()
err = Console(stderr=True)
_state: dict[str, Path | None] = {"data_dir": None}

JsonFlag = Annotated[bool, typer.Option("--json", help="Print JSON instead of a table.")]
Backend = Annotated[str, typer.Option(help="cpu, cuda or tensorrt.")]
BatchSize = Annotated[int, typer.Option(help="Items per inference.")]
Concurrency = Annotated[int, typer.Option(help="Clients that send requests at the same time.")]
Warmup = Annotated[int, typer.Option(help="Inferences before measuring, per round.")]
Iterations = Annotated[int, typer.Option(help="Measured inferences per round.")]
Rounds = Annotated[int, typer.Option(help="Fresh process launches. Use 3 or more to compare.")]
Seed = Annotated[int, typer.Option(help="Seed for the generated input data.")]
Threads = Annotated[int, typer.Option(help="Threads inside one inference. 0 uses the default.")]
Optimization = Annotated[str, typer.Option(help="disabled, basic, extended or all.")]
DimOption = Annotated[
    list[str] | None, typer.Option("--dim", help="Size of a dynamic dimension, as NAME=SIZE.")
]
RangeOption = Annotated[
    list[str] | None,
    typer.Option(
        "--input-range", help="Value range of an input, as NAME=LOW:HIGH (HIGH excluded)."
    ),
]
MaxP50 = Annotated[float, typer.Option(help="Allowed p50 latency increase in percent.")]
MaxP95 = Annotated[float, typer.Option(help="Allowed p95 latency increase in percent.")]
MaxThroughput = Annotated[float, typer.Option(help="Allowed throughput decrease in percent.")]
MaxMemory = Annotated[
    float | None, typer.Option(help="Allowed peak memory increase in percent. Off by default.")
]
Strict = Annotated[
    bool, typer.Option("--strict", help="Also fail when a slowdown is likely but unclear.")
]

RUN_DEFAULTS = RunConfig()
LIMIT_DEFAULTS = Thresholds()


@app.callback(invoke_without_command=True)
def root(
    data_dir: Annotated[
        Path | None,
        typer.Option(help="Where models and results are stored.", envvar="EDGEGAUGE_DATA_DIR"),
    ] = None,
    version: Annotated[bool, typer.Option("--version", help="Show the version.")] = False,
) -> None:
    if version:
        out.print(__version__)
        raise typer.Exit
    _state["data_dir"] = data_dir


@app.command()
def serve(
    host: Annotated[str | None, typer.Option(help="Address to listen on.")] = None,
    port: Annotated[int | None, typer.Option(help="Port to listen on.")] = None,
) -> None:
    """Start the web interface and the API."""
    import uvicorn

    from edgegauge.api import create_app

    with _errors():
        settings = _settings(host=host, port=port)
        if not settings.is_loopback and not settings.allow_remote:
            raise EdgeGaugeError(
                "remote_access",
                f"Listening on {settings.host} would open EdgeGauge to other machines, and it has "
                "no login. If you protect it in another way, set EDGEGAUGE_ALLOW_REMOTE=true as an "
                "environment variable. A .env file cannot do that.",
            )
        web = create_app(settings)
        err.print(f"EdgeGauge is starting on http://{settings.host}:{settings.port}")
        err.print(f"Data directory: {settings.data_dir}")
        uvicorn.run(web, host=settings.host, port=settings.port, log_level="warning")


@app.command("env")
def show_environment(as_json: JsonFlag = False) -> None:
    """Show this machine and which backends really work."""
    with _errors():
        found = _ready_service().environment()
    if as_json:
        _print_json(found)
        return
    cores = f"{found['physical_cores']} cores, {found['logical_cores']} threads"
    if found["cpu_limit"]:
        cores += f", limited to {found['cpu_limit']}"
    out.print(f"{found['cpu']} ({cores}), {found['memory_gb']} GB RAM, {found['os']}")
    if found["power_mode"]:
        out.print(f"Power mode {found['power_mode']}", highlight=False)
    for backend in found["backends"]:
        mark = "[green]available[/]" if backend["available"] else "[yellow]not available[/]"
        note = escape(backend["reason"] or backend.get("version", ""))
        out.print(f"{backend['id']:<9} {mark}  {note}", highlight=False)


# Models


@models_app.command("add")
def add_model(
    path: Annotated[Path, typer.Argument(help="ONNX file.")],
    name: Annotated[str | None, typer.Option(help="Defaults to the file name.")] = None,
    version: Annotated[str, typer.Option(help="Version label.")] = "1",
    dim: DimOption = None,
    input_range: RangeOption = None,
    as_json: JsonFlag = False,
) -> None:
    """Check a model and register it."""
    with _errors():
        model = _register(_ready_service(), path, name or path.stem, version, dim, input_range)
    if as_json:
        _print_json(model.model_dump(mode="json"))
    else:
        _print_model(model)


@models_app.command("list")
def list_models(as_json: JsonFlag = False) -> None:
    """List registered models."""
    with _errors():
        models = _service().store.list_models()
    if as_json:
        _print_json([m.model_dump(mode="json") for m in models])
        return
    if not models:
        out.print("No models yet. Add one with: edgegauge models add model.onnx --version 1")
        return
    table = Table("Model", "Size", "Nodes", "Works on", "SHA-256")
    for m in models:
        works = ", ".join(c.backend for c in m.checks if c.ok)
        table.add_row(m.label, _size(m.size_bytes), str(m.node_count), works, m.sha256[:12])
    out.print(table)


@models_app.command("show")
def show_model(model: str, as_json: JsonFlag = False) -> None:
    """Show inputs, outputs and backend checks."""
    with _errors():
        found = _service().store.get_model(model)
    if as_json:
        _print_json(found.model_dump(mode="json"))
    else:
        _print_model(found)


@models_app.command("remove")
def remove_model(
    model: str, yes: Annotated[bool, typer.Option("--yes", help="Do not ask.")] = False
) -> None:
    """Delete a model and all of its runs."""
    with _errors():
        service = _service()
        found = service.store.get_model(model)
        _, count = service.store.list_runs(model_id=found.id, limit=1)
        if not yes:
            typer.confirm(f"Delete {found.label} and its {count} run(s)?", abort=True)
        service.delete_model(found.id)


# Runs


@app.command("run")
def run_benchmark(
    model: Annotated[str, typer.Argument(help="Name, name:version or id of a model.")],
    backend: Backend = RUN_DEFAULTS.backend,
    batch_size: BatchSize = RUN_DEFAULTS.batch_size,
    concurrency: Concurrency = RUN_DEFAULTS.concurrency,
    warmup: Warmup = RUN_DEFAULTS.warmup,
    iterations: Iterations = RUN_DEFAULTS.iterations,
    rounds: Rounds = RUN_DEFAULTS.rounds,
    seed: Seed = RUN_DEFAULTS.seed,
    threads: Threads = RUN_DEFAULTS.intra_op_threads,
    optimization: Optimization = RUN_DEFAULTS.graph_optimization,
    dim: DimOption = None,
    input_range: RangeOption = None,
    as_json: JsonFlag = False,
) -> None:
    """Benchmark a registered model and wait for the result."""
    with _errors():
        service = _ready_service()
        config = _config(
            backend=backend,
            batch_size=batch_size,
            concurrency=concurrency,
            warmup=warmup,
            iterations=iterations,
            rounds=rounds,
            seed=seed,
            intra_op_threads=threads,
            graph_optimization=optimization,
            dims=_dims(dim),
            input_ranges=_ranges(input_range),
        )
        run = _finish(service, [service.submit(model, config)])[0]
    _show_run(run, as_json)


@runs_app.command("list")
def list_runs(
    model: Annotated[str | None, typer.Option(help="Only runs of this model.")] = None,
    limit: Annotated[int, typer.Option(min=1, max=500)] = 20,
    as_json: JsonFlag = False,
) -> None:
    """List runs, newest first."""
    with _errors():
        store = _service().store
        model_id = store.get_model(model).id if model else None
        runs, total = store.list_runs(model_id=model_id, limit=limit)
    if as_json:
        _print_json([r.model_dump(mode="json") for r in runs])
        return
    if not runs:
        out.print("No runs yet. Start one with: edgegauge run MODEL")
        return
    titles = ("Run", "Model", "Backend", "Batch", "Clients", "Status", "p50 ms", "items/s")
    table = Table(*titles, box=None, padding=(0, 2, 0, 0))
    # In a narrow terminal only the model name breaks, and nothing is cut off.
    for column in table.columns:
        column.no_wrap = column.header != "Model"
        column.overflow = "fold"
    for r in runs:
        p50 = items = ""
        if r.summary:
            p50 = _number(r.summary["latency_ms"]["inference"]["p50"])
            items = _number(r.summary["throughput"]["items_per_second"])
        batch, clients = str(r.config.batch_size), str(r.config.concurrency)
        table.add_row(r.id, r.label, r.config.backend, batch, clients, r.status, p50, items)
    out.print(table)
    if total > len(runs):
        out.print(f"Showing {len(runs)} of {total}.")


@runs_app.command("show")
def show_run(run_id: str, as_json: JsonFlag = False) -> None:
    """Show the result of a run."""
    with _errors():
        run = _service().store.get_run(run_id)
    _show_run(run, as_json)


@runs_app.command("rerun")
def rerun(run_id: str, as_json: JsonFlag = False) -> None:
    """Measure the same model again with the same settings."""
    with _errors():
        service = _ready_service()
        run = _finish(service, [service.rerun(run_id)])[0]
    _show_run(run, as_json)


@runs_app.command("cancel")
def cancel(run_id: str) -> None:
    """Cancel a waiting or running benchmark, including one started by the server."""
    with _errors():
        _service().store.request_cancel(run_id)
    out.print(f"Cancelling {run_id}.")


@runs_app.command("remove")
def remove_run(run_id: str) -> None:
    """Delete a finished run and its samples."""
    with _errors():
        _service().store.delete_run(run_id)


@runs_app.command("export")
def export_run(
    run_id: str,
    output: Annotated[Path, typer.Option("--output", "-o", help="File ending in .json or .csv.")],
) -> None:
    """Write everything about a run (.json) or its raw samples (.csv) to a file."""
    with _errors():
        store = _service().store
        run = store.get_run(run_id)
        if output.suffix == ".csv":
            text = "".join(export.samples_to_csv(store.samples(run.id)))
        elif output.suffix == ".json":
            text = json.dumps(
                export.run_to_json(run, store.samples(run.id), store.timeline(run.id))
            )
        else:
            raise EdgeGaugeError("unknown_format", "The file name must end in .json or .csv.")
        output.write_text(text, encoding="utf-8", newline="")
    out.print(f"Wrote {output}")


@app.command()
def reproduce(
    file: Annotated[Path, typer.Argument(help="JSON file from an earlier export.")],
    model: Annotated[
        Path | None, typer.Option(help="The ONNX file, if it is not registered here.")
    ] = None,
) -> None:
    """Repeat an exported run, on this machine or another one, and show both results."""
    with _errors():
        original = _read_export(file)
        service = _ready_service()
        record = next(
            (m for m in service.store.list_models() if m.sha256 == original.model_sha256), None
        )
        if record is None:
            if model is None:
                raise EdgeGaugeError(
                    "model_missing",
                    f"The model {original.label} is not registered here. "
                    f"Pass its file with --model (SHA-256 {original.model_sha256}).",
                )
            if _sha256(model) != original.model_sha256:
                raise EdgeGaugeError("wrong_model", f"{model} is not the file used in that run.")
            with model.open("rb") as source:
                record, _ = service.register_model(
                    source,
                    name=original.model_name,
                    version=original.model_version,
                    dims=original.config.dims,
                    input_ranges=original.config.input_ranges,
                )
        repeated = _finish(service, [service.submit(record.id, original.config)])[0]
    if repeated.status is not RunStatus.COMPLETED:
        _show_run(repeated, as_json=False)
        return
    same_input = original.input_digest == repeated.input_digest
    before, after = original.environment or {}, repeated.environment or {}
    out.print(f"Same input data: {'yes' if same_input else 'no'}")
    out.print(f"Same machine: {'yes' if before['fingerprint'] == after['fingerprint'] else 'no'}")
    with _errors():
        _print_comparison(_compare_records(service, original, repeated, Thresholds()))


@app.command()
def compare(
    baseline: Annotated[str, typer.Argument(help="Run id.")],
    candidate: Annotated[str, typer.Argument(help="Run id.")],
    max_p50: MaxP50 = LIMIT_DEFAULTS.p50_pct,
    max_p95: MaxP95 = LIMIT_DEFAULTS.p95_pct,
    max_throughput: MaxThroughput = LIMIT_DEFAULTS.throughput_pct,
    max_memory: MaxMemory = None,
    strict: Strict = False,
    as_json: JsonFlag = False,
) -> None:
    """Compare two runs. Exits with 1 on a regression."""
    with _errors():
        limits = _limits(max_p50, max_p95, max_throughput, max_memory)
        result = _service().compare(baseline, [candidate], limits)
    _finish_comparison(result, strict, as_json)


@app.command()
def gate(
    baseline: Annotated[Path, typer.Argument(help="ONNX file that is good enough today.")],
    candidate: Annotated[Path, typer.Argument(help="ONNX file that should not be slower.")],
    backend: Backend = RUN_DEFAULTS.backend,
    batch_size: BatchSize = RUN_DEFAULTS.batch_size,
    concurrency: Concurrency = RUN_DEFAULTS.concurrency,
    warmup: Warmup = RUN_DEFAULTS.warmup,
    iterations: Iterations = RUN_DEFAULTS.iterations,
    rounds: Rounds = 5,
    seed: Seed = RUN_DEFAULTS.seed,
    threads: Threads = RUN_DEFAULTS.intra_op_threads,
    optimization: Optimization = RUN_DEFAULTS.graph_optimization,
    dim: DimOption = None,
    input_range: RangeOption = None,
    max_p50: MaxP50 = LIMIT_DEFAULTS.p50_pct,
    max_p95: MaxP95 = LIMIT_DEFAULTS.p95_pct,
    max_throughput: MaxThroughput = LIMIT_DEFAULTS.throughput_pct,
    max_memory: MaxMemory = None,
    strict: Strict = False,
    output: Annotated[Path | None, typer.Option(help="Also write the report as JSON.")] = None,
    as_json: JsonFlag = False,
) -> None:
    """Measure two model files side by side, for CI. Exits with 1 on a regression.

    Both files are measured on this machine in alternating rounds, so the result does not
    depend on numbers from another machine. Nothing is stored unless --data-dir is given.
    """
    with _errors(), tempfile.TemporaryDirectory(prefix="edgegauge-") as temporary:
        if _state["data_dir"] is None:
            _state["data_dir"] = Path(temporary)
        limits = _limits(max_p50, max_p95, max_throughput, max_memory)
        config = _config(
            backend=backend,
            batch_size=batch_size,
            concurrency=concurrency,
            warmup=warmup,
            iterations=iterations,
            rounds=rounds,
            seed=seed,
            intra_op_threads=threads,
            graph_optimization=optimization,
            dims=_dims(dim),
            input_ranges=_ranges(input_range),
        )
        service = _ready_service()
        if _sha256(baseline) == _sha256(candidate):
            err.print("Both files are identical, so this only measures noise.")
        # Holding the machine keeps a server on the same data from starting one of the two alone.
        with service.exclusive():
            runs = []
            for path, role in ((baseline, "baseline"), (candidate, "candidate")):
                # Unique per file and settings, for gates that share a data directory.
                content = f"{_sha256(path)}{config.dims}{config.input_ranges}"
                label = f"{role}-{hashlib.sha256(content.encode()).hexdigest()[:12]}"
                record = _register(service, path, "gate", label, dim, input_range)
                runs.append(service.submit(record.id, config))
            finished = _finish(service, runs)
        for run in finished:
            if run.status is not RunStatus.COMPLETED:
                raise EdgeGaugeError(
                    run.error_code or "run_failed", f"{run.label}: {run.error_message}"
                )
        result = service.compare(finished[0].id, [finished[1].id], limits)
        if output:
            output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _finish_comparison(result, strict, as_json)


# Helpers


@contextmanager
def _errors() -> Iterator[None]:
    """Turn every failure into a message and exit code 2, so that 1 always means a regression."""
    try:
        yield
    except EdgeGaugeError as error:
        _fail(error.message)
    except ValidationError as error:
        for item in error.errors():
            where = ".".join(str(p) for p in item["loc"])
            _say(f"{where}: {item['msg'].removeprefix('Value error, ')}".removeprefix(": "))
        raise typer.Exit(EXIT_ERROR) from None
    except OSError as error:
        _fail(f"{error.strerror}: {error.filename}" if error.filename else str(error))
    except (typer.Exit, typer.Abort):
        raise
    except Exception:
        traceback.print_exc()
        _fail("This is a bug in EdgeGauge. Please report it with the lines above.")


def _say(message: str) -> None:
    # Messages can contain names from a model file, so they are not read as markup.
    err.print(f"Error: {message}", highlight=False, markup=False)


def _fail(message: str) -> NoReturn:
    _say(message)
    raise typer.Exit(EXIT_ERROR) from None


def _settings(**overrides: Any) -> Settings:
    values = {"data_dir": _state["data_dir"], **overrides}
    return Settings(**{k: v for k, v in values.items() if v is not None})


def _service() -> Service:
    return Service(_settings())


def _ready_service() -> Service:
    """For commands that measure: wait for the machine, then find out what it can do."""
    service = _service()
    with err.status("Looking for backends, or waiting for another benchmark"):
        service.environment(timeout=-1)
    return service


def _register(
    service: Service,
    path: Path,
    name: str,
    version: str,
    dims: list[str] | None,
    ranges: list[str] | None,
) -> ModelRecord:
    with path.open("rb") as source, err.status(f"Checking {path.name}"):
        model, _ = service.register_model(
            source, name=name, version=version, dims=_dims(dims), input_ranges=_ranges(ranges)
        )
    return model


def _config(**values: Any) -> RunConfig:
    return RunConfig(**values)


def _limits(p50: float, p95: float, throughput: float, memory: float | None) -> Thresholds:
    return Thresholds(p50_pct=p50, p95_pct=p95, throughput_pct=throughput, memory_pct=memory)


def _dims(items: list[str] | None) -> dict[str, int]:
    found = {}
    for item in items or []:
        name, separator, size = item.rpartition("=")
        if not separator or not size.isdigit():
            raise EdgeGaugeError("invalid_dim", f"'{item}' should look like NAME=SIZE.")
        found[name] = int(size)
    return found


def _ranges(items: list[str] | None) -> dict[str, tuple[float, float]]:
    found = {}
    for item in items or []:
        name, _, limits = item.rpartition("=")
        low, _, high = limits.partition(":")
        try:
            found[name] = (float(low), float(high))
        except ValueError:
            raise EdgeGaugeError(
                "invalid_range", f"'{item}' should look like NAME=LOW:HIGH."
            ) from None
    return found


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _read_export(path: Path) -> RunRecord:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
        if content.get("format") != "edgegauge-run":
            raise ValueError
        if content.get("format_version") != export.FORMAT_VERSION:
            raise EdgeGaugeError(
                "invalid_export", f"{path} was written by an incompatible EdgeGauge version."
            )
        run = RunRecord.model_validate(content["run"])
    except (ValueError, KeyError, AttributeError):
        raise EdgeGaugeError("invalid_export", f"{path} is not an EdgeGauge run export.") from None
    if run.status is not RunStatus.COMPLETED:
        raise EdgeGaugeError("invalid_export", f"The run in {path} has no result to reproduce.")
    return run


def _finish(service: Service, runs: list[RunRecord]) -> list[RunRecord]:
    """Execute the runs here, or wait for a server that picked them up first."""
    ids = [r.id for r in runs]
    columns = (
        TextColumn("{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
    )
    with Progress(*columns, console=err, transient=True) as progress:
        bars = {r.id: progress.add_task(f"{r.label} waiting", total=100) for r in runs}

        def report(run: RunRecord, state: dict[str, Any]) -> None:
            text = f"{run.label} round {state['round']}/{state['rounds']} {state['phase']}"
            progress.update(bars[run.id], description=text, completed=state["percent"])

        try:
            while True:
                try:
                    service.execute(ids, on_progress=report, lock_timeout=1)
                except EdgeGaugeError as error:
                    if error.code != "benchmark_running":
                        raise
                current = [service.store.get_run(i) for i in ids]
                if all(r.status.finished for r in current):
                    return current
                time.sleep(0.3)
        except KeyboardInterrupt:
            for run in (service.store.get_run(i) for i in ids):
                if not run.status.finished:
                    service.store.request_cancel(run.id)
            raise


def _compare_records(
    service: Service, original: RunRecord, repeated: RunRecord, limits: Thresholds
) -> dict[str, Any]:
    from edgegauge.compare import compare_runs

    model = service.store.get_model(repeated.model_id)
    models = {original.model_id: model, repeated.model_id: model}
    return compare_runs(original, [repeated], limits, models)


def _finish_comparison(result: dict[str, Any], strict: bool, as_json: bool) -> None:
    if as_json:
        _print_json(result)
    else:
        _print_comparison(result)
    verdict = result["candidates"][0]["verdict"]
    unclear = result["candidates"][0]["may_be_slower"]
    if verdict == "not_comparable":
        raise typer.Exit(EXIT_ERROR)
    if verdict == "regression" or (strict and unclear):
        raise typer.Exit(EXIT_REGRESSION)


VERDICTS = {
    "regression": "[red]Regression[/]: slower than the limits allow.",
    "improvement": "[green]Improvement[/]: faster than the baseline by more than the limits.",
    "no_change": "[green]No relevant change[/]: every metric stayed within its limit.",
    "inconclusive": "[yellow]Inconclusive[/]: there may be a change, but it is not clear enough.",
    "not_comparable": "[yellow]Not comparable[/]: the work or the machine was different.",
}


def _print_comparison(result: dict[str, Any]) -> None:
    item = result["candidates"][0]
    table = Table("Metric", "Baseline", "Candidate", "Change", "Limit", "Result")
    for column in table.columns[1:5]:
        column.justify = "right"
    for m in item["metrics"]:
        change = "" if m["change_pct"] is None else f"{m['change_pct']:+.1f}%"
        limit = "" if m["threshold_pct"] is None else f"{m['threshold_pct']:g}%"
        verdict = (m["verdict"] or "").replace("_", " ")
        before, after = _number(m["baseline"]), _number(m["candidate"])
        table.add_row(f"{m['label']} ({m['unit']})", before, after, change, limit, verdict)
    out.print(table)
    for text in [*item["blockers"], *item["notes"]]:
        out.print(f"- {text}", highlight=False, markup=False)
    out.print(VERDICTS[item["verdict"]], highlight=False)
    out.print("This compares speed and memory only, not prediction quality.", style="dim")


def _show_run(run: RunRecord, as_json: bool) -> None:
    if as_json:
        _print_json(run.model_dump(mode="json"))
    else:
        _print_run(run)
    if run.status in {RunStatus.FAILED, RunStatus.CANCELLED}:
        raise typer.Exit(EXIT_ERROR)


def _print_run(run: RunRecord) -> None:
    config, summary = run.config, run.summary
    out.print(
        f"[bold]{run.label}[/] on {config.backend}, batch {config.batch_size}, "
        f"{config.concurrency} client(s), {config.rounds} x {config.iterations} iterations "
        f"(run {run.id})",
        highlight=False,
    )
    if summary is None:
        out.print(f"Status: {run.status}. {run.error_message or ''}", highlight=False, markup=False)
        return
    table = Table("Latency (ms)", "p50", "p95", "p99", "mean", "max", "items/s")
    for column in table.columns[1:]:
        column.justify = "right"
    speed = summary["throughput"]
    for key, label, items in (
        ("inference", "Inference", speed["items_per_second"]),
        ("end_to_end", "End to end", speed["end_to_end_items_per_second"]),
    ):
        values = summary["latency_ms"][key] or {}
        numbers = (values.get(k) for k in ("p50", "p95", "p99", "mean", "max"))
        table.add_row(label, *(_number(v) for v in (*numbers, items)))
    out.print(table)
    resources, build = summary["resources"], summary.get("build")
    lines = [
        *([("Engine build", f"{build['ms'] / 1000:.1f} s")] if build else []),
        ("Model load", f"{_number(summary['load_ms']['median'])} ms"),
        ("First inference", f"{_number((summary['first_inference_ms'] or {}).get('median'))} ms"),
        ("Errors", f"{summary['errors']['count']} of {summary['errors']['total']}"),
        ("CPU", f"{resources['cpu']['cores_used']:.1f} cores"),
        ("Peak memory", f"{_number(resources['memory']['peak_mb'])} MB"),
    ]
    if resources["gpu"] and resources["gpu"]["utilization_mean_pct"] is not None:
        lines.append(("GPU", f"{resources['gpu']['utilization_mean_pct']:.0f}% (whole device)"))
    hottest = [r["temperature_max_c"] for r in resources.values() if r and "temperature_max_c" in r]
    if known := [t for t in hottest if t is not None]:
        lines.append(("Temperature", f"{max(known):.0f} °C at most"))
    for label, value in lines:
        out.print(f"{label:<16}{value}", highlight=False)
    for warning in summary["warnings"]:
        out.print(f"[yellow]Note:[/] {warning['message']}", highlight=False)


def _print_model(model: ModelRecord) -> None:
    out.print(f"[bold]{model.label}[/] ({model.id})", highlight=False)
    out.print(f"SHA-256  {model.sha256}", highlight=False)
    for role, specs in (("Input", model.inputs), ("Output", model.outputs)):
        for s in specs:
            shape = "unknown" if s.shape is None else f"[{', '.join(map(str, s.shape))}]"
            out.print(f"{role:<8} {s.name}: {s.dtype} {shape}", highlight=False, markup=False)
    for check in model.checks:
        if check.ok:
            out.print(f"{check.backend:<8} [green]works[/]", highlight=False)
            for device, count in check.placement.items():
                kinds = check.operators.get(device, {})
                shown = ", ".join(f"{n} {kind}" for kind, n in list(kinds.items())[:6])
                more = ", ..." if len(kinds) > 6 else ""
                unit = "layers" if device == "TensorRT" else "nodes"
                text = f"{'':<8} {count} {unit} on {device}: {shown}{more}"
                out.print(text, highlight=False, markup=False)
            if check.cpu_difference is not None:
                text = f"{'':<8} results differ from the CPU by {check.cpu_difference:.2%}"
                out.print(text, highlight=False)
        else:
            message = escape(check.message)
            out.print(f"{check.backend:<8} [red]failed[/]: {message}", highlight=False)


def _print_json(value: Any) -> None:
    sys.stdout.write(json.dumps(value, indent=2) + "\n")


def _number(value: float | None) -> str:
    if value is None:
        return ""
    return (
        f"{value:,.0f}"
        if abs(value) >= 1000
        else f"{value:.3g}"
        if abs(value) < 1
        else f"{value:.2f}"
    )


def _size(size: int) -> str:
    return f"{size / 1024**2:.1f} MB" if size >= 1024**2 else f"{size / 1024:.0f} KB"


if __name__ == "__main__":
    app()
