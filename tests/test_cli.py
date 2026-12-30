"""The commands as a CI job would use them."""

import json
import threading
import time

import builders as b
import pytest
from typer.testing import CliRunner

from edgegauge import cli
from edgegauge.service import Executor, Service
from edgegauge.settings import Settings

FAST = ["--warmup", "1", "--iterations", "20", "--rounds", "2"]


@pytest.fixture
def run(tmp_path, monkeypatch, cpu_environment):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EDGEGAUGE_LOCK_FILE", str(tmp_path / "lock"))
    monkeypatch.setattr(Service, "environment", lambda *_, **__: cpu_environment)

    def invoke(*args, data="data"):
        options = ["--data-dir", str(tmp_path / data)] if data else []
        return CliRunner().invoke(cli.app, [*options, *map(str, args)])

    return invoke


@pytest.fixture
def files(tmp_path):
    def save(name, model):
        path = tmp_path / name
        path.write_bytes(model.SerializeToString())
        return path

    return save


def test_add_run_export_and_reproduce_elsewhere(run, files, tmp_path):
    model = files("net.onnx", b.tokens())
    assert run("models", "add", model).exit_code == cli.EXIT_ERROR
    assert run("models", "add", model, "--dim", "sequence=8").exit_code == 0
    done = run("run", "net", *FAST, "--json")
    assert done.exit_code == 0
    record = json.loads(done.stdout)
    assert record["summary"]["samples"] == 40

    export = tmp_path / "run.json"
    assert run("runs", "export", record["id"], "-o", export).exit_code == 0
    # Another data directory stands in for another machine.
    assert "Pass its file with --model" in run("reproduce", export, data="other").stderr
    again = run("reproduce", export, "--model", model, data="other")
    assert again.exit_code == 0, again.output
    assert "Same input data: yes" in again.stdout


def test_reproduce_refuses_another_file(run, files, tmp_path):
    run("models", "add", files("net.onnx", b.linear()))
    record = json.loads(run("run", "net", *FAST, "--json").stdout)
    run("runs", "export", record["id"], "-o", tmp_path / "run.json")
    other = files("other.onnx", b.linear(scale=9.0))
    result = run("reproduce", tmp_path / "run.json", "--model", other, data="other")
    assert result.exit_code == cli.EXIT_ERROR
    assert "is not the file used in that run" in result.stderr.replace("\n", " ")


def test_gate_fails_on_a_clear_slowdown_only(run, files, tmp_path):
    small, large = files("a.onnx", b.slow(repeats=2)), files("b.onnx", b.slow(repeats=30))
    report = tmp_path / "report.json"
    slower = run("gate", small, large, *FAST, "--rounds", 3, "--output", report, data=None)
    assert slower.exit_code == cli.EXIT_REGRESSION, slower.output
    assert json.loads(report.read_text())["candidates"][0]["verdict"] == "regression"
    assert run("gate", large, small, *FAST, data=None).exit_code == 0


def test_gate_uses_the_dimensions_of_this_call(run, files, tmp_path):
    model, report = files("a.onnx", b.tokens()), tmp_path / "report.json"
    for size in (8, 64):
        done = run("gate", model, model, *FAST, "--dim", f"sequence={size}", "--output", report)
        assert done.exit_code in (0, cli.EXIT_REGRESSION), done.output
        assert json.loads(report.read_text())["baseline"]["config"]["dims"] == {"sequence": size}


def test_gate_alternates_even_next_to_a_server(run, files, tmp_path, monkeypatch):
    first, second = files("a.onnx", b.linear(scale=2.0)), files("b.onnx", b.linear(scale=3.0))
    settings = Settings(data_dir=tmp_path / "data", lock_file=tmp_path / "lock")
    executor = Executor(Service(settings))
    executor.start()
    stop = threading.Event()

    def poll_quickly():
        while not stop.wait(0.01):
            executor.wake()

    register = cli._register

    def register_late(*args):
        time.sleep(0.4)  # Enough for the server to take a baseline that is already waiting.
        return register(*args)

    monkeypatch.setattr(cli, "_register", register_late)
    threading.Thread(target=poll_quickly, daemon=True).start()
    try:
        report = tmp_path / "report.json"
        assert run("gate", first, second, *FAST, "--output", report).exit_code in (0, 1)
    finally:
        stop.set()
        executor.close()
    result = json.loads(report.read_text())
    assert result["candidates"][0]["run"]["started_at"] < result["baseline"]["finished_at"]


def test_reproduce_refuses_exports_with_another_meaning(run, tmp_path):
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"format": "edgegauge-run", "format_version": 1, "run": {}}))
    result = run("reproduce", old)
    assert result.exit_code == cli.EXIT_ERROR
    assert "incompatible" in result.stderr


def test_reproduce_keeps_input_ranges(run, files, tmp_path):
    # Bytes from 0 to 255 are the default, but this table has only 100 rows.
    lookup = b.tokens()
    lookup.graph.input[0].type.tensor_type.elem_type = b.TensorProto.INT32
    model = files("net.onnx", lookup)
    options = ["--dim", "sequence=4", "--input-range", "ids=90:100"]
    assert run("models", "add", model, *options).exit_code == 0
    record = json.loads(run("run", "net", *FAST, "--json").stdout)
    run("runs", "export", record["id"], "-o", tmp_path / "run.json")
    again = run("reproduce", tmp_path / "run.json", "--model", model, data="other")
    assert "Same input data: yes" in again.stdout, again.output


def test_errors_have_their_own_exit_code(run, files, tmp_path):
    broken = files("broken.onnx", b.linear())
    broken.write_bytes(b"nothing")
    assert run("gate", broken, broken, data=None).exit_code == cli.EXIT_ERROR
    assert run("gate", tmp_path, tmp_path, data=None).exit_code == cli.EXIT_ERROR
    # Square brackets are markup for the terminal library.
    odd = b.model(
        [b.helper.make_node("Identity", ["[/x]"], ["y"])],
        [b.value("[/x]", b.TensorProto.STRING, [1])],
        [b.value("y", b.TensorProto.STRING, [1])],
    )
    refused = run("gate", files("odd.onnx", odd), broken, data=None)
    assert refused.exit_code == cli.EXIT_ERROR
    assert "[/x]" in refused.stderr
    assert run("run", "missing").exit_code == cli.EXIT_ERROR
    assert run("runs", "show", "missing").exit_code == cli.EXIT_ERROR


def test_a_file_in_the_folder_cannot_open_the_server(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    lines = ["EDGEGAUGE_PORT=9000", "EDGEGAUGE_ALLOW_REMOTE=true", "EDGEGAUGE_ALLOWED_HOSTS=evil"]
    (tmp_path / ".env").write_text("\n".join(lines))
    settings = Settings()
    assert settings.port == 9000
    assert not settings.allow_remote
    assert "evil" not in settings.allowed_host_set
    monkeypatch.setenv("EDGEGAUGE_ALLOW_REMOTE", "true")
    assert Settings().allow_remote


def test_server_does_not_open_to_the_network_by_accident(run):
    result = run("serve", "--host", "0.0.0.0")
    assert result.exit_code == cli.EXIT_ERROR
    assert "EDGEGAUGE_ALLOW_REMOTE" in result.stderr
