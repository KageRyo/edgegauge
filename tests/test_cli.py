"""The commands as a CI job would use them."""

import json

import builders as b
import pytest
from typer.testing import CliRunner

from edgegauge import cli
from edgegauge.service import Service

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


def test_errors_have_their_own_exit_code(run, files):
    broken = files("broken.onnx", b.linear())
    broken.write_bytes(b"nothing")
    assert run("gate", broken, broken, data=None).exit_code == cli.EXIT_ERROR
    assert run("run", "missing").exit_code == cli.EXIT_ERROR
    assert run("runs", "show", "missing").exit_code == cli.EXIT_ERROR


def test_server_does_not_open_to_the_network_by_accident(run):
    result = run("serve", "--host", "0.0.0.0")
    assert result.exit_code == cli.EXIT_ERROR
    assert "EDGEGAUGE_ALLOW_REMOTE" in result.stderr
