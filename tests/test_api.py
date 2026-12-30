"""The HTTP API from upload to export, and its protection against other websites."""

import csv
import io
import json
import time

import builders as b
import pytest
from fastapi.testclient import TestClient

from edgegauge.api import create_app

FAST = {"warmup": 1, "iterations": 20, "rounds": 2}


@pytest.fixture
def client(settings, cpu_environment):
    app = create_app(settings)
    app.state.service._environment = cpu_environment
    with TestClient(app, base_url="http://localhost") as made:
        yield made


def upload(client, model=None, name="net", version="1", **fields):
    content = (model or b.linear()).SerializeToString()
    data = {"name": name, "version": version, **fields}
    return client.post("/api/v1/models", data=data, files={"file": ("m.onnx", content)})


def wait(client, run_id, *states):
    states = states or ("completed", "failed", "cancelled")
    for _ in range(300):
        run = client.get(f"/api/v1/runs/{run_id}").json()
        if run["status"] in states:
            return run
        time.sleep(0.05)
    raise AssertionError(f"run stayed {run['status']}")


def start(client, model="net", **config):
    return client.post("/api/v1/runs", json={"model": model, "config": {**FAST, **config}})


def error(response):
    return response.status_code, response.json()["error"]["code"]


def test_register_measure_compare_export(client):
    assert upload(client, version="1").status_code == 201
    assert upload(client, version="1").status_code == 200
    assert upload(client, b.linear(scale=3.0), version="2").status_code == 201
    started = [start(client, f"net:{v}") for v in "12"]
    assert [r.status_code for r in started] == [202, 202]
    first, second = (wait(client, r.json()["id"]) for r in started)
    assert first["status"] == second["status"] == "completed"
    assert first["input_digest"] == second["input_digest"]

    query = {"baseline": first["id"], "candidate": second["id"], "p50_pct": 1000, "p95_pct": 1000}
    result = client.get("/api/v1/compare", params=query).json()
    assert result["thresholds"]["p50_pct"] == 1000
    assert result["candidates"][0]["changed"][0]["factor"] == "model"

    rows = list(
        csv.DictReader(io.StringIO(client.get(f"/api/v1/runs/{first['id']}/samples.csv").text))
    )
    assert [r["stage"] for r in rows] == ["inference"] * 40 + ["end_to_end"] * 40
    exported = client.get(f"/api/v1/runs/{first['id']}/export.json").json()
    assert exported["run"]["config"] == first["config"]
    # The table and the JSON file hold the same raw values.
    column = exported["sample_columns"].index("duration_ns")
    assert [int(r["duration_ns"]) for r in rows] == [s[column] for s in exported["samples"]]
    chart = client.get(f"/api/v1/runs/{first['id']}/chart").json()
    assert len(chart["samples"]) == 40

    table = list(csv.DictReader(io.StringIO(client.get("/api/v1/runs/export.csv").text)))
    assert {r["version"] for r in table} == {"1", "2"}
    assert client.get("/api/v1/runs", params={"limit": 1}).json()["total"] == 2


def test_cancel_a_running_benchmark(client):
    upload(client, b.slow())
    run = start(client, iterations=50_000, rounds=1).json()
    assert error(start(client, iterations=50_000, rounds=1)) == (409, "duplicate_run")
    wait(client, run["id"], "running")
    assert error(client.delete(f"/api/v1/runs/{run['id']}")) == (409, "run_active")
    assert client.post(f"/api/v1/runs/{run['id']}/cancel").status_code == 200
    assert wait(client, run["id"])["status"] == "cancelled"
    assert client.delete(f"/api/v1/runs/{run['id']}").status_code == 204


def test_stopping_the_server_closes_the_active_run(settings, cpu_environment):
    app = create_app(settings)
    app.state.service._environment = cpu_environment
    with TestClient(app, base_url="http://localhost") as client:
        upload(client, b.slow())
        run = start(client, iterations=50_000, rounds=1).json()
        wait(client, run["id"], "running")
    assert app.state.service.store.get_run(run["id"]).error_code == "interrupted"


def test_csv_names_the_runtime_that_was_used(client):
    upload(client)
    wait(client, start(client).json()["id"])
    row = next(csv.DictReader(io.StringIO(client.get("/api/v1/runs/export.csv").text)))
    assert row["runtime"].startswith("ONNX Runtime 1.")
    assert (row["graph_optimization"], row["engine_build_ms"]) == ("all", "")


def test_problems_have_a_code_and_a_message(client):
    assert error(client.get("/api/v1/runs/nope")) == (404, "not_found")
    assert error(client.get("/api/v1/nope")) == (404, "http_error")
    assert error(start(client, "nope")) == (404, "not_found")
    response = upload(client, b.tokens())
    assert error(response) == (422, "dimension_required")
    assert response.json()["error"]["details"]["dims"] == ["sequence"]
    assert upload(client, b.tokens(), dims='{"sequence": 8}').status_code == 201
    assert error(upload(client, dims="[1]")) == (422, "invalid_request")
    assert error(start(client, iterations=0)) == (422, "invalid_request")
    assert error(start(client, iterations=100_000, rounds=10)) == (422, "invalid_request")
    assert error(start(client, unknown=1)) == (422, "invalid_request")
    reversed_range = upload(client, version="2", input_ranges='{"x": [5, 1]}')
    assert error(reversed_range) == (422, "invalid_range")


def test_numbers_that_json_cannot_store_do_not_break_the_run_list(client):
    upload(client, input_ranges="{}")
    body = '{"model": "net", "config": {"input_ranges": {"x": [0, 1e999]}}}'
    kind = {"content-type": "application/json"}
    assert error(client.post("/api/v1/runs", content=body, headers=kind)) == (
        422,
        "invalid_request",
    )
    assert error(upload(client, version="2", input_ranges='{"x": [0, 1e999]}'))[0] == 422
    assert client.get("/api/v1/runs").status_code == 200


def test_odd_requests_get_an_answer_and_not_a_crash(client):
    kind = {"content-type": "application/json"}
    lone_surrogate = client.post("/api/v1/runs", content='{"model": "\\ud800"}', headers=kind)
    assert error(lone_surrogate) == (422, "invalid_request")
    assert error(client.get("/api/v1/runs?offset=99999999999999999999")) == (422, "invalid_request")
    assert error(upload(client, b.linear([2**62] * 20))) == (422, "input_too_large")
    broken = {"origin": "http://["}
    assert error(client.post("/api/v1/runs/x/cancel", headers=broken)) == (403, "cross_origin")
    # Only a model may be large. JSON takes many times its size in memory.
    big = "[" + "[]," * 700_000 + "[]]"
    assert error(client.post("/api/v1/runs", content=big, headers=kind)) == (
        413,
        "request_too_large",
    )


def test_other_websites_cannot_use_the_api(client):
    evil = {"origin": "http://evil.example"}
    assert error(client.post("/api/v1/runs/x/cancel", headers=evil)) == (403, "cross_origin")
    assert error(
        client.post("/api/v1/runs/x/cancel", headers={"sec-fetch-site": "cross-site"})
    ) == (
        403,
        "cross_origin",
    )
    # Reading is refused as well when the browser says that another site asks.
    elsewhere = {"sec-fetch-site": "same-site"}
    assert error(client.get("/api/v1/runs", headers=elsewhere)) == (403, "cross_origin")
    own = {"origin": "http://localhost", "sec-fetch-site": "same-origin"}
    assert error(client.post("/api/v1/runs/x/cancel", headers=own)) == (404, "not_found")
    # DNS rebinding: the attacker's own name points to 127.0.0.1.
    assert error(client.get("/api/v1/runs", headers={"host": "evil.example"})) == (
        403,
        "host_not_allowed",
    )
    assert client.get("/api/v1/health", headers={"host": "[::1]:8765"}).status_code == 200


def test_large_uploads_are_stopped_with_and_without_a_length(settings, cpu_environment):
    settings.max_model_mb = 1
    app = create_app(settings)
    app.state.service._environment = cpu_environment
    kind = {"content-type": "multipart/form-data; boundary=x"}
    part = b'--x\r\nContent-Disposition: form-data; name="file"; filename="m"\r\n\r\n'

    def chunks():
        yield part
        for _ in range(5):
            yield b"0" * 1024 * 1024

    with TestClient(app, base_url="http://localhost") as client:
        whole = client.post("/api/v1/models", content=b"".join(chunks()), headers=kind)
        streamed = client.post("/api/v1/models", content=chunks(), headers=kind)
    assert error(whole) == error(streamed) == (413, "request_too_large")


def test_pages_and_files_carry_a_content_policy(client):
    page = client.get("/")
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/static/js/app.js").status_code == 200
    assert client.get("/static/../api.py").status_code == 404


def test_documented_paths_match_the_application(client):
    """docs/openapi.json is written by hand-run script; this keeps it from going stale."""
    from pathlib import Path

    saved = Path(__file__).parent.parent / "docs" / "openapi.json"
    assert json.loads(saved.read_text()) == client.get("/api/openapi.json").json()
