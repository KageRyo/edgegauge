"""The web interface against a real server, a real browser and real benchmarks."""

import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.request

import builders as b
import pytest

playwright = pytest.importorskip("playwright.sync_api")
expect = playwright.expect

pytestmark = pytest.mark.browser


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("web")


@pytest.fixture(scope="module")
def server(folder):
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    env = {
        **os.environ,
        "EDGEGAUGE_DATA_DIR": str(folder / "data"),
        "EDGEGAUGE_LOCK_FILE": str(folder / "lock"),
        "CUDA_VISIBLE_DEVICES": "-1",
    }
    command = [sys.executable, "-m", "edgegauge.cli", "serve", "--port", str(port)]
    process = subprocess.Popen(command, env=env, cwd=folder)
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            urllib.request.urlopen(f"{url}/api/v1/environment", timeout=30)
            break
        except OSError:
            time.sleep(0.1)
    yield url
    process.terminate()
    process.wait(timeout=20)


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        made = p.chromium.launch()
        yield made
        made.close()


@pytest.fixture
def page(browser, server):
    made = browser.new_page(base_url=server)
    problems = []
    made.on("pageerror", lambda e: problems.append(str(e)))
    # Refused requests are expected in these tests. Everything else in the console is a bug.
    made.on(
        "console",
        lambda m: (
            problems.append(m.text)
            if m.type == "error" and "Failed to load resource" not in m.text
            else None
        ),
    )
    yield made
    made.close()
    assert problems == []


@pytest.fixture
def files(tmp_path):
    def save(name, model):
        path = tmp_path / name
        path.write_bytes(model if isinstance(model, bytes) else model.SerializeToString())
        return path

    return save


def add_model(page, path, version, name="net"):
    page.goto("/#/models")
    expect(page.get_by_role("heading", name="Models")).to_be_visible()
    file = page.get_by_label("ONNX file")
    button = page.get_by_role("button", name="Add model")
    expect(file.or_(button).first).to_be_visible()
    if not file.is_visible():
        button.click()
    file.set_input_files(path)
    page.get_by_label("Name", exact=True).fill(name)
    page.get_by_label("Version", exact=True).fill(version)
    button.click()


def measure(page, iterations="60"):
    page.get_by_label("Iterations").fill(iterations)
    page.get_by_label("Rounds").fill("2")
    page.get_by_role("button", name="Start benchmark").click()
    page.wait_for_url(re.compile("#/runs/"))


def test_first_visit_to_comparison(page, files):
    page.goto("/")
    expect(page.get_by_text("Add an ONNX file to start.")).to_be_visible()

    add_model(page, files("broken.onnx", b"not a model"), "1")
    expect(page.get_by_role("alert")).to_contain_text("not a readable ONNX model")

    # A model with a dynamic dimension: the form asks for its size and then continues.
    add_model(page, files("tokens.onnx", b.tokens()), "1", name="tokens")
    page.get_by_label("sequence").fill("8")
    page.get_by_role("button", name="Add model").click()
    expect(page.get_by_role("heading", name="tokens:1")).to_be_visible()

    # Without a GPU the option is visible, disabled and explained.
    cuda = page.get_by_role("radio", name="CUDA (not available)")
    expect(cuda).to_be_disabled()

    for version, scale in (("1", 2.0), ("2", 3.0)):
        add_model(page, files("net.onnx", b.linear(("batch", 64), scale=scale)), version)
        expect(page.get_by_role("heading", name=f"net:{version}")).to_be_visible()
        measure(page)
        expect(page.get_by_text("Completed")).to_be_visible(timeout=30_000)
        expect(page.get_by_role("heading", name="Latency distribution")).to_be_visible()

    with page.expect_download() as download:
        page.get_by_role("link", name="Full JSON").click()
    exported = json.loads(download.value.path().read_text())
    assert len(exported["samples"]) == 240

    page.goto("/#/runs")
    boxes = page.get_by_role("checkbox")
    expect(boxes).to_have_count(2)
    for i in range(2):
        boxes.nth(i).check()
    expect(page.get_by_role("status")).to_contain_text("2 of 4 selected. Baseline: net:2 on CPU")
    page.get_by_role("button", name="Compare 2 runs").click()
    expect(page.get_by_role("heading", name="Compare 2 runs")).to_be_visible()
    expect(page.get_by_role("link", name="net:1")).to_be_visible()
    # Values, change, limit, result and rounds of a metric stand in one table.
    metric = page.locator("table.compare tbody").first
    expect(metric).to_contain_text("Inference p50")
    expect(metric.locator("tr")).to_have_count(2)
    expect(metric.locator("tr").nth(1)).to_contain_text(re.compile(r"\d ms"))
    expect(metric.get_by_role("img").nth(1)).to_have_attribute(
        "aria-label", re.compile("Rounds: .+, ")
    )

    # Changing a limit asks the server again, and the result changes with it.
    with page.expect_response(re.compile("p50_pct=250")):
        page.get_by_label("p50 may rise by %").fill("250")
    expect(metric).to_contain_text("Within the limit")

    page.get_by_role("button", name="Set as baseline").first.click()
    expect(page.locator("table").first.locator("tbody tr").first).to_contain_text("net:1")

    page.set_viewport_size({"width": 360, "height": 700})
    links = [page.url, page.get_by_role("link", name="net:1").get_attribute("href"), "#/runs"]
    links.append(page.evaluate("fetch('/api/v1/models/net:1').then((r) => r.json())")["id"])
    links[-1] = f"#/models/{links[-1]}"
    for link in links:
        page.goto(link if link.startswith("http") else f"/{link}")
        expect(page.locator("table").first).to_be_visible()
        # Charts follow the new width a moment later.
        page.wait_for_function("document.documentElement.scrollWidth <= innerWidth", timeout=3000)


def test_runs_of_a_jetson_and_of_older_versions_are_readable(page, files, folder):
    add_model(page, files("board.onnx", b.linear()), "1", name="board")
    expect(page.get_by_role("heading", name="board:1")).to_be_visible()
    measure(page)
    expect(page.get_by_text("Completed")).to_be_visible(timeout=30_000)
    ident = page.url.rsplit("/", 1)[1]
    expect(page.get_by_text("Engine build")).to_have_count(0)

    def rewrite(change):
        db = sqlite3.connect(folder / "data" / "edgegauge.db")
        columns = ("config", "summary", "environment")
        row = db.execute(f"SELECT {', '.join(columns)} FROM runs WHERE id = ?", (ident,)).fetchone()
        values = [json.loads(text) for text in row]
        change(*values)
        db.execute(
            "UPDATE runs SET config = ?, summary = ?, environment = ? WHERE id = ?",
            (*map(json.dumps, values), ident),
        )
        db.commit()
        db.close()
        page.reload()

    def as_on_a_jetson(config, summary, environment):
        config["backend"] = "tensorrt"
        summary["build"] = {"ms": 74_000, "engine_mb": 13.9, "peak_memory_mb": 1205}
        summary["resources"]["cpu"]["temperature_max_c"] = 55.0
        summary["resources"]["gpu"] = dict.fromkeys(
            ("memory_before_mb", "memory_peak_mb", "power_mean_w", "utilization_max_pct")
        ) | {"utilization_mean_pct": 95.7, "clock_mean_mhz": 921.6, "temperature_max_c": 53.5}
        environment["power_mode"] = "MAXN"

    rewrite(as_on_a_jetson)
    figures = page.locator(".figures")
    expect(figures.get_by_role("row", name="Engine build")).to_contain_text("74.0s")
    expect(figures).to_contain_text("whole device, at 922 MHz")
    expect(figures.get_by_role("row", name="Temperature")).to_contain_text("55.0°C")
    for missing in ("GPU memory", "GPU power"):
        expect(figures.get_by_text(missing)).to_have_count(0)
    expect(page.get_by_text("MAXN")).to_be_visible()
    expect(page.get_by_text("Graph optimization")).to_have_count(0)
    # TensorRT would refuse both settings of ONNX Runtime.
    expect(page.get_by_text("--backend tensorrt")).not_to_contain_text("--threads")

    def as_from_an_older_version(config, summary, environment):
        config["backend"] = "cuda"
        del summary["build"], environment["power_mode"]
        for backend in environment["backends"]:
            backend.pop("version", None)
        del summary["resources"]["cpu"]["temperature_max_c"]
        for field in ("clock_mean_mhz", "temperature_max_c", "power_mean_w"):
            del summary["resources"]["gpu"][field]

    rewrite(as_from_an_older_version)
    expect(figures.get_by_role("row", name="GPU load")).to_be_visible()
    expect(figures.get_by_text("Temperature")).to_have_count(0)


def test_cancel_and_delete(page, files):
    add_model(page, files("slow.onnx", b.slow()), "1", name="slow")
    expect(page.get_by_role("heading", name="slow:1")).to_be_visible()
    measure(page, "50000")
    expect(page.get_by_role("progressbar")).to_be_visible(timeout=15_000)
    page.get_by_role("button", name="Cancel run").click()
    expect(page.get_by_text("This run was cancelled.")).to_be_visible(timeout=15_000)
    page.on("dialog", lambda dialog: dialog.accept())
    page.get_by_role("button", name="Delete run").click()
    expect(page.get_by_role("heading", name="Runs")).to_be_visible()


def test_names_from_a_model_file_are_shown_as_text(page, files):
    model = b.linear((None, 4))
    model.producer_name = "<img src=x onerror=alert(1)>"
    add_model(page, files("odd.onnx", model), "1", name="odd")
    page.get_by_text("ONNX, IR version").click()
    expect(page.get_by_text("<img src=x onerror=alert(1)>")).to_be_visible()


def test_command_to_copy_leaves_out_unsafe_names(page):
    page.goto("/")
    script = """async (dims) => {
        const { command } = await import("/static/js/format.js");
        const config = { backend: "cpu", dims, input_ranges: {} };
        return command({ model_name: "net", model_version: "1", config });
    }"""
    assert "--dim sequence=8" in page.evaluate(script, {"sequence": 8})
    # Typical for exported language models, and two attempts to run something else.
    for name in ("past_sequence_length + 1", "n&calc&", "$(id)"):
        assert page.evaluate(script, {name: 8}) is None


def test_narrow_screen_does_not_scroll_sideways(page):
    page.set_viewport_size({"width": 360, "height": 700})
    for path in ("models", "runs", "compare", "machine"):
        page.goto(f"/#/{path}")
        expect(page.locator("h1")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), path


def test_long_messages_and_names_fit_on_a_narrow_screen(page, files):
    """An error of a runtime can be one long word, and so can a name."""
    add_model(page, files("long.onnx", b.linear()), "v" * 64, name="n" * 64)
    expect(page.get_by_role("button", name="Start benchmark")).to_be_visible()
    replace = "(all) => all.forEach((e) => (e.textContent = 'kENABLE_'.repeat(20)))"
    page.locator("small, p").evaluate_all(replace)
    page.set_viewport_size({"width": 360, "height": 700})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_the_focus_moves_to_a_new_page(page):
    page.goto("/#/models")
    page.get_by_role("link", name="This machine").press("Enter")
    expect(page.get_by_role("heading", name="This machine")).to_be_visible()
    expect(page.locator("main")).to_be_focused()


def rows(page):
    """The model names in the table of runs, from top to bottom"""
    cells = page.locator("table tbody tr td:nth-child(3)").all_inner_texts()
    return [c.strip() for c in cells]


def test_sorting_and_picking_runs(page, files):
    for version, size in (("1", 5), ("2", 60)):
        model = b.slow(repeats=size, size=300)
        add_model(page, files("sort.onnx", model), version, name="sort")
        measure(page, "20")
        expect(page.get_by_text("Completed")).to_be_visible(timeout=30_000)
    page.goto("/#/runs")
    # One run from each of two filters: the first stays picked when the filter changes.
    models = page.get_by_role("combobox", name="Model")
    for version in ("1", "2"):
        models.select_option(label=f"sort:{version}")
        page.get_by_role("checkbox", name=f"Compare sort:{version}").check()
        expect(page.locator("table tbody tr")).to_have_count(1)
    expect(page.get_by_role("status")).to_contain_text("2 of 4 selected. Baseline: sort:1")
    expect(page.get_by_role("button", name="Compare 2 runs")).to_be_enabled()
    page.get_by_role("button", name="Clear").click()
    models.select_option(label="All")
    p50 = page.get_by_role("columnheader", name="p50, ms")
    p50.get_by_role("button").click()
    expect(p50).to_have_attribute("aria-sort", "ascending")
    order = [name for name in rows(page) if name.startswith("sort")]
    assert order == ["sort:1", "sort:2"]
    p50.get_by_role("button").press("Enter")
    expect(p50).to_have_attribute("aria-sort", "descending")
    assert [name for name in rows(page) if name.startswith("sort")] == ["sort:2", "sort:1"]


def test_long_histories_say_what_is_shown(page, files):
    """Only the newest runs are loaded. A model with an older one must not look unmeasured."""
    add_model(page, files("old.onnx", b.linear()), "1", name="old")
    expect(page.get_by_role("heading", name="old:1")).to_be_visible()
    measure(page, "20")
    expect(page.get_by_text("Completed")).to_be_visible(timeout=30_000)
    # 2 rounds of 20, once for inference and once for end to end
    failed = page.get_by_role("row", name="Failed")
    expect(failed).to_contain_text("Of 80: 40 inference, 40 end to end")
    add_model(page, files("new.onnx", b.linear(scale=5.0)), "1", name="unmeasured")
    expect(page.get_by_role("heading", name="unmeasured:1")).to_be_visible()

    def newest(route):
        """Answer as if many newer runs of other models had pushed these ones out."""
        content = route.fetch().json()
        items = [r for r in content["items"] if r["model_name"] != "old"][:1]
        route.fulfill(json={**content, "items": items, "total": 350})

    page.route(re.compile(r"/runs\?limit=(100|200&)$"), newest)
    page.goto("/#/models")
    expect(page.get_by_role("row", name="Benchmark old:1")).to_contain_text("ms on CPU")
    expect(page.get_by_role("row", name="Benchmark unmeasured:1")).to_contain_text("Never")
    page.goto("/#/runs")
    expect(page.get_by_text(re.compile(r"Showing the newest \d of 350 runs"))).to_be_visible()
    expect(page.get_by_text("Filter by model or status to find older ones.")).to_be_visible()
    page.get_by_role("combobox", name="Model").select_option(label="old:1")
    expect(page.locator("table tbody tr")).to_have_count(1)
    expect(page.get_by_text("1 run.")).to_be_visible()


def test_missing_things_say_what_to_do(page):
    page.goto("/#/runs/unknown")
    expect(page.get_by_role("alert")).to_contain_text("unknown")
    expect(page.get_by_role("link", name="All runs")).to_be_visible()
    page.goto("/#/models/unknown")
    expect(page.get_by_role("link", name="All models")).to_be_visible()
    page.goto("/#/compare")
    page.get_by_role("link", name="Go to the runs").click()
    expect(page.get_by_role("heading", name="Runs")).to_be_visible()


def test_a_server_that_does_not_answer_can_be_asked_again(page):
    page.route("**/api/v1/models", lambda route: route.abort())
    page.goto("/#/models")
    expect(page.get_by_role("alert")).to_contain_text("does not answer")
    page.unroute("**/api/v1/models")
    page.get_by_role("button", name="Try again").click()
    expect(page.get_by_role("alert")).to_have_count(0)


def test_no_gpu_is_explained_where_it_matters(page):
    page.goto("/#/machine")
    cuda = page.get_by_role("row", name="ONNX Runtime CUDA")
    expect(cuda).to_contain_text("Not available")
    cuda.get_by_text("Reason").click()
    expect(cuda.locator("details p")).to_be_visible()
    expect(page.get_by_text("Benchmarks run on the CPU.")).to_be_visible()
