# Command line, CI and API

## Command line

The commands use the same data as the web interface. They work while a server is running and without one.

```console
$ edgegauge env                                   # this machine, and which backends work
$ edgegauge models add model.onnx --name detector --version 2
$ edgegauge models add bert.onnx --dim sequence=128 --input-range input_ids=0:30522
$ edgegauge run detector:2 --backend cuda --batch-size 8 --rounds 5
$ edgegauge run detector:2 --backend tensorrt     # builds the engine first, which takes a while
$ edgegauge runs list
$ edgegauge compare BASELINE_RUN CANDIDATE_RUN --max-p50 5
$ edgegauge runs export RUN -o result.json        # or .csv for the raw samples
```

`edgegauge COMMAND --help` lists all options. Most commands accept `--json`.

A model whose first axis is dynamic can be measured with any batch size. For a fixed input, the batch size only says how many items one inference counts as: 1, or the size of the first axis. Other dynamic dimensions need `--dim`. Integer inputs get the values 0 and 1 unless `--input-range` says otherwise, since larger ids may not exist in the model.

**TensorRT** takes its precision from the model file. For 16 bits convert the model, for 8 bits quantize it in the QDQ format with zero points of 0. [`examples/convert_models.py`](../examples/convert_models.py) does both. `--threads` and `--optimization` are settings of ONNX Runtime and are refused here.

`edgegauge models show MODEL` lists which operators run on which device, and why a backend refused the model.

### Repeat a result

`edgegauge runs rerun RUN` measures again with the same settings. On another machine, use the exported file:

```console
$ edgegauge reproduce result.json --model model.onnx
```

This checks the SHA-256 of the model, creates the same input data and shows both results. With another machine it lists the numbers without a verdict.

## Gate a model in CI

`gate` measures two files side by side in one job. The baseline is measured again each time, so nothing has to be stored and different CI machines do not matter.

```console
$ edgegauge gate released.onnx candidate.onnx --max-p50 15 --output report.json
```

| Exit code | Meaning |
|---|---|
| 0 | Within the limits, or better |
| 1 | Regression. With `--strict` also when a slowdown is likely but unclear |
| 2 | Not measured: broken model, wrong option, failed run |

```yaml
- uses: astral-sh/setup-uv@v10
- run: git clone --depth 1 https://github.com/OWNER/edgegauge && uv sync --project edgegauge --extra cpu
- run: uv run --project edgegauge edgegauge gate released.onnx candidate.onnx --rounds 7 --output report.json
```

Shared CI machines are noisy. Start with limits of 15 to 20% and at least five rounds.

## API

The base path is `/api/v1`. [`openapi.json`](openapi.json) describes every field.

| Request | Purpose |
|---|---|
| `GET /environment` | Hardware, versions, usable backends, limits |
| `POST /environment/refresh` | Detect again |
| `GET /models`, `GET /models/{model}` | List or read. `{model}` is an id, `name:version` or `name` |
| `POST /models` | Upload: form fields `file`, `name`, `version`, optional `dims` and `input_ranges` as JSON |
| `DELETE /models/{model}` | Delete with all runs |
| `POST /runs` | Queue a benchmark: `{"model": …, "config": {…}}` |
| `GET /runs`, `GET /runs/{id}` | List (filter with `model_id`, `status`) or read, with progress while it runs |
| `POST /runs/{id}/cancel`, `POST /runs/{id}/rerun` | Stop, or measure again |
| `DELETE /runs/{id}` | Delete a finished run |
| `GET /runs/{id}/samples.csv` | Every measured inference and end-to-end request |
| `GET /runs/{id}/chart` | The same data prepared for drawing |
| `GET /runs/{id}/export.json` | Settings, environment, summary and samples in one file |
| `GET /runs/export.csv` | One line per run |
| `GET /compare?baseline=…&candidate=…` | Up to 10 candidates. Limits: `p50_pct`, `p95_pct`, `throughput_pct`, `memory_pct` |

```console
$ curl -F file=@model.onnx -F name=detector -F version=2 http://127.0.0.1:8765/api/v1/models
$ curl http://127.0.0.1:8765/api/v1/runs -H 'content-type: application/json' \
    -d '{"model": "detector:2", "config": {"backend": "cpu", "batch_size": 4, "rounds": 5}}'
$ curl http://127.0.0.1:8765/api/v1/runs/RUN
```

Every error has the same form. Programs should read `code`, people `message`:

```json
{"error": {"code": "dimension_required", "message": "This model has dynamic dimensions that need a size: sequence.", "details": {"dims": ["sequence"]}}}
```

[`examples/demo.py`](../examples/demo.py) is a complete client in standard Python.
