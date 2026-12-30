import { html, useState } from "../../vendor/htm-preact.js";
import { request, useAction, useResource } from "../api.js";
import { Histogram, ResourceLine, Sequence } from "../charts.js";
import { BACKENDS, command, megabytes, number, percent, plural, sameAsCpu, when } from "../format.js";
import { go, Icon, Loading, Notice, Operators, Placement, Problem, Scroll, Status } from "../parts.js";

const isActive = (run) => run.status === "queued" || run.status === "running";

export function RunPage({ id }) {
  const { data: run, error, reload } = useResource(`/runs/${id}`, (r) => (isActive(r) ? 700 : 0));
  const [act, action] = useAction(async (name) => {
    if (name === "rerun") {
      go(`/runs/${(await request("POST", `/runs/${id}/rerun`)).id}`);
    } else if (name === "cancel") {
      await request("POST", `/runs/${id}/cancel`);
      await reload();
    } else if (confirm("Delete this run and its samples?")) {
      await request("DELETE", `/runs/${id}`);
      go("/runs");
    }
  });
  if (!run)
    return html`<div class="stack">
      <h1>Run</h1>
      ${error ? html`<${Problem} error=${error} retry=${reload} /><p><a href="#/runs">All runs</a></p>` : html`<${Loading} />`}
    </div>`;
  const c = run.config;
  const e = run.environment;
  const device = c.backend === "cpu" ? e?.cpu : e?.gpu?.name;
  return html`
    <div class="stack">
      <div class="head">
        <div class="stack-s" style=${{ gap: "2px" }}>
          <h1><a href=${`#/models/${run.model_id}`}>${run.model_name}:${run.model_version}</a> on ${BACKENDS[c.backend] ?? c.backend}</h1>
          <div class="row">
            <${Status} run=${run} />
            <span class="mono quiet">${run.id}</span>
            <span class="quiet">${when(run.finished_at ?? run.created_at)}</span>
          </div>
          <p>
            Batch ${c.batch_size}, ${plural(c.concurrency, "client")}, ${plural(c.rounds, "round")} of
            ${" "}${plural(c.iterations, "inference")}, ${c.warmup} warm-up${device && html`<span class="quiet">, ${device}</span>`}
          </p>
        </div>
        <div class="row">
          ${isActive(run)
            ? html`<button class="danger" onClick=${() => act("cancel")} disabled=${action.busy || run.cancel_requested}>
                Cancel run
              </button>`
            : html`
                ${run.status === "completed" &&
                html`
                  <a class="button" href=${`/api/v1/runs/${id}/samples.csv`} download>Samples CSV</a>
                  <a class="button" href=${`/api/v1/runs/${id}/export.json`} download>Full JSON</a>
                `}
                <button class="danger" onClick=${() => act("delete")} disabled=${action.busy}>Delete run</button>
                <button class="primary" onClick=${() => act("rerun")} disabled=${action.busy}>Run again</button>
              `}
        </div>
      </div>
      <${Problem} error=${action.error ?? error} />
      ${isActive(run) && html`<${Progress} run=${run} />`}
      ${run.status === "failed" &&
      html`<${Notice} kind="error">
        <p class="row"><span class="bad"><${Icon} name="cross" /></span><b>The run did not finish.</b></p>
        <p class="measure">${run.error_message}</p>
        <p><a href=${`#/models/${run.model_id}`}>Change the settings</a></p>
      <//>`}
      ${run.status === "cancelled" && html`<${Notice}>This run was cancelled. Its partial results were not kept.<//>`}
      ${run.summary && html`<${Results} run=${run} />`}
      <${Setup} run=${run} />
    </div>
  `;
}

const PHASES = {
  starting: "Starting a new process",
  preparing: "Creating the input data",
  building: "Building the engine for this GPU",
  checking: "Comparing one result with the CPU",
  loading: "Loading the model",
  warmup: "Warming up",
  measuring: "Measuring inference",
  end_to_end: "Measuring end to end",
  finishing: "Collecting the samples",
};

function Progress({ run }) {
  const p = run.progress;
  if (!p)
    return html`<${Notice}>
      ${run.status === "queued" ? "Waiting for the runs before it. Only one benchmark runs at a time." : "Starting."}
    <//>`;
  return html`
    <div class="box inside stack-s" role="status">
      <p>${PHASES[p.phase] ?? p.phase}${!["building", "checking"].includes(p.phase) && `, round ${p.round} of ${p.rounds}`}</p>
      <div class="progress" role="progressbar" aria-valuenow=${p.percent} aria-valuemin="0" aria-valuemax="100">
        <div style=${{ width: `${p.percent}%` }}></div>
      </div>
    </div>
  `;
}

const known = (value) => Number.isFinite(value);

/** Both stages are measured, each with the same number of inferences. */
function measured({ samples, errors }) {
  const count = (n) => n.toLocaleString("en-US");
  return `${count(errors.total)}: ${count(samples)} inference, ${count(errors.total - samples)} end to end`;
}

/** Every number of a run, as rows with a name, its conditions and what was measured */
function measurements(s) {
  const { inference, end_to_end: total } = s.latency_ms;
  const { cpu, memory, gpu } = s.resources;
  const hottest = Math.max(...[cpu, gpu].map((r) => r?.temperature_max_c).filter(known));
  const spread = (l) => ({ min: l?.min, typical: l?.p50, p95: l?.p95, p99: l?.p99, max: l?.max });
  const middle = (l) => ({ min: l.min, typical: l.median, max: l.max });
  const device = `Mean, whole device${gpu?.clock_mean_mhz ? `, at ${number(gpu.clock_mean_mhz)} MHz` : ""}`;
  return [
    ["Time", [
      s.build && { name: "Engine build", note: `Once per run, ${number(s.build.engine_mb)} MB`, unit: "s", typical: s.build.ms / 1000 },
      { name: "Model load", note: "Once per round", unit: "ms", ...middle(s.load_ms) },
      s.first_inference_ms && { name: "First inference", note: "Once per round, before warm-up", unit: "ms", ...middle(s.first_inference_ms) },
      { name: "Inference", note: "After warm-up, the call into the runtime", unit: "ms", main: true, ...spread(inference) },
      { name: "End to end", note: "Inference with decoding and encoding", unit: "ms", ...spread(total) },
    ]],
    ["Throughput and errors", [
      { name: "Inference", note: "Items, all clients together", unit: "items/s", typical: s.throughput.items_per_second },
      { name: "End to end", note: "Items, all clients together", unit: "items/s", typical: s.throughput.end_to_end_items_per_second },
      { name: "Failed", note: `Of ${measured(s)}`, unit: "", typical: s.errors.count },
    ]],
    ["Resources during inference", [
      { name: "CPU", note: `Mean, ${percent(cpu.utilization_pct)} of this machine`, unit: "cores", typical: cpu.cores_used },
      { name: "Process memory", note: `Peak, ${number(memory.before_load_mb)} MB before loading`, unit: "MB", typical: memory.peak_mb },
      gpu && { name: "GPU load", note: device, unit: "%", typical: gpu.utilization_mean_pct, max: gpu.utilization_max_pct },
      known(gpu?.memory_peak_mb) && {
        name: "GPU memory",
        note: `Peak, whole device, ${number(gpu.memory_before_mb)} MB before`,
        unit: "MB",
        typical: gpu.memory_peak_mb,
      },
      known(gpu?.power_mean_w) && { name: "GPU power", note: "Mean, whole device", unit: "W", typical: gpu.power_mean_w },
      known(hottest) && { name: "Temperature", note: "Highest, CPU or GPU", unit: "°C", typical: hottest },
    ]],
  ].map(([title, rows]) => [title, rows.filter(Boolean)]);
}

const cell = (value) => (known(value) ? number(value) : "");

function Measurements({ run }) {
  const s = run.summary;
  const gpu = run.config.backend !== "cpu";
  const l = s.latency_ms.inference;
  const strap = [
    ["p50", l.p50, "ms"],
    ["p95", l.p95, "ms"],
    ["p99", l.p99, "ms"],
    ["Throughput", s.throughput.items_per_second, "items/s"],
    ["Peak memory", s.resources.memory.peak_mb, "MB"],
  ];
  return html`
    <section class="box figures">
      <dl class="strap">
        ${strap.map(([name, value, unit]) => html`<div><dt>${name}</dt><dd>${number(value)} <small>${unit}</small></dd></div>`)}
      </dl>
      <${Scroll} label="Measurements">
        <table>
          <thead>
            <tr>
              <th>Measurement</th>
              <th class="wide">Conditions</th>
              <th class="num wide">Min</th>
              <th class="num">Median<span class="wide"> or value</span></th>
              <th class="num">p95</th>
              <th class="num">p99</th>
              <th class="num wide">Max</th>
              <th class="wide">Unit</th>
            </tr>
          </thead>
          <tbody>
            ${measurements(s).map(
              ([title, rows]) => html`
                <tr><th colspan="8" scope="rowgroup">${title}</th></tr>
                ${rows.map(
                  (r) => html`<tr>
                    <td>${r.name}<small class="narrow">${r.unit && `${r.unit}. `}${r.note}</small></td>
                    <td class="quiet wide">${r.note}</td>
                    <td class="num wide">${cell(r.min)}</td>
                    <td class=${`num ${r.main ? "main" : ""}`}>${cell(r.typical)}</td>
                    <td class="num">${cell(r.p95)}</td>
                    <td class="num">${cell(r.p99)}</td>
                    <td class="num wide">${cell(r.max)}</td>
                    <td class="quiet wide">${r.unit}</td>
                  </tr>`,
                )}
              `,
            )}
          </tbody>
        </table>
      <//>
      ${gpu &&
      html`<div class="bar foot">
        <${Placement} operators=${s.operators} />
        ${known(s.cpu_difference) && html`<span>${sameAsCpu(s.cpu_difference)}</span>`}
        <details style=${{ flexBasis: "100%" }}><summary>Operators</summary><${Operators} operators=${s.operators} /></details>
      </div>`}
    </section>
  `;
}

function Panel({ title, note, children }) {
  return html`<section class="box">
    <div class="bar"><h2>${title}</h2>${note && html`<span class="small quiet">${note}</span>`}</div>
    <div class="inside">${children}</div>
  </section>`;
}

function Results({ run }) {
  const { data: chart } = useResource(`/runs/${run.id}/chart`);
  const s = run.summary;
  const { cpu, gpu } = s.resources;
  const lines = [
    ["CPU, cores", "cpu_cores", "cores", true],
    ["Process memory, MB", "rss_mb", "MB", true],
    ["GPU load, %", "gpu_pct", "%", gpu],
    ["GPU memory, MB", "gpu_mem_mb", "MB", known(gpu?.memory_peak_mb)],
    ["GPU temperature, °C", "gpu_temp_c", "°C", known(gpu?.temperature_max_c)],
    ["CPU temperature, °C", "cpu_temp_c", "°C", known(cpu.temperature_max_c)],
  ].filter(([, , , shown]) => shown);
  return html`
    ${s.warnings.length > 0 &&
    html`<${Notice} kind="warning">${s.warnings.map((w) => html`<p>${w.message}</p>`)}<//>`}
    ${s.errors.count > 0 &&
    html`<${Notice} kind="error">
      <b>${plural(s.errors.count, "inference")} failed (${percent(s.errors.rate * 100, 1)} of ${measured(s)}).</b>
      ${" "}Latency covers the successful ones only. ${s.errors.messages[0]}
    <//>`}
    <${Measurements} run=${run} />
    ${chart &&
    html`
      <div class="columns">
        <${Panel} title="Latency distribution">
          <${Histogram} histogram=${chart.histogram} latency=${s.latency_ms.inference} />
        <//>
        <${Panel} title="Latency over the run" note=${chart.every > 1 ? `Every ${ordinal(chart.every)} inference` : ""}>
          <${Sequence} samples=${chart.samples} />
        <//>
      </div>
      <${Panel} title="Resources" note="Shaded: while inference is measured">
        <div class="columns three">
          ${lines.map(
            ([title, field, unit]) => html`<div>
              <h3>${title}</h3>
              <${ResourceLine} timeline=${chart.timeline} field=${field} unit=${unit} />
            </div>`,
          )}
        </div>
      <//>
    `}
    <section class="box">
      <div class="bar"><h2>Rounds</h2></div>
      <${Scroll} label="Rounds">
        <table>
          <thead>
            <tr>
              <th class="num">Round</th>
              ${["p50 ms", "p95 ms", "p99 ms", "Items/s", "Load ms", "First inference ms", "Drift", "Peak memory MB"].map(
                (h) => html`<th class="num">${h}</th>`,
              )}
            </tr>
          </thead>
          <tbody>
            ${s.rounds.map(
              (r) => html`<tr>
                <td class="num">${r.round}</td>
                ${[r.p50_ms, r.p95_ms, r.p99_ms, r.items_per_second, r.load_ms, r.first_inference_ms].map(
                  (v) => html`<td class="num">${number(v)}</td>`,
                )}
                <td class="num">${percent(r.drift_pct, 1)}</td>
                <td class="num">${number(r.resources.memory.peak_mb)}</td>
              </tr>`,
            )}
          </tbody>
        </table>
      <//>
    </section>
  `;
}

function ordinal(n) {
  const suffix = { 1: "st", 2: "nd", 3: "rd" }[n % 10];
  return `${n}${n % 100 >= 11 && n % 100 <= 13 ? "th" : (suffix ?? "th")}`;
}

function Setup({ run }) {
  const c = run.config;
  const e = run.environment;
  const [copied, setCopied] = useState(false);
  const repeat = command(run) ?? `edgegauge runs rerun ${run.id}`;
  const copy = async () => {
    await navigator.clipboard.writeText(repeat);
    setCopied(true);
  };
  return html`
    <div class="columns">
      <section class="box">
        <div class="bar"><h2>Settings</h2></div>
        <dl class="facts">
          <dt>Run</dt><dd><code>${run.id}</code></dd>
          ${run.rerun_of && html`<dt>Repeats</dt><dd><a href=${`#/runs/${run.rerun_of}`}>${run.rerun_of}</a></dd>`}
          <dt>Warm-up</dt><dd>${plural(c.warmup, "inference")} per round</dd>
          <dt>Seed</dt><dd>${c.seed}</dd>
          ${c.backend !== "tensorrt" &&
          html`<dt>Threads</dt><dd>${c.intra_op_threads || (e?.effective_threads ? `${e.effective_threads}, from the CPU limit` : "ONNX Runtime default")}</dd>
          <dt>Graph optimization</dt><dd>${c.graph_optimization}</dd>`}
          ${Object.entries(c.dims).map(([k, v]) => html`<dt>${k}</dt><dd>${v}</dd>`)}
          ${Object.entries(c.input_ranges).map(([k, v]) => html`<dt>Range of ${k}</dt><dd>${v[0]} to ${v[1]}</dd>`)}
          ${run.input_digest && html`<dt>Input data</dt><dd><code>${run.input_digest.slice(0, 16)}</code></dd>`}
          <dt>Model file</dt><dd><code>${run.model_sha256.slice(0, 16)}</code></dd>
        </dl>
      </section>
      ${e &&
      html`<section class="box">
        <div class="bar"><h2>Machine</h2></div>
        <${MachineFacts} environment=${e} backend=${c.backend} />
      </section>`}
      <section class="box" style=${{ gridColumn: "1 / -1" }}>
        <div class="bar">
          <h2>Repeat from the command line</h2>
          <button onClick=${copy}>${copied ? "Copied" : "Copy"}</button>
        </div>
        <p class="inside"><code>${repeat}</code></p>
      </section>
    </div>
  `;
}

/** With `backend`, only the runtime of that backend is listed. Without `runtimes`, none. */
export function MachineFacts({ environment: e, backend, runtimes = true }) {
  const tensorrt = e.backends?.find((b) => b.id === "tensorrt" && b.version);
  return html`
    <dl class="facts">
      <dt>CPU</dt>
      <dd>${e.cpu}, ${plural(e.logical_cores, "thread")}${e.cpu_limit ? `, limited to ${e.cpu_limit}` : ""}</dd>
      <dt>Memory</dt>
      <dd>${e.memory_gb} GB${e.memory_limit_mb ? `, limited to ${megabytes(e.memory_limit_mb)}` : ""}</dd>
      <dt>GPU</dt>
      <dd>${e.gpu ? `${e.gpu.name}, driver ${e.gpu.driver}` : "None found"}</dd>
      <dt>System</dt>
      <dd>${e.os}${e.container ? ", in a container" : ""}</dd>
      ${e.cpu_governor && html`<dt>CPU governor</dt><dd>${e.cpu_governor}</dd>`}
      ${e.power_mode && html`<dt>Power mode</dt><dd>${e.power_mode}</dd>`}
      ${runtimes &&
      backend !== "tensorrt" &&
      html`<dt>ONNX Runtime</dt><dd>${e.runtime.onnxruntime} (${e.runtime.onnxruntime_package})</dd>`}
      ${runtimes &&
      tensorrt &&
      (!backend || backend === "tensorrt") &&
      html`<dt>TensorRT</dt><dd>${tensorrt.version.replace("TensorRT ", "")}</dd>`}
      <dt>Python</dt>
      <dd>${e.runtime.python}, NumPy ${e.runtime.numpy}</dd>
      ${e.cpu_busy_before_pct !== undefined &&
      html`<dt>Other CPU load</dt><dd>${percent(e.cpu_busy_before_pct)} just before the run</dd>`}
      <dt>Machine id</dt>
      <dd><code>${e.fingerprint}</code></dd>
    </dl>
  `;
}
