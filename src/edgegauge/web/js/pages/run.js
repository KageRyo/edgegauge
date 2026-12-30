import { html, useState } from "../../vendor/htm-preact.js";
import { request, useAction, useResource } from "../api.js";
import { Histogram, ResourceLine, Ruler, RulerScale, rulerDomain, Sequence } from "../charts.js";
import { BACKENDS, command, sameAsCpu, megabytes, ms, number, percent, plural, when } from "../format.js";
import { go, Notice, Placement, Problem, Status } from "../parts.js";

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
  if (!run) return html`<${Problem} error=${error} />`;
  const c = run.config;
  return html`
    <div class="stack">
      <div class="head">
        <div>
          <h1><a href=${`#/models/${run.model_id}`}>${run.model_name}:${run.model_version}</a></h1>
          <p>
            ${BACKENDS[c.backend] ?? c.backend}, batch ${c.batch_size}, ${plural(c.concurrency, "client")},
            ${" "}${plural(c.rounds, "round")} of ${plural(c.iterations, "iteration")}
          </p>
          <p class="row quiet"><${Status} run=${run} /> ${when(run.finished_at ?? run.created_at)}</p>
        </div>
        <div class="row">
          ${isActive(run)
            ? html`<button onClick=${() => act("cancel")} disabled=${action.busy || run.cancel_requested}>
                Cancel run
              </button>`
            : html`
                ${run.status === "completed" &&
                html`
                  <a class="button" href=${`/api/v1/runs/${id}/samples.csv`} download>Samples CSV</a>
                  <a class="button" href=${`/api/v1/runs/${id}/export.json`} download>Full JSON</a>
                `}
                <button onClick=${() => act("delete")} disabled=${action.busy}>Delete run</button>
                <button class="primary" onClick=${() => act("rerun")} disabled=${action.busy}>Run again</button>
              `}
        </div>
      </div>
      <${Problem} error=${action.error ?? error} />
      ${isActive(run) && html`<${Progress} run=${run} />`}
      ${run.status === "failed" &&
      html`<${Notice} kind="error"><b>The run did not finish.</b> ${run.error_message}<//>`}
      ${run.status === "cancelled" &&
      html`<${Notice}>This run was cancelled. Partial results are not kept, because they would not match the settings.<//>`}
      ${run.summary && html`<${Results} run=${run} />`}
      <${Setup} run=${run} />
    </div>
  `;
}

const PHASES = {
  starting: "Starting a fresh process",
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
    return html`<p>
      ${run.status === "queued"
        ? "Waiting. Benchmarks run one after another, so that they do not disturb each other."
        : "Starting."}
    </p>`;
  return html`
    <div class="stack-s" role="status">
      <p>${PHASES[p.phase] ?? p.phase}${!["building", "checking"].includes(p.phase) && `, round ${p.round} of ${p.rounds}`}</p>
      <div class="progress" role="progressbar" aria-valuenow=${p.percent} aria-valuemin="0" aria-valuemax="100">
        <div style=${{ width: `${p.percent}%` }}></div>
      </div>
    </div>
  `;
}

function Figure({ label, value, note }) {
  return html`<div class="figure"><dt>${label}</dt><dd>${value}</dd>${note && html`<p>${note}</p>`}</div>`;
}

const known = (value) => Number.isFinite(value);

function Results({ run }) {
  const { data: chart } = useResource(`/runs/${run.id}/chart`);
  const s = run.summary;
  const { inference, end_to_end: total } = s.latency_ms;
  const { cpu, memory, gpu } = s.resources;
  const domain = rulerDomain([run], total ? [total.p50, total.p99] : []);
  const hottest = Math.max(...[cpu, gpu].map((r) => r?.temperature_max_c).filter(known));
  return html`
    ${s.warnings.length > 0 &&
    html`<${Notice} kind="warning">${s.warnings.map((w) => html`<p>${w.message}</p>`)}<//>`}
    ${s.errors.count > 0 &&
    html`<${Notice} kind="error">
      <b>${s.errors.count} of ${plural(s.errors.total, "inference")} failed (${percent(s.errors.rate * 100, 1)}).</b>
      ${" "}Latency covers the successful ones only. ${s.errors.messages[0]}
    <//>`}

    <section class="panel stack-s">
      <div class="scroll">
        <table>
          <thead>
            <tr>
              <th>Latency in ms</th>
              <th class="num">p50</th>
              <th class="num">p95</th>
              <th class="num">p99</th>
              <th class="num wide">Mean</th>
              <th class="num wide">Slowest</th>
              <th class="num">Items/s</th>
              <th class="wide"><${RulerScale} domain=${domain} /></th>
            </tr>
          </thead>
          <tbody>
            ${[
              ["Inference", "The call into the runtime", inference, s.throughput.items_per_second],
              [
                "End to end",
                "Plus decoding the request and encoding the answer",
                total,
                s.throughput.end_to_end_items_per_second,
              ],
            ].map(
              ([label, note, l, speed]) => html`<tr>
                <td><b>${label}</b><div class="small quiet">${note}</div></td>
                ${[l?.p50, l?.p95, l?.p99].map((v) => html`<td class="num">${number(v)}</td>`)}
                ${[l?.mean, l?.max].map((v) => html`<td class="num wide">${number(v)}</td>`)}
                <td class="num">${number(speed)}</td>
                <td class="wide">${l && html`<${Ruler} latency=${l} domain=${domain} />`}</td>
              </tr>`,
            )}
          </tbody>
        </table>
      </div>
      <div class="figures">
        <h3>Before the first result</h3>
        <dl>
          ${s.build &&
          html`<${Figure}
            label="Engine build"
            value=${html`${number(s.build.ms / 1000)} <small>s</small>`}
            note=${`Once per run, ${number(s.build.engine_mb)} MB`}
          />`}
          <${Figure}
            label="Model load"
            value=${ms(s.load_ms.median)}
            note=${`${number(s.load_ms.min)} to ${number(s.load_ms.max)} ms`}
          />
          <${Figure} label="First inference" value=${ms(s.first_inference_ms?.median)} note="Before warm-up" />
        </dl>
        <h3>While measuring</h3>
        <dl>
          <${Figure} label="Errors" value=${percent(s.errors.rate * 100, s.errors.count ? 1 : 0)} note=${`${s.errors.count} of ${number(s.errors.total)}`} />
          <${Figure}
            label="CPU"
            value=${html`${number(cpu.cores_used)} <small>cores busy</small>`}
            note=${`${percent(cpu.utilization_pct)} of this machine`}
          />
          <${Figure}
            label="Peak memory"
            value=${megabytes(memory.peak_mb)}
            note=${`${megabytes(memory.before_load_mb)} before loading`}
          />
          ${gpu &&
          html`<${Figure}
              label="GPU load"
              value=${percent(gpu.utilization_mean_pct)}
              note=${gpu.clock_mean_mhz ? `Whole device, at ${number(gpu.clock_mean_mhz)} MHz` : "Whole device, sampled"}
            />
            ${gpu.memory_peak_mb !== null &&
            html`<${Figure}
              label="GPU memory"
              value=${megabytes(gpu.memory_peak_mb)}
              note=${`Whole device, ${megabytes(gpu.memory_before_mb)} before`}
            />`}
            ${known(gpu.power_mean_w) && html`<${Figure} label="GPU power" value=${html`${number(gpu.power_mean_w)} <small>W</small>`} note="Whole device, average" />`}`}
          ${known(hottest) && html`<${Figure} label="Temperature" value=${html`${Math.round(hottest)} <small>°C</small>`} note="Highest value" />`}
        </dl>
      </div>
      ${gpu && html`<${Placement} operators=${s.operators} />`}
      ${known(s.cpu_difference) && html`<p class="small quiet">${sameAsCpu(s.cpu_difference)}</p>`}
    </section>

    ${chart &&
    html`
      <section class="panel stack-s">
        <h2>How latency is spread</h2>
        <${Histogram} histogram=${chart.histogram} latency=${inference} />
      </section>
      <section class="panel stack-s">
        <h2>Latency over the run</h2>
        <p class="quiet small measure">
          Each dot is one inference. A slope inside a round points to missing warm-up or throttling.
          ${chart.every > 1 ? ` Every ${ordinal(chart.every)} sample is drawn.` : ""}
        </p>
        <${Sequence} samples=${chart.samples} />
      </section>
      <section class="panel stack-s">
        <h2>Resources over time</h2>
        <p class="quiet small">The shaded part of each round is the inference stage.</p>
        <div class="columns">
          <div><h3>CPU, cores busy</h3><${ResourceLine} timeline=${chart.timeline} field="cpu_cores" unit="cores" /></div>
          <div><h3>Process memory, MB</h3><${ResourceLine} timeline=${chart.timeline} field="rss_mb" unit="MB" /></div>
          ${gpu &&
          html`
            <div><h3>GPU load, %</h3><${ResourceLine} timeline=${chart.timeline} field="gpu_pct" unit="%" /></div>
            ${gpu.memory_peak_mb !== null &&
            html`<div><h3>GPU memory, MB</h3><${ResourceLine} timeline=${chart.timeline} field="gpu_mem_mb" unit="MB" /></div>`}
            ${known(gpu.temperature_max_c) &&
            html`<div><h3>GPU temperature, °C</h3><${ResourceLine} timeline=${chart.timeline} field="gpu_temp_c" unit="°C" /></div>`}
          `}
          ${known(cpu.temperature_max_c) &&
          html`<div><h3>CPU temperature, °C</h3><${ResourceLine} timeline=${chart.timeline} field="cpu_temp_c" unit="°C" /></div>`}
        </div>
      </section>
    `}

    <section class="stack-s">
      <h2>Rounds</h2>
      <div class="scroll">
        <table>
          <thead>
            <tr>
              <th>Round</th>
              ${["p50 ms", "p95 ms", "p99 ms", "Items/s", "Load ms", "First inference ms", "Drift", "Peak memory MB"].map(
                (h) => html`<th class="num">${h}</th>`,
              )}
            </tr>
          </thead>
          <tbody>
            ${s.rounds.map(
              (r) => html`<tr>
                <td>${r.round}</td>
                ${[r.p50_ms, r.p95_ms, r.p99_ms, r.items_per_second, r.load_ms, r.first_inference_ms].map(
                  (v) => html`<td class="num">${number(v)}</td>`,
                )}
                <td class="num">${percent(r.drift_pct, 1)}</td>
                <td class="num">${number(r.resources.memory.peak_mb)}</td>
              </tr>`,
            )}
          </tbody>
        </table>
      </div>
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
      <section class="stack-s">
        <h2>Settings</h2>
        <dl class="facts">
          <dt>Run</dt><dd>${run.id}</dd>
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
      html`<section class="stack-s">
        <h2>Machine</h2>
        <${MachineFacts} environment=${e} backend=${c.backend} />
      </section>`}
      <section class="stack-s" style=${{ gridColumn: "1 / -1" }}>
        <h2>Repeat this from the command line</h2>
        <p><code>${repeat}</code></p>
        <div><button onClick=${copy}>${copied ? "Copied" : "Copy command"}</button></div>
      </section>
    </div>
  `;
}

/** With `backend`, only the runtime of that backend is listed. */
export function MachineFacts({ environment: e, backend }) {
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
      ${backend !== "tensorrt" &&
      html`<dt>ONNX Runtime</dt><dd>${e.runtime.onnxruntime} (${e.runtime.onnxruntime_package})</dd>`}
      ${tensorrt &&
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
