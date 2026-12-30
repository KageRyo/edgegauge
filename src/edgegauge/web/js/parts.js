import { html, useMemo, useState } from "../vendor/htm-preact.js";
import { request, useAction } from "./api.js";
import { Ruler, RulerScale, rulerDomain } from "./charts.js";
import { BACKENDS, number, percent, plural, when } from "./format.js";

export const go = (hash) => {
  location.hash = hash;
};

export function Notice({ kind = "", children }) {
  return html`<div class=${`notice ${kind}`} role=${kind === "error" ? "alert" : "note"}>${children}</div>`;
}

export function Problem({ error }) {
  return error ? html`<${Notice} kind="error">${error.message}<//>` : null;
}

const STATES = {
  queued: { text: "Waiting", tone: "quiet", icon: "M8 4v4l3 2" },
  running: { text: "Running", tone: "", icon: "M6.5 5l5 3-5 3z" },
  completed: { text: "Completed", tone: "good", icon: "M4.8 8.2l2.2 2.3 4.2-4.8" },
  failed: { text: "Failed", tone: "bad", icon: "M5.5 5.5l5 5m0-5l-5 5" },
  cancelled: { text: "Cancelled", tone: "quiet", icon: "M5 8h6" },
};

export function Status({ run }) {
  const state = STATES[run.status];
  const label =
    run.status === "running" && run.cancel_requested
      ? "Cancelling"
      : run.status === "running" && run.progress
        ? `Running, ${percent(run.progress.percent)}`
        : state.text;
  return html`
    <span class="status">
      <span class=${state.tone} style=${{ display: "inline-flex" }}>
        <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true">
          <circle cx="8" cy="8" r="7" />
          <path d=${state.icon} />
        </svg>
      </span>
      <span class=${run.status === "completed" ? "wide" : ""}>${label}</span>
    </span>
  `;
}

const countNodes = (operators) =>
  Object.fromEntries(
    Object.entries(operators).map(([device, kinds]) => [device, Object.values(kinds).reduce((a, b) => a + b, 0)]),
  );

/** Bar that shows on which device the nodes of a model really run, and which operators they are. */
export function Placement({ operators = {}, placement = countNodes(operators) }) {
  const total = Object.values(placement).reduce((a, b) => a + b, 0);
  if (!total) return null;
  const parts = ["TensorRT", "CUDA", "CPU"].filter((k) => placement[k]);
  const color = { TensorRT: "var(--series-2)", CUDA: "var(--series-2)", CPU: "var(--series-1)" };
  // TensorRT joins operators into layers of its own.
  const unit = placement.TensorRT ? "layers" : "nodes";
  const kinds = parts.filter((k) => Object.keys(operators[k] ?? {}).length);
  return html`
    <div class="row small">
      <div class="split" aria-hidden="true">
        ${parts.map(
          (k) => html`<span style=${{ width: `${(placement[k] / total) * 100}%`, background: color[k] }}></span>`,
        )}
      </div>
      ${parts.map((k) => html`<span>${placement[k]} of ${total} ${unit} on ${k === "CPU" ? "the CPU" : "the GPU"}</span>`)}
    </div>
    ${kinds.length > 0 &&
    html`<details class="small">
      <summary>Which ${unit}</summary>
      ${kinds.map(
        (k) => html`<p class="measure">
          ${k === "CPU" ? "CPU" : "GPU"}: ${Object.entries(operators[k]).map(([name, n]) => `${n} ${name}`).join(", ")}
        </p>`,
      )}
    </details>`}
  `;
}

export const mostlyOnCpu = (check) =>
  check?.backend === "cuda" && (check.placement.CPU ?? 0) > (check.placement.CUDA ?? 0);

/** The settings in words, for narrow screens without those columns. */
function settings({ backend, batch_size: batch, concurrency }) {
  return `${BACKENDS[backend] ?? backend}, ${batch > 1 ? `batch ${batch}, ` : ""}${concurrency > 1 ? `${plural(concurrency, "client")}, ` : ""}`;
}

/** Table of runs. With `selected` and `onSelect`, completed runs get a checkbox. */
export function RunTable({ runs, selected, onSelect, showModel = true }) {
  const domain = useMemo(() => rulerDomain(runs), [runs]);
  return html`
    <div class="scroll">
      <table>
        <thead>
          <tr>
            ${onSelect && html`<th><span class="small wide">Compare</span></th>`}
            <th>${showModel ? "Model" : "Run"}</th>
            <th class="wide">Backend</th>
            <th class="num wide">Batch</th>
            <th class="num wide">Clients</th>
            <th>Status</th>
            <th class="num">p50 ms</th>
            <th class="wide">${domain ? html`<${RulerScale} domain=${domain} />` : "p50 to p99"}</th>
            <th class="num wide">Items/s</th>
            <th class="wide">Started</th>
          </tr>
        </thead>
        <tbody>
          ${runs.map((run) => {
            const latency = run.summary?.latency_ms.inference;
            const name = showModel ? `${run.model_name}:${run.model_version}` : run.id;
            return html`
              <tr key=${run.id}>
                ${onSelect &&
                html`<td>
                  <input
                    type="checkbox"
                    aria-label=${`Compare ${name}, ${run.config.backend}, run ${run.id}`}
                    checked=${selected.includes(run.id)}
                    disabled=${run.status !== "completed" || (selected.length >= 4 && !selected.includes(run.id))}
                    onChange=${() => onSelect(run.id)}
                  />
                </td>`}
                <td class="name">
                  <a href=${`#/runs/${run.id}`}>${name}</a>
                  <div class="narrow small quiet">${settings(run.config)}${when(run.created_at)}</div>
                </td>
                <td class="wide">${BACKENDS[run.config.backend] ?? run.config.backend}</td>
                <td class="num wide">${run.config.batch_size}</td>
                <td class="num wide">${run.config.concurrency}</td>
                <td><${Status} run=${run} /></td>
                <td class="num">${latency ? number(latency.p50) : ""}</td>
                <td class="wide">${latency && html`<${Ruler} latency=${latency} domain=${domain} />`}</td>
                <td class="num wide">${run.summary ? number(run.summary.throughput.items_per_second) : ""}</td>
                <td class="quiet wide">${when(run.created_at)}</td>
              </tr>
            `;
          })}
        </tbody>
      </table>
    </div>
  `;
}

let fields = 0;

/** The hint is linked to the input as a description, so that it does not become part of its name. */
export function Field({ label, hint, ...input }) {
  const [id] = useState(() => `field-${++fields}`);
  return html`
    <div class="label">
      <label for=${id}>${label}</label>
      <input id=${id} aria-describedby=${hint ? `${id}-hint` : undefined} ...${input} />
      ${hint && html`<small id=${`${id}-hint`}>${hint}</small>`}
    </div>
  `;
}

const OPTIMIZATION = { all: "All (default)", extended: "Extended", basic: "Basic", disabled: "Disabled" };

export function RunForm({ model, environment }) {
  const check = (id) => model.checks.find((c) => c.backend === id);
  const problem = (backend) => {
    if (!backend.available) return backend.reason;
    if (check(backend.id) && !check(backend.id).ok) return "This model did not pass its test here. Backend check has the reason.";
    return null;
  };
  const usable = environment.backends.filter((b) => !problem(b));
  const sizes = fixedSizes(model);
  const [values, setValues] = useState({
    backend: usable[0]?.id ?? "cpu",
    batch_size: 1,
    concurrency: 1,
    warmup: 50,
    iterations: 200,
    rounds: 3,
    seed: 42,
    intra_op_threads: 0,
    graph_optimization: "all",
  });
  const set = (key) => (event) => setValues({ ...values, [key]: event.target.value });
  // These belong to ONNX Runtime. TensorRT decides both while it builds the engine.
  const tunable = values.backend !== "tensorrt";
  const numeric = (key, label, hint, limits) => html`
    <${Field} label=${label} hint=${hint} type="number" required value=${values[key]} onInput=${set(key)} ...${limits} />
  `;

  const [start, { busy, error }] = useAction(async (event) => {
    event.preventDefault();
    const { backend, graph_optimization, ...numbers } = values;
    const config = { backend, graph_optimization };
    for (const [key, value] of Object.entries(numbers)) config[key] = Number(value);
    if (!tunable) Object.assign(config, { graph_optimization: "all", intra_op_threads: 0 });
    try {
      const run = await request("POST", "/runs", { model: model.id, config });
      go(`/runs/${run.id}`);
    } catch (failure) {
      // A double click or a second tab: show the run that is already there.
      if (failure.code !== "duplicate_run") throw failure;
      go(`/runs/${failure.details.run_id}`);
    }
  });

  return html`
    <form class="stack-s" onSubmit=${start}>
      <fieldset class="columns" style=${{ gap: "14px 32px" }}>
        <legend class="label" style=${{ marginBottom: "8px" }}>Run on</legend>
        ${environment.backends.map(
          (b) => html`
            <div class="choice">
              <input
                type="radio"
                name="backend"
                id=${`backend-${b.id}`}
                aria-describedby=${`backend-${b.id}-hint`}
                value=${b.id}
                checked=${values.backend === b.id}
                disabled=${Boolean(problem(b))}
                onChange=${set("backend")}
              />
              <label for=${`backend-${b.id}`}>${BACKENDS[b.id] ?? b.label}${problem(b) && " (not available)"}</label>
              <small id=${`backend-${b.id}-hint`}>
                ${problem(b) ??
                (mostlyOnCpu(check(b.id))
                  ? `Most of this model still runs on the CPU: ${check(b.id).placement.CPU} of ${
                      check(b.id).placement.CPU + (check(b.id).placement.CUDA ?? 0)
                    } nodes.`
                  : b.device === "gpu"
                    ? environment.gpu?.name
                    : environment.cpu)}
              </small>
            </div>
          `,
        )}
      </fieldset>
      <div class="fields">
        ${numeric(
          "batch_size",
          "Batch size",
          sizes === null
            ? "Items per inference"
            : sizes.length > 1
              ? `The input size is fixed. Enter ${sizes.join(" or ")}, the items in one input.`
              : "The input size of this model is fixed.",
          { min: 1, max: 4096, readonly: sizes?.length === 1 },
        )}
        ${numeric("concurrency", "Clients", "Requests in flight at once", { min: 1, max: 64 })}
        ${numeric("iterations", "Iterations", "Measured, per round", { min: 1, max: 100000 })}
        ${numeric("rounds", "Rounds", "Fresh process launches", { min: 1, max: 10 })}
      </div>
      <details>
        <summary>More settings</summary>
        <div class="fields">
          ${numeric("warmup", "Warm-up", "Not measured, per round", { min: 0, max: 10000 })}
          ${numeric("seed", "Seed", "Same seed, same input data", { min: 0, max: 4294967295 })}
          ${tunable &&
          html`${numeric("intra_op_threads", "Threads", "Per inference, 0 is automatic", { min: 0, max: 256 })}
          <label>
            Graph optimization
            <select value=${values.graph_optimization} onChange=${set("graph_optimization")}>
              ${Object.entries(OPTIMIZATION).map(([k, text]) => html`<option value=${k}>${text}</option>`)}
            </select>
          </label>`}
        </div>
      </details>
      <${Problem} error=${error} />
      <div><button class="primary" disabled=${busy || !usable.length}>Start benchmark</button></div>
    </form>
  `;
}

/** Possible batch sizes of a model with a fixed input size, or null if it is dynamic. */
function fixedSizes(model) {
  if (model.inputs.some((i) => typeof i.shape[0] === "string")) return null;
  return [...new Set([1, model.inputs[0].shape[0] ?? 1])];
}
