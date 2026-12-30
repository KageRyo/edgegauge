import { html, useEffect, useMemo, useRef, useState } from "../vendor/htm-preact.js";
import { request, useAction } from "./api.js";
import { Ruler, RulerScale, rulerDomain } from "./charts.js";
import { BACKENDS, number, percent, plural, when } from "./format.js";

export const go = (hash) => {
  location.hash = hash;
};

export function Notice({ kind = "", children }) {
  return html`<div class=${`notice ${kind}`} role=${kind === "error" ? "alert" : "note"}>${children}</div>`;
}

// These can pass by themselves. A missing run stays missing.
const PASSING = ["offline", "unknown", "benchmark_running"];

/** An error in words, with a way to try again where that can help. */
export function Problem({ error, retry }) {
  if (!error) return null;
  if (!PASSING.includes(error.code)) retry = null;
  return html`<${Notice} kind="error">
    <div class="row">
      <span class="bad"><${Icon} name="cross" /></span>
      <span style=${{ flex: "1 1 240px" }}>${error.message}</span>
      ${retry && html`<button onClick=${retry}>Try again</button>`}
    </div>
  <//>`;
}

/** Appears after a moment, so that a fast answer does not flicker. */
export function Loading({ children = "Loading" }) {
  const [late, setLate] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setLate(true), 300);
    return () => clearTimeout(timer);
  }, []);
  return html`<p class="quiet" role="status">${late && children}</p>`;
}

/** A wide table scrolls inside its box. Then it can be reached and moved with the keyboard. */
export function Scroll({ label, children }) {
  const ref = useRef(null);
  const [wide, setWide] = useState(false);
  useEffect(() => {
    const observer = new ResizeObserver(() => {
      if (ref.current) setWide(ref.current.scrollWidth > ref.current.clientWidth + 1);
    });
    observer.observe(ref.current);
    observer.observe(ref.current.firstElementChild);
    return () => observer.disconnect();
  }, []);
  const reach = wide ? { tabindex: 0, role: "region", "aria-label": label } : {};
  return html`<div class="scroll" ref=${ref} ...${reach}>${children}</div>`;
}

// One set of marks for all states. The word next to it says the same.
const ICONS = {
  check: "M4.8 8.2l2.2 2.3 4.2-4.8",
  cross: "M5.5 5.5l5 5m0-5l-5 5",
  dash: "M5 8h6",
  clock: "M8 4.5V8l2.5 1.5",
  play: "M6.5 5l5 3-5 3z",
  ask: "M6.2 6.4a1.9 1.9 0 1 1 2.6 1.9q-.8.3-.8 1.2M8 11.4v.1",
};

export function Icon({ name }) {
  return html`<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true">
    <circle cx="8" cy="8" r="7" />
    <path d=${ICONS[name]} />
  </svg>`;
}

export function State({ icon, tone = "", children }) {
  return html`<span class="status">
    <span class=${tone} style=${{ display: "inline-flex" }}><${Icon} name=${icon} /></span>
    <span>${children}</span>
  </span>`;
}

const STATES = {
  queued: { text: "Waiting", tone: "quiet", icon: "clock" },
  running: { text: "Running", tone: "", icon: "play" },
  completed: { text: "Completed", tone: "good", icon: "check" },
  failed: { text: "Failed", tone: "bad", icon: "cross" },
  cancelled: { text: "Cancelled", tone: "quiet", icon: "dash" },
};

export function Status({ run }) {
  const { text, tone, icon } = STATES[run.status];
  const label =
    run.status === "running" && run.cancel_requested
      ? "Cancelling"
      : run.status === "running" && run.progress
        ? `Running, ${percent(run.progress.percent)}`
        : text;
  return html`<${State} icon=${icon} tone=${tone}><span class=${run.status === "completed" ? "wide" : ""}>${label}</span><//>`;
}

const countNodes = (operators) =>
  Object.fromEntries(
    Object.entries(operators).map(([device, kinds]) => [device, Object.values(kinds).reduce((a, b) => a + b, 0)]),
  );

const DEVICES = [["TensorRT", "GPU"], ["CUDA", "GPU"], ["CPU", "CPU"]];

/** On which device the nodes of a model really run. `operators` adds the list to open. */
export function Placement({ operators = {}, placement = countNodes(operators) }) {
  const total = Object.values(placement).reduce((a, b) => a + b, 0);
  if (!total) return null;
  const parts = DEVICES.filter(([k]) => placement[k]);
  // TensorRT joins operators into layers of its own.
  const unit = placement.TensorRT ? "layers" : "nodes";
  return html`
    <div class="row">
      <span class="split" aria-hidden="true">
        ${parts.map(([k, device]) => html`<span class=${device.toLowerCase()} style=${{ width: `${(placement[k] / total) * 100}%` }}></span>`)}
      </span>
      <span>${parts.map(([k, device], i) => `${placement[k]} ${i ? "" : `${unit} `}on the ${device}`).join(", ")}</span>
    </div>
  `;
}

/** The operators behind a placement */
export function Operators({ operators }) {
  return DEVICES.filter(([k]) => Object.keys(operators[k] ?? {}).length).map(
    ([k, device]) => html`<p>
      <b>${device}:</b> ${Object.entries(operators[k]).map(([name, n]) => `${n} ${name}`).join(", ")}
    </p>`,
  );
}

export const mostlyOnCpu = (check) =>
  check?.backend === "cuda" && (check.placement.CPU ?? 0) > (check.placement.CUDA ?? 0);

/** The settings in words, for narrow screens without those columns. */
function settings({ backend, batch_size: batch, concurrency }) {
  return `${BACKENDS[backend] ?? backend}, ${batch > 1 ? `batch ${batch}, ` : ""}${concurrency > 1 ? `${plural(concurrency, "client")}, ` : ""}`;
}

export const MOST = 4;

/** How many runs a list shows. Long histories are loaded in part, and the list says so. */
export function Shown({ page }) {
  const [here, all] = [page.items.length, page.total].map((n) => n.toLocaleString("en-US"));
  return page.total > page.items.length
    ? html`<span>Showing the newest <b>${here}</b> of <b>${all}</b> runs.</span>`
    : html`<span><b>${all}</b> ${page.total === 1 ? "run" : "runs"}.</span>`;
}

const SORTS = {
  model: (r) => `${r.model_name}:${r.model_version}`,
  backend: (r) => r.config.backend,
  batch: (r) => r.config.batch_size,
  clients: (r) => r.config.concurrency,
  p50: (r) => r.summary?.latency_ms.inference.p50,
  speed: (r) => r.summary?.throughput.items_per_second,
  started: (r) => r.created_at,
};

/** Runs without a value, because they failed or still wait, stay at the end in both directions. */
function sorted(runs, { by, down }) {
  const value = SORTS[by];
  const order = (a, b) => (typeof a === "string" ? a.localeCompare(b, "en", { numeric: true }) : a - b);
  return [...runs].sort((x, y) => {
    const [a, b] = [value(x), value(y)];
    if (a === undefined || b === undefined) return (a === undefined) - (b === undefined);
    return down ? order(b, a) : order(a, b);
  });
}

function Head({ sort, setSort, by, kind = "", children }) {
  const active = sort.by === by;
  // Names start at A and times at the shortest. For speed and date the largest is of interest.
  const first = by === "speed" || by === "started";
  const direction = sort.down ? "descending" : "ascending";
  return html`<th class=${kind} aria-sort=${active ? direction : undefined}>
    <button type="button" onClick=${() => setSort({ by, down: active ? !sort.down : first })}>
      ${children}<span class="arrow" aria-hidden="true">${active ? (sort.down ? "↓" : "↑") : ""}</span>
    </button>
  </th>`;
}

/** Table of runs. With `selected` and `onSelect`, completed runs get a checkbox. */
export function RunTable({ runs, selected, onSelect, showModel = true }) {
  const domain = useMemo(() => rulerDomain(runs), [runs]);
  const [sort, setSort] = useState({ by: "started", down: true });
  const head = (by, kind, text) => html`<${Head} sort=${sort} setSort=${setSort} by=${by} kind=${kind}>${text}<//>`;
  return html`
    <${Scroll} label="Runs">
      <table>
        <thead>
          <tr>
            ${onSelect && html`<th style=${{ width: "16px" }}><span class="spoken">Select</span></th>`}
            <th>Run</th>
            ${showModel && head("model", "wide", "Model")}
            ${head("backend", "wide", "Backend")}
            ${head("batch", "num wide", "Batch")}
            ${head("clients", "num wide", "Clients")}
            <th>Status</th>
            ${head("p50", "num", "p50, ms")}
            <th class="wide">
              ${domain ? html`<span class="spoken">p50 to p99, ms</span><${RulerScale} domain=${domain} />` : "p50 to p99, ms"}
            </th>
            ${head("speed", "num wide", "Items/s")}
            ${head("started", "wide", "Started")}
          </tr>
        </thead>
        <tbody>
          ${sorted(runs, sort).map((run) => {
            const latency = run.summary?.latency_ms.inference;
            const model = `${run.model_name}:${run.model_version}`;
            return html`
              <tr key=${run.id} class=${selected?.includes(run.id) ? "on" : ""}>
                ${onSelect &&
                html`<td>
                  <input
                    type="checkbox"
                    aria-label=${`Compare ${model}, ${run.config.backend}, run ${run.id}`}
                    checked=${selected.includes(run.id)}
                    disabled=${run.status !== "completed" || (selected.length >= MOST && !selected.includes(run.id))}
                    onChange=${() => onSelect(run.id)}
                  />
                </td>`}
                <td>
                  <a class="mono" href=${`#/runs/${run.id}`}>${run.id}</a>
                  ${showModel && html`<div class="narrow">${model}</div>`}
                  <small class="narrow">${settings(run.config)}${when(run.created_at)}</small>
                </td>
                ${showModel && html`<td class="wide line">${run.model_name}<span class="mono">:${run.model_version}</span></td>`}
                <td class="wide">${BACKENDS[run.config.backend] ?? run.config.backend}</td>
                <td class="num wide">${run.config.batch_size}</td>
                <td class="num wide">${run.config.concurrency}</td>
                <td><${Status} run=${run} /></td>
                <td class="num main">${latency ? number(latency.p50) : ""}</td>
                <td class="wide">${latency && html`<${Ruler} latency=${latency} domain=${domain} />`}</td>
                <td class="num wide">${run.summary ? number(run.summary.throughput.items_per_second) : ""}</td>
                <td class="quiet wide line">${when(run.created_at)}</td>
              </tr>
            `;
          })}
        </tbody>
      </table>
    <//>
    ${domain && html`<p class="bar foot small quiet wide"><span>Line: p50. Bar: up to p95. Dot: p99. Logarithmic scale in ms.</span></p>`}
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

/** What a backend can do with this model: one state, one line, and more to open. */
export function compatibility(model, backend) {
  const check = model.checks.find((c) => c.backend === backend.id);
  if (!backend.available) return { check, usable: false, state: "Not on this machine", icon: "dash", tone: "quiet" };
  if (!check) return { check, usable: true, state: "Not checked", icon: "ask", tone: "quiet" };
  if (!check.ok) return { check, usable: false, state: "Does not run this model", icon: "cross", tone: "bad" };
  return { check, usable: true, state: "Runs", icon: "check", tone: "good" };
}

export function RunForm({ model, environment }) {
  const usable = environment.backends.filter((b) => compatibility(model, b).usable);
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
    <form class="box" onSubmit=${start}>
      <div class="bar"><h2>New benchmark</h2></div>
      <fieldset class="choices" aria-label="Backend">
        ${environment.backends.map((b) => html`<${Choice} key=${b.id} model=${model} backend=${b} environment=${environment} chosen=${values.backend} choose=${set("backend")} />`)}
      </fieldset>
      <div class="inside stack-s">
        <div class="fields">
          ${numeric(
            "batch_size",
            "Batch size",
            sizes === null
              ? "Items per inference"
              : sizes.length > 1
                ? `Fixed input. ${sizes.join(" or ")} items`
                : "Fixed by the model",
            { min: 1, max: 4096, readonly: sizes?.length === 1 },
          )}
          ${numeric("concurrency", "Clients", "Requests at the same time", { min: 1, max: 64 })}
          ${numeric("iterations", "Iterations", "Per round", { min: 1, max: 100000 })}
          ${numeric("rounds", "Rounds", "Each in a new process", { min: 1, max: 10 })}
        </div>
        <details>
          <summary>More settings</summary>
          <div class="fields">
            ${numeric("warmup", "Warm-up", "Per round, not measured", { min: 0, max: 10000 })}
            ${numeric("seed", "Seed", "For the input data", { min: 0, max: 4294967295 })}
            ${tunable &&
            html`${numeric("intra_op_threads", "Threads", "0 is automatic", { min: 0, max: 256 })}
            <label>
              Graph optimization
              <select value=${values.graph_optimization} onChange=${set("graph_optimization")}>
                ${Object.entries(OPTIMIZATION).map(([k, text]) => html`<option value=${k}>${text}</option>`)}
              </select>
            </label>`}
          </div>
        </details>
        <${Problem} error=${error} />
      </div>
      <div class="bar foot">
        <button class="primary" disabled=${busy || !usable.length}>${busy ? "Starting" : "Start benchmark"}</button>
        ${!usable.length && html`<span class="quiet">No backend on this machine runs this model.</span>`}
      </div>
    </form>
  `;
}

function Choice({ model, backend: b, environment, chosen, choose }) {
  const { check, usable, state } = compatibility(model, b);
  const hint = !usable
    ? state
    : mostlyOnCpu(check)
      ? `${check.placement.CPU} of ${check.placement.CPU + (check.placement.CUDA ?? 0)} nodes run on the CPU`
      : b.device === "gpu"
        ? environment.gpu?.name
        : environment.cpu;
  return html`
    <label class="choice">
      <input
        type="radio"
        name="backend"
        aria-label=${`${BACKENDS[b.id] ?? b.label}${usable ? "" : " (not available)"}`}
        aria-describedby=${`backend-${b.id}-hint`}
        value=${b.id}
        checked=${chosen === b.id}
        disabled=${!usable}
        onChange=${choose}
      />
      <span>${BACKENDS[b.id] ?? b.label}</span>
      <span class="quiet small" id=${`backend-${b.id}-hint`}>${hint}</span>
    </label>
  `;
}

/** Possible batch sizes of a model with a fixed input size, or null if it is dynamic. */
function fixedSizes(model) {
  if (model.inputs.some((i) => typeof i.shape[0] === "string")) return null;
  return [...new Set([1, model.inputs[0].shape[0] ?? 1])];
}
