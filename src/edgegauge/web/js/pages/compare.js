import { html, useEffect, useMemo, useState } from "../../vendor/htm-preact.js";
import { request, useResource } from "../api.js";
import { Distribution, Legend, SERIES, Strip } from "../charts.js";
import { BACKENDS, change, number, plural, when } from "../format.js";
import { go, Loading, Problem, Scroll, State } from "../parts.js";

const VERDICTS = {
  regression: { text: "Slower than allowed", tone: "bad", icon: "cross" },
  improvement: { text: "Faster", tone: "good", icon: "check" },
  no_change: { text: "No relevant change", tone: "good", icon: "dash" },
  inconclusive: { text: "Not clear", tone: "unsure", icon: "ask" },
  not_comparable: { text: "Not comparable", tone: "unsure", icon: "ask" },
};
// The same for one metric
const RESULTS = {
  regression: { text: "Over the limit", tone: "bad", icon: "cross" },
  improvement: { text: "Better", tone: "good", icon: "check" },
  no_change: { text: "Within the limit", tone: "good", icon: "dash" },
  inconclusive: { text: "Not clear", tone: "unsure", icon: "ask" },
};
// Metrics with a limit decide the result: the parameter, its name for screen readers, the default
const LIMITS = {
  p50: ["p50_pct", "p50 may rise by %", 10],
  p95: ["p95_pct", "p95 may rise by %", 20],
  throughput: ["throughput_pct", "Throughput may fall by %", 10],
  memory: ["memory_pct", "Peak memory may rise by %", ""],
};

export function ComparePage({ query }) {
  const ids = (query.get("runs") ?? "").split(",").filter(Boolean);
  const [limits, setLimits] = useState(() =>
    Object.fromEntries(Object.values(LIMITS).map(([key, , normal]) => [key, query.get(key) ?? normal])),
  );
  const parameters = new URLSearchParams({ baseline: ids[0] ?? "" });
  for (const id of ids.slice(1)) parameters.append("candidate", id);
  for (const [key, value] of Object.entries(limits)) if (value !== "") parameters.set(key, value);
  const { data, error, reload } = useResource(ids.length > 1 ? `/compare?${parameters}` : null);
  // Keep the last answer on screen while a limit is being edited.
  const [shown, setShown] = useState(null);
  useEffect(() => {
    if (data) setShown(data);
  }, [data]);

  if (ids.length < 2)
    return html`
      <div class="stack">
        <h1>Compare</h1>
        <div class="box inside stack-s">
          <p class="measure">Select two to four completed runs. The first one is the baseline.</p>
          <p><a class="button" href="#/runs">Go to the runs</a></p>
        </div>
      </div>
    `;
  const setBaseline = (id) => go(`/compare?runs=${[id, ...ids.filter((i) => i !== id)].join(",")}`);
  return html`
    <div class="stack">
      <div class="head">
        <h1>Compare ${ids.length} runs</h1>
        <a class="button" href="#/runs">Select other runs</a>
      </div>
      <${Problem} error=${error} retry=${reload} />
      ${!shown && !error && html`<${Loading} />`}
      ${shown && html`<${Comparison} result=${shown} limits=${limits} setLimits=${setLimits} setBaseline=${setBaseline} />`}
    </div>
  `;
}

/** Name every run by what sets it apart from the others. */
function labels(runs) {
  const varies = (pick) => new Set(runs.map(pick)).size > 1;
  const parts = runs.map((r) => {
    const c = r.config;
    return [
      varies((x) => x.model_name + x.model_version) && `${r.model_name}:${r.model_version}`,
      varies((x) => x.environment.cpu) && r.environment.cpu,
      varies((x) => x.config.backend) && (BACKENDS[c.backend] ?? c.backend),
      varies((x) => x.config.batch_size) && `batch ${c.batch_size}`,
      varies((x) => x.config.concurrency) && plural(c.concurrency, "client"),
      varies((x) => x.config.intra_op_threads) && `${c.intra_op_threads || "auto"} threads`,
      varies((x) => x.config.graph_optimization) && `optimization ${c.graph_optimization}`,
    ].filter(Boolean);
  });
  const names = parts.map((p) => p.join(", "));
  return names.map((name, i) => {
    const base = name || `${runs[i].model_name}:${runs[i].model_version}`;
    return names.filter((n) => n === name).length > 1 ? `${base} (${runs[i].id.slice(0, 6)})` : base;
  });
}

/** A run with its colour */
const Name = ({ i, children }) => html`<span class="run"><span class="key" style=${{ background: SERIES[i] }}></span><span>${children}</span></span>`;

function Comparison({ result, limits, setLimits, setBaseline }) {
  const runs = [result.baseline, ...result.candidates.map((c) => c.run)];
  const names = labels(runs);
  const [samples, setSamples] = useState(null);
  const key = runs.map((r) => r.id).join();
  useEffect(() => {
    let current = true;
    Promise.all(runs.map((r) => request("GET", `/runs/${r.id}/chart`)))
      .then((charts) => current && setSamples(charts.map((c) => c.samples.filter((s) => s.ok).map((s) => s.inference_ms))))
      .catch(() => current && setSamples(null));
    return () => {
      current = false;
    };
  }, [key]);
  const series = useMemo(
    () => samples?.length === runs.length && names.map((label, i) => ({ label, color: SERIES[i], values: samples[i] })),
    [samples, key],
  );
  return html`
    <${Verdicts} result=${result} runs=${runs} names=${names} setBaseline=${setBaseline} />
    <${Metrics} result=${result} names=${names} limits=${limits} setLimits=${setLimits} />
    <${Conditions} runs=${runs} names=${names} />
    ${series &&
    html`<section class="box">
      <div class="bar">
        <h2>Share of inferences finished within a time</h2>
        <${Legend} items=${series} />
      </div>
      <div class="inside"><${Distribution} series=${series} /></div>
    </section>`}
  `;
}

/** The runs and the answer for each candidate, with the reason where one is needed */
function Verdicts({ result, runs, names, setBaseline }) {
  return html`
    <section class="box">
      <${Scroll} label="Results">
        <table>
          <thead>
            <tr>
              <th>Run</th>
              <th>Result</th>
              <th class="num">p50 change</th>
              <th class="num wide">Throughput change</th>
              <th class="wide">Measured</th>
              <th class="wide"><span class="spoken">Action</span></th>
            </tr>
          </thead>
          <tbody>
            ${runs.map((run, i) => {
              const c = result.candidates[i - 1];
              const reasons = c ? [...c.blockers, ...c.notes] : [];
              const metric = (k) => c?.metrics.find((m) => m.key === k);
              const step = (k) => (c && c.verdict !== "not_comparable" ? change(metric(k)?.change_pct) : "");
              return html`
                <tr key=${run.id} class=${reasons.length ? "has-note" : ""}>
                  <td class="name"><${Name} i=${i}><a href=${`#/runs/${run.id}`}>${names[i]}</a><//></td>
                  <td>
                    ${c
                      ? html`<${State} icon=${VERDICTS[c.verdict].icon} tone=${VERDICTS[c.verdict].tone}><b>${VERDICTS[c.verdict].text}</b><//>`
                      : html`<span class="quiet">Baseline</span>`}
                    ${c && html`<div class="narrow"><button class="link" onClick=${() => setBaseline(run.id)}>Set as baseline</button></div>`}
                  </td>
                  <td class="num">${step("p50")}</td>
                  <td class="num wide">${step("throughput")}</td>
                  <td class="quiet wide">${when(run.finished_at ?? run.created_at)}</td>
                  <td class="num wide">${c && html`<button class="link" onClick=${() => setBaseline(run.id)}>Set as baseline</button>`}</td>
                </tr>
                ${reasons.length > 0 && html`<tr class="note"><td colspan="6">${reasons.map((r) => html`<p class="measure">${r}</p>`)}</td></tr>`}
              `;
            })}
          </tbody>
        </table>
      <//>
      <details class="bar foot">
        <summary>How the result is decided</summary>
        <p class="measure">
          A metric counts as better or worse if it changed by more than the allowed limit and every round agrees. Runs
          that were not measured in turns, as <code>edgegauge gate</code> does it, need twice the limit. Runs get no
          result if the batch size, clients, input data or machine differ. Accuracy is not measured.
        </p>
      </details>
    </section>
  `;
}

/** All metrics in one table: values, change, limit, result and the rounds behind them */
function Metrics({ result, names, limits, setLimits }) {
  const byKey = result.candidates.map((c) => new Map(c.metrics.map((m) => [m.key, m])));
  const keys = [...new Set(byKey.flatMap((m) => [...m.keys()]))];
  const judged = result.candidates.some((c) => c.verdict !== "not_comparable");
  const [first, rest] = [keys.filter((k) => LIMITS[k]), keys.filter((k) => !LIMITS[k])];
  const group = (k) => html`<${Metric} key=${k} found=${byKey.map((m) => m.get(k))} names=${names} judged=${judged} limit=${LIMITS[k]} limits=${limits} setLimits=${setLimits} />`;
  return html`
    <section class="box">
      <${Scroll} label="Metrics">
        <table class="compare">
          <thead>
            <tr>
              <th>Metric</th>
              <th>Run</th>
              <th class="num">Value</th>
              <th class="num">Change</th>
              <th class="allowed">Allowed</th>
              <th>Result</th>
              <th class="strip">Rounds, from 0</th>
            </tr>
          </thead>
          ${first.map(group)}
          <tbody class="group"><tr><th colspan="7" scope="rowgroup">For information, without a limit</th></tr></tbody>
          ${rest.map(group)}
        </table>
      <//>
      <p class="bar foot small quiet">
        <span class="narrow">Scroll the table sideways for limits, results and rounds.</span>
        <span>Bar and line: value of the run. Dots: its rounds. Dashed line: limit. The runs of a metric share one scale.</span>
      </p>
    </section>
  `;
}

/** Times of 10 seconds and more are easier to read in seconds. All runs of a metric get the same unit. */
function unitOf({ unit }, values) {
  return unit === "ms" && Math.max(...values.filter(Boolean)) >= 10_000 ? ["s", 1 / 1000] : [unit, 1];
}

function Metric({ found, names, judged, limit, limits, setLimits }) {
  const any = found.find(Boolean);
  const rows = names.map((name, i) => {
    const m = i ? found[i - 1] : any;
    return { name, value: i ? m?.candidate : m.baseline, rounds: (i ? m?.candidate_rounds : m.baseline_rounds) ?? [], m: i ? m : null };
  });
  const [unit, scale] = unitOf(any, rows.map((r) => r.value));
  const sign = any.lower_is_better ? 1 : -1;
  const line = judged && any.threshold_pct !== null && any.baseline ? any.baseline * (1 + (sign * any.threshold_pct) / 100) : null;
  const top = Math.max(...rows.flatMap((r) => [r.value ?? 0, ...r.rounds]), line ?? 0) * 1.03;
  return html`
    <tbody>
      ${rows.map(
        ({ name, value, rounds, m }, i) => html`<tr>
          ${i === 0 &&
          html`<th rowspan=${rows.length} scope="rowgroup">
            ${any.label}
            <small>${any.lower_is_better ? "Lower" : "Higher"} is better</small>
          </th>`}
          <td><${Name} i=${i}>${name}<//></td>
          <td class="num"><b>${value ? number(value * scale) : ""}</b>${value ? html` <span class="quiet">${unit}</span>` : ""}</td>
          <td class="num">${m && m.change_pct !== null ? change(m.change_pct) : ""}</td>
          ${i === 0 &&
          html`<td class="allowed" rowspan=${rows.length}>
            ${judged &&
            limit &&
            html`<label class="limit">
              ${any.lower_is_better ? "+" : "−"}
              <input
                type="number"
                min="0"
                step="any"
                aria-label=${limit[1]}
                placeholder=${limit[2] === "" ? "none" : limit[2]}
                value=${limits[limit[0]]}
                onInput=${(e) => setLimits({ ...limits, [limit[0]]: e.target.value })}
              />
              %
            </label>`}
          </td>`}
          <td>${m?.verdict && html`<${State} icon=${RESULTS[m.verdict].icon} tone=${RESULTS[m.verdict].tone}>${RESULTS[m.verdict].text}<//>`}</td>
          <td class="strip">
            ${value > 0 && html`<${Strip} value=${value} rounds=${rounds} top=${top} color=${SERIES[i]} limit=${line} unit=${unit} scale=${scale} />`}
          </td>
        </tr>`,
      )}
    </tbody>
  `;
}

const short = (hash) => html`<span class="mono">${(hash ?? "").slice(0, 12)}</span>`;

const CONDITIONS = [
  ["Model", (r) => `${r.model_name}:${r.model_version}`],
  ["Model file", (r) => r.model_sha256, short],
  ["Backend", (r) => BACKENDS[r.config.backend] ?? r.config.backend],
  ["Runtime", (r) => r.environment.backends?.find((b) => b.id === r.config.backend)?.version ?? "unknown"],
  ["Batch size", (r) => r.config.batch_size],
  ["Clients", (r) => r.config.concurrency],
  ["Input data", (r) => r.input_digest, short],
  ["CPU", (r) => `${r.environment.cpu}, ${plural(r.environment.logical_cores, "thread")}`],
  ["GPU", (r) => r.environment.gpu?.name ?? "none"],
  ["Machine", (r) => r.environment.fingerprint, (id) => html`<span class="mono">${id}</span>`],
  ["Rounds", (r) => `${r.config.rounds} of ${r.config.iterations}, ${r.config.warmup} warm-up`],
  ["Threads", (r) => r.config.intra_op_threads || "automatic"],
];

function Conditions({ runs, names }) {
  return html`
    <section class="box">
      <div class="bar"><h2>Test conditions</h2></div>
      <${Scroll} label="Test conditions">
        <table>
          <thead>
            <tr>
              <th>Condition</th>
              ${names.map((name, i) => html`<th style=${{ whiteSpace: "normal" }}><${Name} i=${i}>${name}<//></th>`)}
            </tr>
          </thead>
          <tbody>
            ${CONDITIONS.map(([title, pick, show = String]) => {
              const values = runs.map(pick);
              return html`<tr>
                <td class="quiet line">${title}</td>
                ${values.map((v, i) => html`<td>${show(v)}${i > 0 && v !== values[0] && html`<span class="tag">differs</span>`}</td>`)}
              </tr>`;
            })}
          </tbody>
        </table>
      <//>
    </section>
  `;
}
