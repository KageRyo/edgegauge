import { html, useEffect, useMemo, useState } from "../../vendor/htm-preact.js";
import { request, useResource } from "../api.js";
import { Distribution, Legend, RoundDots, SERIES } from "../charts.js";
import { BACKENDS, change, number } from "../format.js";
import { Field, go, Problem } from "../parts.js";

const VERDICTS = {
  regression: { text: "Slower than the limits allow", tone: "bad" },
  improvement: { text: "Faster than the baseline", tone: "good" },
  no_change: { text: "No relevant change", tone: "good" },
  inconclusive: { text: "Not clear yet", tone: "unsure" },
  not_comparable: { text: "No verdict, because the work was different", tone: "unsure" },
};
const RESULTS = {
  regression: html`<span class="bad">Over the limit</span>`,
  improvement: html`<span class="good">Better</span>`,
  no_change: "Within the limit",
  inconclusive: html`<span class="unsure">Rounds overlap</span>`,
};
const LIMITS = [
  ["p50_pct", "p50 may rise by %", 10],
  ["p95_pct", "p95 may rise by %", 20],
  ["throughput_pct", "Throughput may fall by %", 10],
  ["memory_pct", "Peak memory may rise by %", ""],
];
const CHARTS = ["p50", "p95", "throughput", "memory"];

export function ComparePage({ query }) {
  const ids = (query.get("runs") ?? "").split(",").filter(Boolean);
  const [limits, setLimits] = useState(() =>
    Object.fromEntries(LIMITS.map(([key, , normal]) => [key, query.get(key) ?? normal])),
  );
  const parameters = new URLSearchParams({ baseline: ids[0] ?? "" });
  for (const id of ids.slice(1)) parameters.append("candidate", id);
  for (const [key, value] of Object.entries(limits)) if (value !== "") parameters.set(key, value);
  const { data, error } = useResource(ids.length > 1 ? `/compare?${parameters}` : null);
  // Keep the last answer on screen while a limit is being edited.
  const [shown, setShown] = useState(null);
  useEffect(() => {
    if (data) setShown(data);
  }, [data]);

  if (ids.length < 2)
    return html`
      <div class="stack-s">
        <h1>Compare</h1>
        <p class="measure">
          Pick two to four completed runs on the <a href="#/runs">Runs page</a>. The first one you pick is the baseline.
          Compare two versions of a model, the CPU with the GPU, or different batch sizes.
        </p>
      </div>
    `;
  const setBaseline = (event) => {
    const id = event.target.value;
    go(`/compare?runs=${[id, ...ids.filter((i) => i !== id)].join(",")}`);
  };
  return html`
    <div class="stack">
      <div>
        <h1>Compare ${ids.length} runs</h1>
        <p class="quiet">Speed and memory only. This says nothing about how accurate the predictions are.</p>
      </div>
      <${Problem} error=${error} />
      ${shown && html`<${Comparison} result=${shown} ids=${ids} limits=${limits} setLimits=${setLimits} setBaseline=${setBaseline} />`}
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
      varies((x) => x.config.backend) && (BACKENDS[c.backend] ?? c.backend),
      varies((x) => x.config.batch_size) && `batch ${c.batch_size}`,
      varies((x) => x.config.concurrency) && `${c.concurrency} client${c.concurrency === 1 ? "" : "s"}`,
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

function Comparison({ result, ids, limits, setLimits, setBaseline }) {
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
  const metrics = result.candidates[0].metrics;
  const judged = result.candidates.some((c) => c.verdict !== "not_comparable");

  return html`
    <form class="fields" onSubmit=${(e) => e.preventDefault()}>
      <label>
        Baseline
        <select value=${ids[0]} onChange=${setBaseline}>
          ${runs.map((r, i) => html`<option value=${r.id}>${names[i]}</option>`)}
        </select>
      </label>
      ${LIMITS.map(
        ([name, label, normal]) => html`<${Field}
          label=${label}
          type="number"
          min="0"
          step="any"
          placeholder=${normal === "" ? "No limit" : `Default: ${normal}`}
          value=${limits[name]}
          onInput=${(e) => setLimits({ ...limits, [name]: e.target.value })}
        />`,
      )}
    </form>

    ${result.candidates.map((c, i) => {
      const verdict = VERDICTS[c.verdict];
      return html`
        <section class="panel stack-s" key=${c.run.id}>
          <div>
            <p class=${`verdict ${verdict.tone}`}>${verdict.text}</p>
            <p>
              <a href=${`#/runs/${c.run.id}`}>${names[i + 1]}</a> against
              ${" "}<a href=${`#/runs/${result.baseline.id}`}>${names[0]}</a>
            </p>
          </div>
          ${[...c.blockers, ...c.notes].map((text) => html`<p>${text}</p>`)}
          ${c.verdict === "inconclusive" &&
          html`<p>A limit was passed, but the rounds of both runs overlap. Measure both again with more rounds.</p>`}
          <${MetricTable} metrics=${c.metrics} judged=${c.verdict !== "not_comparable"} />
          ${c.changed.length > 0 &&
          html`<p class="small quiet">
            What changed: ${c.changed.map((d) => `${d.factor} (${text(d.baseline)} to ${text(d.candidate)})`).join(", ")}.
          </p>`}
        </section>
      `;
    })}

    <section class="panel stack-s">
      <h2>Round by round</h2>
      <p class="quiet small measure">
        Each dot is one round in a fresh process. The dark mark is the value over all rounds.
        ${judged && " The dashed line is the limit, counted from the baseline."}
        ${" "}If the dots of two runs overlap, the difference may only be variation between rounds.
      </p>
      <${Legend} items=${names.map((label, i) => ({ label, color: SERIES[i] }))} />
      <div class="columns">
        ${CHARTS.map((k) => {
          const base = metrics.find((m) => m.key === k);
          const rows = runs.map((_, i) => {
            const m = i ? result.candidates[i - 1].metrics.find((x) => x.key === k) : base;
            return {
              label: names[i],
              color: SERIES[i],
              value: i ? m.candidate : m.baseline,
              rounds: i ? m.candidate_rounds : m.baseline_rounds,
            };
          });
          const sign = base.lower_is_better ? 1 : -1;
          const limit = judged && base.threshold_pct !== null ? base.baseline * (1 + (sign * base.threshold_pct) / 100) : null;
          return html`<div>
            <h3>
              ${base.label}, ${base.unit}
              <span class="quiet"> (${base.lower_is_better ? "lower" : "higher"} is better)</span>
            </h3>
            <${RoundDots} rows=${rows} unit=${base.unit} limit=${limit} />
          </div>`;
        })}
      </div>
    </section>

    ${series &&
    html`<section class="panel stack-s">
      <h2>Share of inferences finished in time</h2>
      <p class="quiet small measure">
        Read it from a deadline: at 5 ms, the line shows which part of the inferences was done. Further left is faster.
      </p>
      <${Legend} items=${series} />
      <${Distribution} series=${series} />
    </section>`}
  `;
}

const text = (value) => (value !== null && typeof value === "object" ? JSON.stringify(value) : String(value ?? "unknown"));

function MetricTable({ metrics, judged }) {
  return html`
    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>Metric</th>
            <th class="num">Baseline</th>
            <th class="num">Candidate</th>
            <th class="num">Change</th>
            ${judged && html`<th class="num">Limit</th><th>Result</th>`}
          </tr>
        </thead>
        <tbody>
          ${metrics.map(
            (m) => html`<tr>
              <td>${m.label}, ${m.unit}</td>
              <td class="num">${number(m.baseline)}</td>
              <td class="num">${number(m.candidate)}</td>
              <td class="num">${change(m.change_pct)}</td>
              ${judged &&
              html`<td class="num">${m.threshold_pct === null ? "" : `${m.lower_is_better ? "+" : "−"}${m.threshold_pct}%`}</td>
                <td>${m.verdict && RESULTS[m.verdict]}</td>`}
            </tr>`,
          )}
        </tbody>
      </table>
    </div>
  `;
}
