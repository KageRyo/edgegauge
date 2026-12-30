import { html, useState } from "../../vendor/htm-preact.js";
import { useResource } from "../api.js";
import { BACKENDS } from "../format.js";
import { go, Loading, MOST, Problem, RunTable, Shown } from "../parts.js";

const active = (page) => page.items.some((r) => r.status === "queued" || r.status === "running");
const STATUSES = { queued: "Waiting", running: "Running", completed: "Completed", failed: "Failed", cancelled: "Cancelled" };

export function RunsPage() {
  const { data: models } = useResource("/models");
  const [filter, setFilter] = useState({ model_id: "", status: "" });
  const query = new URLSearchParams(Object.entries(filter).filter(([, v]) => v));
  const { data: runs, error, reload } = useResource(`/runs?limit=200&${query}`, (page) => (active(page) ? 1500 : 0));
  // The whole runs, so that a new filter does not lose what was picked under the old one.
  const [picked, setPicked] = useState([]);
  const ids = picked.map((r) => r.id);
  const toggle = (id) =>
    setPicked((old) => (old.some((r) => r.id === id) ? old.filter((r) => r.id !== id) : [...old, runs.items.find((r) => r.id === id)]));
  const filtered = filter.model_id || filter.status;
  const choose = (key) => (event) => setFilter({ ...filter, [key]: event.target.value });

  if (runs && !runs.total && !filtered)
    return html`
      <div class="stack">
        <h1>Runs</h1>
        <div class="box inside stack-s">
          <p>No runs yet.</p>
          <p>
            ${models?.length
              ? html`<a class="button" href="#/models">Choose a model to benchmark</a>`
              : html`<a class="button" href="#/models">Add a model</a>`}
          </p>
        </div>
      </div>
    `;
  return html`
    <div class="stack">
      <div class="head">
        <h1>Runs</h1>
        <a class="button" href="/api/v1/runs/export.csv" download>Download CSV</a>
      </div>
      <${Problem} error=${error} retry=${reload} />
      <section class="box">
        <div class="bar">
          <span>
            ${runs && html`<${Shown} page=${runs} />`}
            ${" "}<span class="quiet">
              ${runs?.total > runs?.items.length ? "Filter by model or status to find older ones. " : ""}Select two or more to compare.
            </span>
          </span>
          <div class="row">
            <label>
              Model
              <select value=${filter.model_id} onChange=${choose("model_id")}>
                <option value="">All</option>
                ${models?.map((m) => html`<option value=${m.id}>${m.name}:${m.version}</option>`)}
              </select>
            </label>
            <label>
              Status
              <select value=${filter.status} onChange=${choose("status")}>
                <option value="">All</option>
                ${Object.entries(STATUSES).map(([key, text]) => html`<option value=${key}>${text}</option>`)}
              </select>
            </label>
          </div>
        </div>
        ${picked.length > 0 && html`<${Selection} picked=${picked} clear=${() => setPicked([])} />`}
        ${!runs && !error && html`<div class="inside"><${Loading} /></div>`}
        ${runs?.items.length > 0 && html`<${RunTable} runs=${runs.items} selected=${ids} onSelect=${toggle} />`}
        ${runs &&
        !runs.items.length &&
        html`<p class="inside">
          No run matches these filters. <button class="link" onClick=${() => setFilter({ model_id: "", status: "" })}>Show all runs</button>
        </p>`}
        ${runs?.total > runs?.items.length &&
        html`<p class="bar foot small quiet"><span>Sorting covers the ${runs.items.length} runs shown. The CSV has all ${runs.total.toLocaleString("en-US")}.</span></p>`}
      </section>
    </div>
  `;
}

/** Stays in view in a long list, and keeps what was picked while the filters change. */
function Selection({ picked, clear }) {
  const [first] = picked;
  return html`
    <div class="bar sticky selecting">
      <span role="status">
        <b>${picked.length} of ${MOST} selected.</b> Baseline: ${first.model_name}:${first.model_version} on
        ${" "}${BACKENDS[first.config.backend] ?? first.config.backend} <span class="mono">${first.id}</span>
      </span>
      <div class="row">
        <button onClick=${clear}>Clear</button>
        <button
          class="primary"
          disabled=${picked.length < 2}
          onClick=${() => go(`/compare?runs=${picked.map((r) => r.id).join(",")}`)}
        >
          ${picked.length < 2 ? "Select one more" : `Compare ${picked.length} runs`}
        </button>
      </div>
    </div>
  `;
}
