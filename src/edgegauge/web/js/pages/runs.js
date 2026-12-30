import { html, useState } from "../../vendor/htm-preact.js";
import { useResource } from "../api.js";
import { BACKENDS } from "../format.js";
import { go, Problem, RunTable } from "../parts.js";

const active = (page) => page.items.some((r) => r.status === "queued" || r.status === "running");

export function RunsPage() {
  const { data: models } = useResource("/models");
  const [filter, setFilter] = useState({ model_id: "", status: "" });
  const query = new URLSearchParams(Object.entries(filter).filter(([, v]) => v));
  const { data: runs, error } = useResource(`/runs?limit=200&${query}`, (page) => (active(page) ? 1500 : 0));
  const [selected, setSelected] = useState([]);
  const toggle = (id) =>
    setSelected((old) => (old.includes(id) ? old.filter((i) => i !== id) : [...old, id]));
  const filtered = filter.model_id || filter.status;

  if (runs && !runs.total && !filtered)
    return html`
      <div class="stack-s">
        <h1>Runs</h1>
        <p class="measure">
          Nothing has been measured yet. ${models?.length
            ? html`<a href="#/models">Choose a model</a> and start a benchmark.`
            : html`<a href="#/models">Add a model</a> first, then start a benchmark.`}
        </p>
      </div>
    `;
  return html`
    <div class="stack">
      <div class="head">
        <h1>Runs</h1>
        <a class="button" href="/api/v1/runs/export.csv" download>Download CSV</a>
      </div>
      <${Problem} error=${error} />
      <div class="fields">
        <label>
          Model
          <select value=${filter.model_id} onChange=${(e) => setFilter({ ...filter, model_id: e.target.value })}>
            <option value="">All models</option>
            ${models?.map((m) => html`<option value=${m.id}>${m.name}:${m.version}</option>`)}
          </select>
        </label>
        <label>
          Status
          <select value=${filter.status} onChange=${(e) => setFilter({ ...filter, status: e.target.value })}>
            <option value="">Any status</option>
            ${["queued", "running", "completed", "failed", "cancelled"].map(
              (s) => html`<option value=${s}>${s === "queued" ? "Waiting" : s[0].toUpperCase() + s.slice(1)}</option>`,
            )}
          </select>
        </label>
      </div>
      ${runs?.items.length > 0 &&
      html`<div class="stack-s">
        <p class="quiet">Select two to four runs to compare them.</p>
        <${RunTable} runs=${runs.items} selected=${selected} onSelect=${toggle} />
      </div>`}
      ${runs && !runs.items.length && html`<p>No run matches these filters.</p>`}
      ${runs?.total > runs?.items.length &&
      html`<p class="quiet small">Showing the newest ${runs.items.length} of ${runs.total}. The CSV has all of them.</p>`}
      ${selected.length > 0 && html`<${Selection} ids=${selected} runs=${runs?.items ?? []} clear=${() => setSelected([])} />`}
    </div>
  `;
}

/** Stays at the bottom of the window, so that it is in reach anywhere in a long list. */
function Selection({ ids, runs, clear }) {
  const first = runs.find((r) => r.id === ids[0]);
  return html`
    <div class="selection">
      <p role="status">
        ${first && html`Baseline: <b>${first.model_name}:${first.model_version}</b> on ${BACKENDS[first.config.backend]}. `}
        ${ids.length < 2 && "Select at least one more."}
      </p>
      <div class="row">
        <button onClick=${clear}>Clear</button>
        <button class="primary" disabled=${ids.length < 2} onClick=${() => go(`/compare?runs=${ids.join(",")}`)}>
          Compare ${ids.length < 2 ? "" : `${ids.length} `}runs
        </button>
      </div>
    </div>
  `;
}
