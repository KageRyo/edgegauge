import { html, useState } from "../../vendor/htm-preact.js";
import { useResource } from "../api.js";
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
        <div class="row">
          <a class="button" href="/api/v1/runs/export.csv" download>Download CSV</a>
          <button
            class="primary"
            disabled=${selected.length < 2}
            onClick=${() => go(`/compare?runs=${selected.join(",")}`)}
          >
            ${selected.length < 2 ? "Select runs to compare" : `Compare ${selected.length} runs`}
          </button>
        </div>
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
      html`<${RunTable} runs=${runs.items} selected=${selected} onSelect=${toggle} />`}
      ${runs && !runs.items.length && html`<p>No run matches these filters.</p>`}
      ${runs?.total > runs?.items.length &&
      html`<p class="quiet small">Showing the newest ${runs.items.length} of ${runs.total}. The CSV has all of them.</p>`}
    </div>
  `;
}
