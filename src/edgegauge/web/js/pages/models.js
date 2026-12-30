import { html, useEffect, useState } from "../../vendor/htm-preact.js";
import { request, useAction, useResource } from "../api.js";
import { BACKENDS, bytes, ms, plural, when } from "../format.js";
import { Field, go, Loading, mostlyOnCpu, Notice, Problem, Scroll, Status } from "../parts.js";

export function ModelsPage() {
  const { data: models, error, reload } = useResource("/models");
  const latest = useLatest(models);
  const [adding, setAdding] = useState(false);
  const empty = models?.length === 0;
  return html`
    <div class="stack">
      <div class="head">
        <h1>Models</h1>
        ${models && !empty && !adding && html`<button class="primary" onClick=${() => setAdding(true)}>Add model</button>`}
      </div>
      <${Problem} error=${error} retry=${reload} />
      ${!models && !error && html`<${Loading} />`}
      ${(adding || empty) && html`<${AddModel} first=${empty} onCancel=${empty ? null : () => setAdding(false)} />`}
      ${models?.length > 0 && html`<${ModelTable} models=${models} latest=${latest} />`}
    </div>
  `;
}

/**
 * The last run of every model by its id, null if there is none. The newest runs cover most models.
 * The others are asked for one by one, so that an old result is never taken for a missing one.
 */
function useLatest(models) {
  const [latest, setLatest] = useState(new Map());
  useEffect(() => {
    if (!models?.length) return undefined;
    let current = true;
    const add = (id, run) => current && setLatest((old) => new Map(old).set(id, run));
    const load = async () => {
      const newest = await request("GET", "/runs?limit=100");
      const found = new Map();
      for (const run of newest.items) if (!found.has(run.model_id)) found.set(run.model_id, run);
      const complete = newest.total <= newest.items.length;
      for (const { id } of models) if (complete && !found.has(id)) found.set(id, null);
      if (current) setLatest(found);
      for (const { id } of models)
        if (current && !found.has(id)) add(id, (await request("GET", `/runs?limit=1&model_id=${id}`)).items[0] ?? null);
    };
    // The list of models is useful without this column.
    load().catch(() => {});
    return () => {
      current = false;
    };
  }, [models]);
  return latest;
}

function ModelTable({ models, latest }) {
  return html`
    <section class="box">
      <${Scroll} label="Models">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th class="wide">Version</th>
              <th class="wide">Runs on</th>
              <th class="num wide">Size</th>
              <th>Last run</th>
              <th class="wide"><span class="spoken">Action</span></th>
            </tr>
          </thead>
          <tbody>
            ${models.map((m) => {
              const run = latest.get(m.id);
              const latency = run?.summary?.latency_ms.inference;
              return html`
                <tr key=${m.id}>
                  <td class="name"><a href=${`#/models/${m.id}`}>${m.name}</a><div class="narrow mono">${m.version}</div></td>
                  <td class="mono wide">${m.version}</td>
                  <td class="wide">
                    ${m.checks.filter((c) => c.ok).map((c) => (BACKENDS[c.backend] ?? c.backend) + (mostlyOnCpu(c) ? " (mostly on the CPU)" : "")).join(", ")}
                  </td>
                  <td class="num wide">${bytes(m.size_bytes)}</td>
                  <td>
                    ${run
                      ? html`<a href=${`#/runs/${run.id}`}>${latency ? `${ms(latency.p50)} on ${BACKENDS[run.config.backend] ?? run.config.backend}` : html`<${Status} run=${run} />`}</a>
                          <small>${when(run.created_at)}</small>`
                      : run === null && html`<span class="quiet">Never</span>`}
                  </td>
                  <td class="num wide"><a class="button" href=${`#/models/${m.id}`} aria-label=${`Benchmark ${m.name}:${m.version}`}>Benchmark</a></td>
                </tr>
              `;
            })}
          </tbody>
        </table>
      <//>
    </section>
  `;
}

function AddModel({ first, onCancel }) {
  const [file, setFile] = useState(null);
  const [name, setName] = useState("");
  const [version, setVersion] = useState("1");
  const [needed, setNeeded] = useState([]);
  const [dims, setDims] = useState({});

  const choose = (event) => {
    const chosen = event.target.files[0] ?? null;
    setFile(chosen);
    setNeeded([]);
    setDims({});
    if (chosen && !name) setName(suggestName(chosen.name));
  };
  const [add, { busy, error }] = useAction(async (event) => {
    event.preventDefault();
    const body = new FormData();
    body.append("name", name);
    body.append("version", version);
    body.append("dims", JSON.stringify(Object.fromEntries(needed.map((d) => [d, Number(dims[d])]))));
    body.append("file", file);
    try {
      const model = await request("POST", "/models", body);
      go(`/models/${model.id}`);
    } catch (failure) {
      if (failure.code === "dimension_required") {
        setNeeded((old) => [...old, ...failure.details.dims.filter((d) => !old.includes(d))]);
        return;
      }
      throw failure;
    }
  });

  return html`
    <form class="box" onSubmit=${add} aria-label="Add a model">
      <div class="bar"><h2>Add a model</h2></div>
      <div class="inside stack-s" style=${{ maxWidth: "760px" }}>
      ${first &&
      html`<p>
        Add an ONNX file to start. No model at hand? <code>python examples/fetch_models.py</code> downloads three
        small ones.
      </p>`}
      <div class="fields">
        <${Field} label="ONNX file" type="file" accept=".onnx" required onChange=${choose} />
        <${Field}
          label="Name"
          hint="The same for all versions"
          required
          maxlength="64"
          value=${name}
          onInput=${(e) => setName(e.target.value)}
        />
        <${Field}
          label="Version"
          hint="For example 2 or int8"
          required
          maxlength="64"
          value=${version}
          onInput=${(e) => setVersion(e.target.value)}
        />
      </div>
      ${needed.length > 0 &&
      html`
        <${Notice} kind="warning">
          The input size of this model is not fixed. Enter ${needed.length > 1 ? "the sizes" : "a size"} to test with.
        <//>
        <div class="fields">
          ${needed.map(
            (d) => html`<${Field}
              label=${d}
              type="number"
              min="1"
              max="1000000"
              required
              value=${dims[d] ?? ""}
              onInput=${(e) => setDims({ ...dims, [d]: e.target.value })}
            />`,
          )}
        </div>
      `}
      <${Problem} error=${error} />
      </div>
      <div class="bar foot">
        <div class="row">
          <button class="primary" disabled=${busy}>${busy ? "Checking the model" : "Add model"}</button>
          ${onCancel && html`<button type="button" onClick=${onCancel} disabled=${busy}>Cancel</button>`}
          ${busy && html`<span class="quiet" role="status">Running one inference on every backend.</span>`}
        </div>
      </div>
    </form>
  `;
}

function suggestName(fileName) {
  return fileName
    .replace(/\.onnx$/i, "")
    .replace(/[^A-Za-z0-9._-]+/g, "-")
    .replace(/^[^A-Za-z0-9]+/, "")
    .slice(0, 64);
}
