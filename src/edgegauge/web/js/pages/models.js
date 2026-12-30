import { html, useState } from "../../vendor/htm-preact.js";
import { request, useAction, useResource } from "../api.js";
import { BACKENDS, bytes, plural, shape } from "../format.js";
import { Field, go, Notice, Problem } from "../parts.js";

export function ModelsPage() {
  const { data: models, error } = useResource("/models");
  const [adding, setAdding] = useState(false);
  const empty = models?.length === 0;
  return html`
    <div class="stack">
      <div class="head">
        <h1>Models</h1>
        ${models && !empty && !adding && html`<button class="primary" onClick=${() => setAdding(true)}>Add model</button>`}
      </div>
      <${Problem} error=${error} />
      ${empty &&
      html`<p class="measure">
        Add an ONNX file to start. EdgeGauge checks it, runs one inference on every backend this machine has, and then
        you can measure it. No model at hand? Run <code>python examples/fetch_models.py</code> to download three small
        public ones.
      </p>`}
      ${(adding || empty) && html`<${AddModel} onCancel=${empty ? null : () => setAdding(false)} />`}
      ${models?.length > 0 && html`<${ModelTable} models=${models} />`}
    </div>
  `;
}

function ModelTable({ models }) {
  return html`
    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th>Version</th>
            <th class="wide">Inputs</th>
            <th class="num">Size</th>
            <th class="num wide">Operators</th>
            <th>Works on</th>
            <th class="wide">SHA-256</th>
          </tr>
        </thead>
        <tbody>
          ${models.map(
            (m) => html`
              <tr key=${m.id}>
                <td class="name"><a href=${`#/models/${m.id}`}>${m.name}</a></td>
                <td>${m.version}</td>
                <td class="wide">${m.inputs.map((i) => html`<div>${i.dtype} ${shape(i.shape)}</div>`)}</td>
                <td class="num">${bytes(m.size_bytes)}</td>
                <td class="num wide">${m.node_count}</td>
                <td>${m.checks.filter((c) => c.ok).map((c) => BACKENDS[c.backend] ?? c.backend).join(", ")}</td>
                <td class="wide"><code title=${m.sha256}>${m.sha256.slice(0, 12)}</code></td>
              </tr>
            `,
          )}
        </tbody>
      </table>
    </div>
  `;
}

function AddModel({ onCancel }) {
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
    <form class="panel stack-s" onSubmit=${add} aria-label="Add a model">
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
          This model accepts inputs of different sizes. Choose the ${plural(needed.length, "size")} to use for tests.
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
      <div class="row">
        <button class="primary" disabled=${busy}>${busy ? "Checking the model" : "Add model"}</button>
        ${onCancel && html`<button type="button" onClick=${onCancel} disabled=${busy}>Cancel</button>`}
        ${busy && html`<span class="quiet">This runs one inference per backend and can take a few seconds.</span>`}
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
