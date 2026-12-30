import { html } from "../../vendor/htm-preact.js";
import { request, useAction, useResource } from "../api.js";
import { BACKENDS, bytes, difference, plural, shape, when } from "../format.js";
import { compatibility, go, Loading, mostlyOnCpu, Notice, Operators, Placement, Problem, RunForm, RunTable, Scroll, Shown, State } from "../parts.js";

const active = (page) => page.items.some((r) => r.status === "queued" || r.status === "running");

export function ModelPage({ id }) {
  const { data: model, error, reload } = useResource(`/models/${id}`);
  const { data: environment, error: busy, reload: detect } = useResource("/environment");
  const { data: runs } = useResource(`/runs?limit=200&model_id=${id}`, (page) => (active(page) ? 1500 : 0));
  const [remove, removal] = useAction(async () => {
    const extra = runs?.total ? ` and its ${plural(runs.total, "run")}` : "";
    if (!confirm(`Delete ${model.name}:${model.version}${extra}?`)) return;
    await request("DELETE", `/models/${id}`);
    go("/models");
  });
  if (!model)
    return html`<div class="stack">
      <h1>Model</h1>
      ${error ? html`<${Problem} error=${error} retry=${reload} /><p><a href="#/models">All models</a></p>` : html`<${Loading} />`}
    </div>`;

  return html`
    <div class="stack">
      <div class="head">
        <h1>${model.name}<span class="quiet">:${model.version}</span></h1>
        <button class="danger" onClick=${remove} disabled=${removal.busy}>Delete model</button>
      </div>
      <${Problem} error=${removal.error} />
      <div class="aside">
        ${environment
          ? html`<${RunForm} model=${model} environment=${environment} />`
          : html`<div class="box">
              <div class="bar"><h2>New benchmark</h2></div>
              <div class="inside">
                ${busy?.code === "benchmark_running"
                  ? html`<${Notice}>Another program is measuring on this machine. The settings appear when it is done.<//>`
                  : busy
                    ? html`<${Problem} error=${busy} retry=${detect} />`
                    : html`<${Loading}>Trying every backend with one inference<//>`}
              </div>
            </div>`}
        <${About} model=${model} />
      </div>
      ${environment && html`<${Compatibility} model=${model} backends=${environment.backends} />`}
      <section class="box">
        <div class="bar"><h2>Runs</h2>${runs && html`<span class="quiet small"><${Shown} page=${runs} /></span>`}</div>
        ${runs?.items.length > 0
          ? html`<${RunTable} runs=${runs.items} showModel=${false} />`
          : html`<div class="inside quiet">${runs ? "Not measured yet." : html`<${Loading} />`}</div>`}
      </section>
    </div>
  `;
}

function About({ model }) {
  const tensors = (list) => list.map((s) => html`<div>${s.name}: ${s.dtype} ${shape(s.shape)}</div>`);
  const tested = Object.entries(model.dims);
  return html`
    <section class="box">
      <div class="bar"><h2>Model file</h2></div>
      <dl class="facts">
        <dt>Input</dt><dd>${tensors(model.inputs)}</dd>
        <dt>Output</dt><dd>${tensors(model.outputs)}</dd>
        ${tested.length > 0 && html`<dt>Tested with</dt><dd>${tested.map(([k, v]) => `${k} = ${v}`).join(", ")}</dd>`}
        <dt>Size</dt><dd>${bytes(model.size_bytes)}, ${plural(model.node_count, "operator")}</dd>
        <dt>Added</dt><dd>${when(model.created_at)}</dd>
        <dt>SHA-256</dt><dd class="mono">${model.sha256}</dd>
        <dt>Format</dt>
        <dd>
          <details>
            <summary>ONNX, IR version ${model.ir_version}</summary>
            ${model.producer && html`<p>Made with ${model.producer}</p>`}
            <p>${Object.entries(model.opsets).map(([k, v]) => `${k} opset ${v}`).join(", ")}</p>
          </details>
        </dd>
        <dt>Operators</dt>
        <dd>
          <details>
            <summary>${plural(Object.keys(model.operators).length, "kind")}</summary>
            ${Object.entries(model.operators).map(([k, n]) => `${n} ${k}`).join(", ")}
          </details>
        </dd>
      </dl>
    </section>
  `;
}

function Compatibility({ model, backends }) {
  return html`
    <section class="box">
      <div class="bar">
        <h2>Backend compatibility</h2>
        <span class="quiet small">From one inference on every backend</span>
      </div>
      <${Scroll} label="Backend compatibility">
        <table>
          <thead>
            <tr>
              <th>Backend</th>
              <th>Status</th>
              <th>Where the nodes run</th>
              <th class="wide">Output against the CPU</th>
            </tr>
          </thead>
          <tbody>
            ${backends.map((b) => {
              const { check, state, icon, tone } = compatibility(model, b);
              const slow = mostlyOnCpu(check);
              return html`<tr key=${b.id} class="tall">
                <td><b>${BACKENDS[b.id] ?? b.label}</b></td>
                <td><${State} icon=${icon} tone=${tone}>${state}<//></td>
                <td>
                  ${check?.ok && html`<${Placement} placement=${check.placement} operators=${check.operators} />`}
                  ${slow && html`<p class="unsure">Most nodes have no CUDA version and run on the CPU.</p>`}
                  <${More} check=${check} backend=${b} slow=${slow} quantized=${model.operators.QLinearConv} />
                </td>
                <td class="wide">${Number.isFinite(check?.cpu_difference) ? difference(check.cpu_difference) : ""}</td>
              </tr>`;
            })}
          </tbody>
        </table>
      <//>
    </section>
  `;
}

/** The technical part, closed until somebody wants it */
function More({ check, backend, slow, quantized }) {
  const reason = !backend.available ? backend.reason : check && !check.ok ? check.message : null;
  if (reason)
    return html`<details>
      <summary>Reason</summary>
      <p class="measure">${reason}</p>
      ${!backend.available && html`<p><a href="#/machine">This machine</a></p>`}
    </details>`;
  if (!check || !Object.keys(check.operators ?? {}).length) return null;
  return html`<details>
    <summary>Operators</summary>
    <${Operators} operators=${check.operators} />
    ${slow &&
    html`<p class="measure">
      The copies between CPU and GPU cost extra time.
      ${quantized && " The model is quantized in the QOperator format (QLinearConv). In the QDQ format more of it runs on the GPU."}
    </p>`}
  </details>`;
}
