import { html } from "../../vendor/htm-preact.js";
import { request, useAction, useResource } from "../api.js";
import { BACKENDS, bytes, plural, sameAsCpu, shape, when } from "../format.js";
import { go, mostlyOnCpu, Notice, Placement, Problem, RunForm, RunTable } from "../parts.js";

const active = (page) => page.items.some((r) => r.status === "queued" || r.status === "running");

export function ModelPage({ id }) {
  const { data: model, error } = useResource(`/models/${id}`);
  const { data: environment, error: busy } = useResource("/environment");
  const { data: runs } = useResource(`/runs?model_id=${id}`, (page) => (active(page) ? 1500 : 0));
  const [remove, removal] = useAction(async () => {
    const extra = runs?.total ? ` and its ${plural(runs.total, "run")}` : "";
    if (!confirm(`Delete ${model.name}:${model.version}${extra}?`)) return;
    await request("DELETE", `/models/${id}`);
    go("/models");
  });
  if (!model) return html`<${Problem} error=${error} />`;

  const cpuBound = model.checks.find((c) => c.ok && mostlyOnCpu(c));
  return html`
    <div class="stack">
      <div class="head">
        <div>
          <h1>${model.name}:${model.version}</h1>
          <p class="quiet">Added ${when(model.created_at)}</p>
        </div>
        <button onClick=${remove} disabled=${removal.busy}>Delete model</button>
      </div>
      <${Problem} error=${removal.error} />

      <section class="panel stack-s">
        <h2>Measure this model</h2>
        ${environment
          ? html`<${RunForm} model=${model} environment=${environment} />`
          : html`<p class="quiet">
              ${busy?.code === "benchmark_running"
                ? "Another program is measuring on this machine. The settings appear when it has finished."
                : (busy?.message ?? "Looking for usable backends.")}
            </p>`}
      </section>

      ${runs?.items.length > 0 &&
      html`<section class="stack-s">
        <h2>Runs</h2>
        <${RunTable} runs=${runs.items} showModel=${false} />
      </section>`}

      <div class="columns">
        <section class="stack-s">
          <h2>Interface</h2>
          <table>
            <tbody>
              ${[
                ["Input", model.inputs],
                ["Output", model.outputs],
              ].flatMap(([role, specs]) =>
                specs.map(
                  (s) => html`<tr>
                    <td class="quiet">${role}</td>
                    <td class="name">${s.name}</td>
                    <td>${s.dtype}</td>
                    <td>${shape(s.shape)}</td>
                  </tr>`,
                ),
              )}
            </tbody>
          </table>
          ${Object.keys(model.dims).length > 0 &&
          html`<p class="small quiet">
            Tested with ${Object.entries(model.dims).map(([k, v]) => `${k} = ${v}`).join(", ")}.
          </p>`}
        </section>

        <section class="stack-s">
          <h2>Backend check</h2>
          ${model.checks.map(
            (c) => html`
              <div>
                <p>
                  <b>${BACKENDS[c.backend] ?? c.backend}</b>
                  ${c.ok ? html` <span class="good">works</span>` : html` <span class="bad">failed</span>`}
                </p>
                ${c.ok ? html`<${Placement} placement=${c.placement} operators=${c.operators} />
                      ${Number.isFinite(c.cpu_difference) && html`<p class="small">${sameAsCpu(c.cpu_difference)}</p>`}` : html`<p class="small">${c.message}</p>`}
              </div>
            `,
          )}
          ${cpuBound &&
          html`<${Notice} kind="warning">
            Selecting CUDA will not say much about the GPU here. ONNX Runtime has no GPU version of most operators in
            this model and runs them on the CPU, with copies in between.
            ${model.operators.QLinearConv &&
            " The cause is the QOperator format (QLinearConv). Export the 8-bit model in the QDQ format to run it on a GPU."}
          <//>`}
        </section>
      </div>

      <section class="stack-s">
        <h2>File</h2>
        <dl class="facts">
          <dt>SHA-256</dt>
          <dd><code>${model.sha256}</code></dd>
          <dt>Size</dt>
          <dd>${bytes(model.size_bytes)}</dd>
          <dt>Format</dt>
          <dd>
            IR version ${model.ir_version},
            ${" "}${Object.entries(model.opsets).map(([k, v]) => `${k} opset ${v}`).join(", ")}
          </dd>
          ${model.producer && html`<dt>Made with</dt><dd>${model.producer}</dd>`}
          <dt>Operators</dt>
          <dd>${Object.entries(model.operators).map(([k, n]) => `${k} ${n}`).join(", ")}</dd>
        </dl>
      </section>
    </div>
  `;
}
