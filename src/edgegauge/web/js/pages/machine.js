import { html } from "../../vendor/htm-preact.js";
import { useAction, useResource, request } from "../api.js";
import { plural } from "../format.js";
import { Loading, Notice, Problem, Scroll, State } from "../parts.js";
import { MachineFacts } from "./run.js";

export function MachinePage() {
  const { data, error, reload } = useResource("/environment");
  const [refresh, { busy, error: failure }] = useAction(async () => {
    await request("POST", "/environment/refresh");
    await reload();
  });
  return html`
    <div class="stack">
      <div class="head">
        <h1>This machine</h1>
        ${data && html`<button onClick=${refresh} disabled=${busy}>${busy ? "Checking backends" : "Check backends again"}</button>`}
      </div>
      <${Problem} error=${failure ?? error} retry=${data ? null : reload} />
      ${!data && !error && html`<${Loading}>Trying every backend with one inference<//>`}
      ${data && html`<${Machine} data=${data} />`}
    </div>
  `;
}

function Machine({ data }) {
  const { limits, backends } = data;
  const noGpu = !backends.some((b) => b.device === "gpu" && b.available);
  return html`
    <section class="box">
      <div class="bar"><h2>Backends</h2></div>
      <${Scroll} label="Backends">
        <table>
          <thead>
            <tr><th>Backend</th><th>Status</th><th class="wide">Runs on</th><th>Version</th></tr>
          </thead>
          <tbody>
            ${backends.map(
              (b) => html`<tr key=${b.id}>
                <td><b>${b.label}</b></td>
                <td>
                  <${State} icon=${b.available ? "check" : "dash"} tone=${b.available ? "good" : "quiet"}>
                    ${b.available ? "Available" : "Not available"}
                  <//>
                  ${b.reason && html`<details><summary>Reason</summary><p class="measure">${b.reason}</p></details>`}
                </td>
                <td class="wide">${b.available ? (b.device === "gpu" ? data.gpu?.name : data.cpu) : ""}</td>
                <td class="mono">${b.version?.replace(/^\D+/, "")}</td>
              </tr>`,
            )}
          </tbody>
        </table>
      <//>
    </section>
    ${noGpu &&
    html`<${Notice}>
      No usable NVIDIA GPU was found. Benchmarks run on the CPU. To add the GPU, install with
      ${" "}<code>uv sync --extra gpu</code> or start the GPU container, then check the backends again.
    <//>`}
    <div class="columns">
      <section class="box">
        <div class="bar"><h2>Hardware and system</h2></div>
        <${MachineFacts} environment=${data} runtimes=${false} />
      </section>
      <section class="box">
        <div class="bar"><h2>Limits</h2></div>
        <dl class="facts">
          <dt>Model file</dt><dd>${limits.max_model_mb} MB</dd>
          <dt>Input per batch</dt><dd>${limits.max_input_mb} MB</dd>
          <dt>Memory per run</dt><dd>${limits.max_memory_mb} MB</dd>
          <dt>Time per run</dt><dd>${plural(limits.max_run_seconds, "second")}</dd>
          <dt>Queue</dt><dd>${plural(limits.max_queued_runs, "run")}</dd>
        </dl>
        <p class="bar foot small quiet"><span>Set with <code>EDGEGAUGE_*</code> variables before the server starts.</span></p>
      </section>
    </div>
  `;
}
