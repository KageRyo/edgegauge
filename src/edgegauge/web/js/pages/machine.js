import { html } from "../../vendor/htm-preact.js";
import { useAction, useResource, request } from "../api.js";
import { plural } from "../format.js";
import { Notice, Problem } from "../parts.js";
import { MachineFacts } from "./run.js";

export function MachinePage() {
  const { data, error, reload } = useResource("/environment");
  const [refresh, { busy, error: failure }] = useAction(async () => {
    await request("GET", "/environment?refresh=true");
    await reload();
  });
  if (!data)
    return html`<h1>This machine</h1>
      ${error ? html`<${Problem} error=${error} />` : html`<p>Trying each backend with a real inference.</p>`}`;
  const { limits } = data;
  const gpu = data.backends.find((b) => b.device === "gpu");
  return html`
    <div class="stack">
      <div class="head">
        <h1>This machine</h1>
        <button onClick=${refresh} disabled=${busy}>${busy ? "Checking" : "Check again"}</button>
      </div>
      <${Problem} error=${failure} />
      <section class="stack-s">
        <h2>Backends</h2>
        <p class="quiet measure">
          A backend counts as available only after it has run an inference. Being listed by ONNX Runtime is not enough.
        </p>
        ${data.backends.map(
          (b) => html`<div>
            <p>
              <b>${b.label}</b>
              ${b.available ? html` <span class="good">available</span>` : html` <span class="unsure">not available</span>`}
            </p>
            ${b.reason && html`<p class="small measure">${b.reason}</p>`}
          </div>`,
        )}
        ${gpu &&
        !gpu.available &&
        html`<${Notice}>
          Everything works on the CPU. To add an NVIDIA GPU, install the GPU build with
          ${" "}<code>uv sync --extra gpu</code> or start the GPU container, then check again.
        <//>`}
      </section>
      <section class="stack-s">
        <h2>Hardware and software</h2>
        <${MachineFacts} environment=${data} />
      </section>
      <section class="stack-s">
        <h2>Limits</h2>
        <dl class="facts">
          <dt>Model file</dt><dd>up to ${limits.max_model_mb} MB</dd>
          <dt>Input per batch</dt><dd>up to ${limits.max_input_mb} MB</dd>
          <dt>Memory per run</dt><dd>up to ${limits.max_memory_mb} MB, then the run is stopped</dd>
          <dt>Time per run</dt><dd>up to ${plural(limits.max_run_seconds, "second")}</dd>
          <dt>Queue</dt><dd>up to ${plural(limits.max_queued_runs, "waiting run")}</dd>
        </dl>
        <p class="small quiet">Change them with EDGEGAUGE_* environment variables before starting the server.</p>
      </section>
    </div>
  `;
}
