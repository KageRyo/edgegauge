/** Three significant digits are enough for a measurement with this much noise. */
export function number(value) {
  if (value === null || value === undefined) return "–";
  const size = Math.abs(value);
  if (size >= 1000) return Math.round(value).toLocaleString("en-US");
  if (size >= 100) return value.toFixed(0);
  if (size >= 10) return value.toFixed(1);
  if (size >= 1) return value.toFixed(2);
  if (size === 0) return "0";
  return value.toPrecision(2);
}

export const ms = (value) => (value === null || value === undefined ? "–" : `${number(value)} ms`);

export const percent = (value, digits = 0) =>
  value === null || value === undefined ? "–" : `${value.toFixed(digits)}%`;

export const change = (value) =>
  value === null || value === undefined ? "–" : `${value > 0 ? "+" : ""}${value.toFixed(1)}%`;

export function bytes(size) {
  return size >= 1024 ** 2 ? `${(size / 1024 ** 2).toFixed(1)} MB` : `${Math.ceil(size / 1024)} KB`;
}

export function megabytes(value) {
  if (value === null || value === undefined) return "–";
  return value >= 10240 ? `${(value / 1024).toFixed(1)} GB` : `${Math.round(value).toLocaleString("en-US")} MB`;
}

export function when(iso) {
  return new Date(iso).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export const shape = (dims) => (dims ? `[${dims.join(", ")}]` : "not declared");

export const plural = (count, word) => `${count.toLocaleString("en-US")} ${word}${count === 1 ? "" : "s"}`;

export const BACKENDS = { cpu: "CPU", cuda: "CUDA", tensorrt: "TensorRT" };

export const difference = (share) => (share < 0.0005 ? "Same" : `${(share * 100).toFixed(share < 0.1 ? 1 : 0)}% different`);

/** How far the results of a backend are from those of the CPU. */
export const sameAsCpu = (difference) =>
  difference < 0.0005
    ? "The results match those of the CPU."
    : `The results differ from those of the CPU by ${(difference * 100).toFixed(difference < 0.1 ? 1 : 0)}%.`;

/**
 * The command that repeats a run, with every option spelled out so later defaults cannot change it.
 * Names of inputs and dimensions come from the model file. Shells quote differently, so if a name
 * has special characters there is no command to copy.
 */
export function command(run) {
  const c = run.config;
  const parts = [
    `edgegauge run ${run.model_name}:${run.model_version}`,
    `--backend ${c.backend}`,
    `--batch-size ${c.batch_size}`,
    `--concurrency ${c.concurrency}`,
    `--warmup ${c.warmup}`,
    `--iterations ${c.iterations}`,
    `--rounds ${c.rounds}`,
    `--seed ${c.seed}`,
  ];
  // TensorRT has neither of these settings.
  if (c.backend !== "tensorrt")
    parts.push(`--threads ${c.intra_op_threads}`, `--optimization ${c.graph_optimization}`);
  const names = [...Object.keys(c.dims), ...Object.keys(c.input_ranges)];
  if (!names.every((name) => /^[\w.:/-]+$/.test(name))) return null;
  for (const [name, size] of Object.entries(c.dims)) parts.push(`--dim ${name}=${size}`);
  for (const [name, [low, high]] of Object.entries(c.input_ranges))
    parts.push(`--input-range ${name}=${low}:${high}`);
  return parts.join(" ");
}
