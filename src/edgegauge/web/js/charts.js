import { html, useEffect, useMemo, useRef, useState } from "../vendor/htm-preact.js";
import { ms, number } from "./format.js";

export const SERIES = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)"];

// Scales

export function linear([d0, d1], [r0, r1]) {
  const span = d1 - d0 || 1;
  const scale = (v) => r0 + ((v - d0) / span) * (r1 - r0);
  scale.invert = (p) => d0 + ((p - r0) / (r1 - r0)) * span;
  return scale;
}

export function log([d0, d1], range) {
  const inner = linear([Math.log(d0), Math.log(d1)], range);
  const scale = (v) => inner(Math.log(Math.max(v, 1e-9)));
  scale.invert = (p) => Math.exp(inner.invert(p));
  return scale;
}

function ticks([low, high], count) {
  const raw = (high - low) / count || 1;
  const base = 10 ** Math.floor(Math.log10(raw));
  const step = base * ([1, 2, 5, 10].find((m) => m * base >= raw) ?? 10);
  const found = [];
  for (let v = Math.ceil(low / step) * step; v <= high + step * 1e-6; v += step)
    found.push(Number(v.toPrecision(12)));
  return found;
}

function logTicks([low, high]) {
  const find = (marks) => {
    const found = [];
    for (let e = Math.floor(Math.log10(low)); e <= Math.ceil(Math.log10(high)); e++)
      for (const m of marks) {
        const v = Number((m * 10 ** e).toPrecision(6));
        if (v >= low * 0.999 && v <= high * 1.001) found.push(v);
      }
    return found;
  };
  const few = find([1]);
  return few.length >= 4 ? few : find([1, 2, 5]);
}

/** Widen a range to the next 1-2-5 steps, so that a log axis starts and ends on a tick. */
export function niceLog(low, high) {
  const steps = [1, 2, 5, 10];
  const floor = (v) => {
    const base = 10 ** Math.floor(Math.log10(v));
    return base * steps.findLast((s) => s * base <= v * 1.0001);
  };
  const ceil = (v) => {
    const base = 10 ** Math.floor(Math.log10(v));
    return base * steps.find((s) => s * base >= v * 0.9999);
  };
  const [a, b] = [floor(low), ceil(high)];
  return a === b ? [a, b * 2] : [a, b];
}

const tickLabel = (v) => (v >= 1000 ? `${number(v / 1000).replace(/\.0+$/, "")}K` : String(v));

// Frame

function useWidth() {
  const ref = useRef(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)));
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, []);
  return [ref, width];
}

/**
 * A plot area with axes, a pointer readout and margins.
 * `draw({ width, height })` returns the scales, marks, axis ticks and a `hover(px, py)` function
 * that returns `{ x, y, lines: [{ value, label, color }], marks }` for the nearest data.
 */
function Plot({ height, margin, label, draw, deps }) {
  const [ref, width] = useWidth();
  const [pointer, setPointer] = useState(null);
  const inner = {
    width: Math.max(width - margin.left - margin.right, 10),
    height: height - margin.top - margin.bottom,
  };
  const plot = useMemo(() => (width ? draw(inner) : null), [width, ...deps]);
  const found = pointer && plot?.hover?.(pointer.x, pointer.y);

  const move = (event) => {
    const box = ref.current.getBoundingClientRect();
    setPointer({ x: event.clientX - box.left - margin.left, y: event.clientY - box.top - margin.top });
  };
  const flip = found && found.x > inner.width * 0.6;

  return html`
    <div class="chart" ref=${ref} style=${{ height: `${height}px` }}>
      ${plot &&
      html`
        <svg
          width=${width}
          height=${height}
          role="img"
          aria-label=${label}
          onPointerMove=${move}
          onPointerLeave=${() => setPointer(null)}
        >
          <rect width=${width} height=${height} fill="transparent" />
          <g transform=${`translate(${margin.left},${margin.top})`}>
            ${plot.yTicks?.map(
              (t) => html`
                <line class="grid-line" x2=${inner.width} y1=${t.at} y2=${t.at} />
                <text x="-8" y=${t.at + 4} text-anchor="end">${t.text}</text>
              `,
            )}
            ${plot.xTicks?.map(
              (t) => html`
                ${t.line && html`<line class="grid-line" y2=${inner.height} x1=${t.at} x2=${t.at} />`}
                <text x=${t.at} y=${inner.height + 18} text-anchor="middle">${t.text}</text>
              `,
            )}
            ${plot.xTitle &&
            html`<text x=${inner.width} y=${inner.height + 36} text-anchor="end">${plot.xTitle}</text>`}
            ${plot.marks}
            ${found?.marks}
          </g>
        </svg>
        ${found &&
        html`
          <div
            class="tip"
            style=${{
              top: `${Math.max(0, found.y + margin.top - 14)}px`,
              left: flip ? "auto" : `${found.x + margin.left + 14}px`,
              right: flip ? `${width - found.x - margin.left + 14}px` : "auto",
            }}
          >
            ${found.lines.map(
              (l) => html`
                <div>
                  ${l.color && html`<span class="key" style=${{ background: l.color }}></span>`}
                  <b>${l.value}</b><span class="quiet">${l.label}</span>
                </div>
              `,
            )}
          </div>
        `}
      `}
    </div>
  `;
}

export function Legend({ items }) {
  return html`
    <div class="legend">
      ${items.map(
        (i) => html`<span><span class="key" style=${{ background: i.color }}></span>${i.label}</span>`,
      )}
    </div>
  `;
}

// The gauge: how many times as long a run takes as the baseline. The scale is logarithmic, so that
// twice as fast and twice as slow are equally far from the middle.

const GAUGE = { height: 34, track: 22, edge: 34 };

function gaugeScale(rows, width) {
  const all = rows.flatMap((r) => [r.factor, ...r.rounds]);
  const low = Math.min(-1, Math.floor(Math.log2(Math.min(...all, 1))));
  const high = Math.max(1, Math.ceil(Math.log2(Math.max(...all, 1))));
  const steps = Array.from({ length: high - low + 1 }, (_, i) => low + i);
  return { x: log([2 ** low, 2 ** high], [GAUGE.edge, width - GAUGE.edge]), steps };
}

const stepLabel = (step) => (step === 0 ? "same" : `${2 ** Math.abs(step)}× ${step < 0 ? "faster" : "slower"}`);

/**
 * One needle per run. `rows` have a name, a colour, a result to show and, if the run can be
 * compared, a factor and the factors of its rounds. `limit` is the allowed change in percent.
 */
export function Gauge({ rows, limit }) {
  const [ref, width] = useWidth();
  // The needles start at the baseline and swing out once, which shows where they are read from.
  const [swung, setSwung] = useState(false);
  useEffect(() => {
    if (!width) return undefined;
    const timer = setTimeout(() => setSwung(true), 60);
    return () => clearTimeout(timer);
  }, [width > 0]);
  const measured = rows.filter((r) => r.factor);
  const { x, steps } = gaugeScale(measured, Math.max(width, 200));
  const every = width / steps.length < 78 ? 2 : 1;
  const share = 1 + limit / 100;
  return html`
    <div class="gauge">
      ${rows.map(
        (r) => html`
          <div class="gauge-row">
            <p class="gauge-name">${r.name}</p>
            <div class="gauge-track">
              ${width > 0 &&
              r.factor &&
              html`<svg width=${width} height=${GAUGE.height} aria-hidden="true">
                <rect class="gauge-band" x=${x(1 / share)} y=${GAUGE.track - 9} width=${x(share) - x(1 / share)} height="18" />
                <line class="axis-line" x1=${x(2 ** steps[0])} x2=${x(2 ** steps.at(-1))} y1=${GAUGE.track} y2=${GAUGE.track} />
                <line class="gauge-zero" x1=${x(1)} x2=${x(1)} y1=${GAUGE.track - 9} y2=${GAUGE.track + 9} />
                ${r.rounds.map((f) => html`<circle cx=${x(f)} cy=${GAUGE.track} r="4" fill=${r.color} opacity="0.45" />`)}
                <g class="gauge-needle" style=${{ transform: `translateX(${swung ? x(r.factor) : x(1)}px)` }}>
                  <path d=${`M-7 0H7L0 ${GAUGE.track - 9}Z`} fill=${r.color} />
                  <line y1=${GAUGE.track - 10} y2=${GAUGE.track + 9} stroke=${r.color} stroke-width="3" />
                </g>
              </svg>`}
            </div>
            <div class="gauge-result">${r.result}</div>
          </div>
        `,
      )}
      <div class="gauge-row" aria-hidden="true">
        <div class="gauge-track" ref=${ref}>
          ${width > 0 &&
          measured.length > 0 &&
          html`<div class="chart"><svg width=${width} height="22">
            ${steps
              .filter((s) => s % every === 0)
              .map((s) => html`
                <line class="axis-line" x1=${x(2 ** s)} x2=${x(2 ** s)} y2="5" />
                <text x=${x(2 ** s)} y="18" text-anchor="middle">${stepLabel(s)}</text>
              `)}
          </svg></div>`}
        </div>
      </div>
    </div>
  `;
}

// The latency ruler: p50, p95 and p99 of a run on a log scale. Rows in one table share the scale.

export function rulerDomain(runs, extra = []) {
  const values = runs.flatMap((r) => {
    const l = r.summary?.latency_ms.inference;
    return l ? [l.p50, l.p99, ...extra] : [];
  });
  return values.length ? niceLog(Math.min(...values), Math.max(...values)) : null;
}

const RULER_WIDTH = 190;

export function RulerScale({ domain }) {
  const x = log(domain, [6, RULER_WIDTH - 6]);
  const marks = logTicks(domain);
  // Leave out labels that would touch: keep the ends and every label with enough room.
  const shown = marks.filter((v, i) => i === 0 || x(v) - x(marks[i - 1]) > 26 || i === marks.length - 1);
  return html`
    <div class="chart ruler">
      <svg width=${RULER_WIDTH} height="24" aria-hidden="true">
        ${minorTicks(domain).map(
          (v) => html`<line class="axis-line" x1=${x(v)} x2=${x(v)} y1="20" y2="24" />`,
        )}
        ${marks.map((v) => html`<line class="axis-line" x1=${x(v)} x2=${x(v)} y1="16" y2="24" />`)}
        ${shown.map(
          (v) => html`<text x=${x(v)} y="11" text-anchor="middle">${tickLabel(v)}</text>`,
        )}
      </svg>
    </div>
  `;
}

function minorTicks([low, high]) {
  const found = [];
  for (let e = Math.floor(Math.log10(low)); e <= Math.ceil(Math.log10(high)); e++)
    for (let m = 1; m < 10; m++) {
      const v = m * 10 ** e;
      if (v >= low * 0.999 && v <= high * 1.001) found.push(v);
    }
  return found;
}

export function Ruler({ latency, domain, color = SERIES[0] }) {
  const x = log(domain, [6, RULER_WIDTH - 6]);
  const text = `p50 ${ms(latency.p50)}, p95 ${ms(latency.p95)}, p99 ${ms(latency.p99)}`;
  return html`
    <div class="chart ruler" title=${text}>
      <svg width=${RULER_WIDTH} height="20" role="img" aria-label=${text}>
        <line class="grid-line" x1="6" x2=${RULER_WIDTH - 6} y1="10" y2="10" />
        <line x1=${x(latency.p50)} x2=${x(latency.p99)} y1="10" y2="10" stroke=${color} stroke-width="2" />
        <rect
          x=${x(latency.p50)}
          y="6"
          width=${Math.max(x(latency.p95) - x(latency.p50), 1)}
          height="8"
          rx="2"
          fill=${color}
          opacity="0.45"
        />
        <rect x=${x(latency.p50) - 1.5} y="2" width="3" height="16" rx="1" fill=${color} />
        <circle cx=${x(latency.p99)} cy="10" r="3" fill=${color} />
      </svg>
    </div>
  `;
}

// Charts of one run

export function Histogram({ histogram, latency }) {
  const { upper_ms: top, counts: all, beyond } = histogram;
  const draw = ({ width, height }) => {
    const x = linear([0, top], [0, width]);
    // Join neighbours on narrow screens, so that bars stay wide enough to see.
    const join = width / all.length < 6 ? 2 : 1;
    const bins = all.filter((_, i) => i % join === 0).map((n, i) => n + (join === 2 ? (all[i * 2 + 1] ?? 0) : 0));
    const y = linear([0, Math.max(...bins)], [height, 0]);
    const step = width / bins.length;
    // Percentile labels sit on separate lines, because p50 and p95 are often close together.
    const lines = ["p50", "p95", "p99"].map((key, i) => ({ key, at: x(latency[key]), line: i }));
    return {
      xTicks: ticks([0, top], Math.max(3, width / 110)).map((t) => ({ at: x(t), text: tickLabel(t) })),
      xTitle: "Inference latency (ms)",
      marks: html`
        ${bins.map((n, i) =>
          n
            ? html`<path d=${column(i * step + 1, y(n), step - 2, height - y(n))} fill=${SERIES[0]} />`
            : null,
        )}
        <line class="axis-line" x2=${width} y1=${height} y2=${height} />
        ${lines.map(
          (l) => html`
            <line class="reference" x1=${l.at} x2=${l.at} y1=${-10 - (2 - l.line) * 16} y2=${height} />
            <text class="strong" x=${l.at + 5} y=${-1 - (2 - l.line) * 16}>
              ${l.key} ${ms(latency[l.key])}
            </text>
          `,
        )}
      `,
      hover: (px) => {
        const i = Math.floor(px / step);
        if (i < 0 || i >= bins.length) return null;
        const range = [i, i + 1].map((n) => number((n / bins.length) * top));
        return {
          x: (i + 0.5) * step,
          y: y(bins[i]),
          marks: html`<rect x=${i * step} width=${step} height=${height} fill="var(--ink)" opacity="0.07" />`,
          lines: [
            { value: String(bins[i]), label: "inferences" },
            { value: range.join("–"), label: "ms" },
          ],
        };
      },
    };
  };
  return html`
    <${Plot}
      height=${260}
      margin=${{ top: 52, right: 76, bottom: 42, left: 4 }}
      label=${`Distribution of inference latency. Median ${ms(latency.p50)}, p99 ${ms(latency.p99)}.`}
      draw=${draw}
      deps=${[histogram]}
    />
    ${beyond > 0 &&
    html`<p class="small quiet">
      ${beyond} slower ${beyond === 1 ? "inference is" : "inferences are"} outside this range. The slowest
      took ${ms(latency.max)}.
    </p>`}
  `;
}

/** A bar with rounded top corners that stands on the baseline. */
function column(x, y, width, height) {
  const r = Math.min(3, width / 2, height);
  return `M${x},${y + height}v${-(height - r)}q0,${-r} ${r},${-r}h${width - 2 * r}q${r},0 ${r},${r}v${height - r}z`;
}

export function Sequence({ samples }) {
  const good = samples.filter((s) => s.ok);
  const rounds = [...new Set(samples.map((s) => s.round))];
  const draw = ({ width, height }) => {
    const values = good.map((s) => s.inference_ms);
    const domain = niceLog(Math.min(...values), Math.max(...values));
    const y = log(domain, [height, 0]);
    const x = linear([0, samples.length - 1], [3, width - 3]);
    const at = new Map(samples.map((s, i) => [s, x(i)]));
    const starts = rounds.map((r) => ({ round: r, at: at.get(samples.find((s) => s.round === r)) }));
    return {
      yTicks: logTicks(domain).map((t) => ({ at: y(t), text: tickLabel(t) })),
      xTicks: starts.map((s, i) => ({
        at: (s.at + (starts[i + 1]?.at ?? width)) / 2,
        text: width / starts.length > 60 ? `Round ${s.round}` : String(s.round),
      })),
      marks: html`
        ${starts
          .slice(1)
          .map((s) => html`<line class="axis-line" x1=${s.at} x2=${s.at} y2=${height} />`)}
        ${good.map(
          (s) =>
            html`<circle cx=${at.get(s)} cy=${y(s.inference_ms)} r="2" fill=${SERIES[0]} opacity="0.55" />`,
        )}
      `,
      hover: (px, py) => {
        let best = null;
        let distance = 30 ** 2;
        for (const s of good) {
          const d = (at.get(s) - px) ** 2 + (y(s.inference_ms) - py) ** 2;
          if (d < distance) [best, distance] = [s, d];
        }
        if (!best) return null;
        const [cx, cy] = [at.get(best), y(best.inference_ms)];
        return {
          x: cx,
          y: cy,
          marks: html`<circle cx=${cx} cy=${cy} r="5" fill=${SERIES[0]} stroke="var(--panel)" stroke-width="2" />`,
          lines: [
            { value: ms(best.inference_ms), label: `round ${best.round}, inference ${best.seq + 1}` },
          ],
        };
      },
    };
  };
  return html`
    <${Plot}
      height=${230}
      margin=${{ top: 10, right: 8, bottom: 26, left: 44 }}
      label="Latency of each inference in the order it was measured, on a logarithmic scale."
      draw=${draw}
      deps=${[samples]}
    />
  `;
}

/** One resource over time. Rounds follow each other, and the measured part has a wash. */
export function ResourceLine({ timeline, field, unit }) {
  const points = [];
  let offset = 0;
  for (const part of timeline) {
    for (const p of part.points)
      if (p[field] !== null && p[field] !== undefined)
        points.push({ t: offset + p.t, value: p[field], phase: p.phase, round: part.round });
    offset += (part.points.at(-1)?.t ?? 0) + 0.15;
  }
  if (points.length < 2) return html`<p class="quiet small">The run was too short to sample this.</p>`;
  const draw = ({ width, height }) => {
    const x = linear([0, points.at(-1).t], [0, width]);
    const scale = ticks([0, Math.max(...points.map((p) => p.value), 0.001) * 1.08], 3);
    const y = linear([0, Math.max(scale.at(-1), ...points.map((p) => p.value))], [height, 0]);
    const rounds = timeline.map((part) => points.filter((p) => p.round === part.round));
    return {
      yTicks: scale.map((t) => ({ at: y(t), text: tickLabel(t) })),
      xTicks: ticks([0, points.at(-1).t], Math.max(2, width / 90)).map((t) => ({
        at: x(t),
        text: `${t} s`,
      })),
      marks: rounds.map((list) => {
        const measured = list.filter((p) => p.phase === "measuring");
        const line = list.map((p) => `${x(p.t).toFixed(1)},${y(p.value).toFixed(1)}`).join("L");
        return html`
          ${measured.length > 0 &&
          html`<rect
            x=${x(measured[0].t)}
            width=${Math.max(2, x(measured.at(-1).t) - x(measured[0].t))}
            height=${height}
            fill=${SERIES[0]}
            opacity="0.1"
          />`}
          ${list.length > 1 &&
          html`<path d=${`M${line}`} fill="none" stroke=${SERIES[0]} stroke-width="2" stroke-linejoin="round" />`}
        `;
      }),
      hover: (px) => {
        const t = x.invert(px);
        const p = points.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a));
        return {
          x: x(p.t),
          y: y(p.value),
          marks: html`
            <line class="axis-line" x1=${x(p.t)} x2=${x(p.t)} y2=${height} />
            <circle cx=${x(p.t)} cy=${y(p.value)} r="4" fill=${SERIES[0]} stroke="var(--panel)" stroke-width="2" />
          `,
          lines: [{ value: `${number(p.value)} ${unit}`, label: `round ${p.round}, ${p.phase}` }],
        };
      },
    };
  };
  return html`
    <${Plot}
      height=${130}
      margin=${{ top: 8, right: 14, bottom: 26, left: 44 }}
      label=${`Resource use over time in ${unit}.`}
      draw=${draw}
      deps=${[timeline]}
    />
  `;
}

// Charts that compare runs

/** One row per run: a dot for each round, and a bar mark for the value over all rounds. */
export function RoundDots({ rows, unit, limit }) {
  const all = rows.flatMap((r) => [r.value, ...r.rounds]).filter((v) => v !== null);
  const rowHeight = 34;
  const draw = ({ width, height }) => {
    const top = Math.max(...all, limit ?? 0) * 1.06;
    const x = linear([0, top], [0, width]);
    const middle = (i) => i * rowHeight + rowHeight / 2;
    return {
      xTicks: ticks([0, top], Math.max(2, width / 80)).map((t) => ({ at: x(t), text: tickLabel(t), line: true })),
      marks: html`
        ${limit !== null &&
        limit !== undefined &&
        html`<line class="reference" x1=${x(limit)} x2=${x(limit)} y1="0" y2=${height} />`}
        ${rows.map(
          (r, i) => html`
            <line class="grid-line" x2=${x(r.value)} y1=${middle(i)} y2=${middle(i)} />
            ${r.rounds.map(
              (v) => html`<circle
                cx=${x(v)}
                cy=${middle(i)}
                r="5"
                fill=${r.color}
                stroke="var(--panel)"
                stroke-width="1.5"
                opacity="0.75"
              />`,
            )}
            <rect x=${x(r.value) - 1.5} y=${middle(i) - 12} width="3" height="24" rx="1" fill="var(--ink)" />
          `,
        )}
      `,
      hover: (px, py) => {
        const i = Math.floor(py / rowHeight);
        const row = rows[i];
        if (!row) return null;
        return {
          x: x(row.value),
          y: middle(i),
          lines: [
            { value: `${number(row.value)} ${unit}`, label: row.label, color: row.color },
            { value: row.rounds.map(number).join(", "), label: "per round" },
          ],
        };
      },
    };
  };
  return html`
    <${Plot}
      height=${rows.length * rowHeight + 26}
      margin=${{ top: 0, right: 12, bottom: 26, left: 6 }}
      label=${rows.map((r) => `${r.label}: ${number(r.value)} ${unit}`).join("; ")}
      draw=${draw}
      deps=${[rows, limit]}
    />
  `;
}

/** Share of inferences that finished within a given time, one line per run. */
export function Distribution({ series }) {
  const draw = ({ width, height }) => {
    const sorted = series.map((s) => ({ ...s, values: [...s.values].sort((a, b) => a - b) }));
    const at = (list, q) => list[Math.min(list.length - 1, Math.floor(q * list.length))];
    const domain = niceLog(
      Math.min(...sorted.map((s) => s.values[0])),
      Math.max(...sorted.map((s) => at(s.values, 0.995))),
    );
    const x = log(domain, [0, width]);
    const y = linear([0, 1], [height, 0]);
    const share = (list, value) => {
      let low = 0;
      let high = list.length;
      while (low < high) {
        const mid = (low + high) >> 1;
        if (list[mid] <= value) low = mid + 1;
        else high = mid;
      }
      return low / list.length;
    };
    return {
      yTicks: [0, 0.25, 0.5, 0.75, 1].map((t) => ({ at: y(t), text: `${t * 100}%` })),
      xTicks: logTicks(domain).map((t) => ({ at: x(t), text: tickLabel(t) })),
      xTitle: "Inference latency (ms, logarithmic)",
      marks: sorted.map((s) => {
        const points = [];
        for (let px = 0; px <= width; px += 2)
          points.push(`${px},${y(share(s.values, x.invert(px))).toFixed(1)}`);
        return html`<path d=${`M${points.join("L")}`} fill="none" stroke=${s.color} stroke-width="2" stroke-linejoin="round" />`;
      }),
      hover: (px) => {
        if (px < 0 || px > width) return null;
        const value = x.invert(px);
        return {
          x: px,
          y: 20,
          marks: html`<line class="axis-line" x1=${px} x2=${px} y2=${height} />`,
          lines: [
            { value: `Within ${ms(value)}`, label: "" },
            ...sorted.map((s) => ({
              value: `${(share(s.values, value) * 100).toFixed(1)}%`,
              label: s.label,
              color: s.color,
            })),
          ],
        };
      },
    };
  };
  return html`
    <${Plot}
      height=${280}
      margin=${{ top: 10, right: 14, bottom: 42, left: 44 }}
      label=${`Cumulative latency distribution of ${series.map((s) => s.label).join(", ")}.`}
      draw=${draw}
      deps=${[series]}
    />
  `;
}
