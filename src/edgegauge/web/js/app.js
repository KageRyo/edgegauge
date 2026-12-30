import { html, render, useEffect, useState } from "../vendor/htm-preact.js";
import { ComparePage } from "./pages/compare.js";
import { MachinePage } from "./pages/machine.js";
import { ModelPage } from "./pages/model.js";
import { ModelsPage } from "./pages/models.js";
import { RunPage } from "./pages/run.js";
import { RunsPage } from "./pages/runs.js";

const NAVIGATION = [
  ["models", "Models"],
  ["runs", "Runs"],
  ["compare", "Compare"],
  ["machine", "This machine"],
];

function route() {
  const [path, query = ""] = location.hash.replace(/^#\/?/, "").split("?");
  const [section = "models", id] = path.split("/").map(decodeURIComponent);
  return { section: section || "models", id, query: new URLSearchParams(query) };
}

function page({ section, id, query }) {
  if (section === "models") return id ? html`<${ModelPage} key=${id} id=${id} />` : html`<${ModelsPage} />`;
  if (section === "runs") return id ? html`<${RunPage} key=${id} id=${id} />` : html`<${RunsPage} />`;
  if (section === "compare") return html`<${ComparePage} key=${query.get("runs")} query=${query} />`;
  if (section === "machine") return html`<${MachinePage} />`;
  return html`<h1>Page not found</h1><p><a href="#/models">Go to the models</a></p>`;
}

function App() {
  const [current, setCurrent] = useState(route);
  useEffect(() => {
    const update = () => {
      setCurrent(route());
      scrollTo(0, 0);
      // Keyboard and screen reader users continue at the new page, not in the old position.
      document.querySelector("main").focus({ preventScroll: true });
    };
    addEventListener("hashchange", update);
    return () => removeEventListener("hashchange", update);
  }, []);
  useEffect(() => {
    const name = NAVIGATION.find(([key]) => key === current.section)?.[1];
    document.title = name ? `${name} | EdgeGauge` : "EdgeGauge";
  }, [current.section]);
  return html`
    <header class="top"><div>
      <a class="brand" href="#/models">EdgeGauge</a>
      <nav aria-label="Main">
        ${NAVIGATION.map(
          ([key, label]) =>
            html`<a href=${`#/${key}`} aria-current=${current.section === key ? "page" : undefined}>${label}</a>`,
        )}
      </nav>
    </div></header>
    <main tabindex="-1">${page(current)}</main>
  `;
}

render(html`<${App} />`, document.getElementById("app"));
