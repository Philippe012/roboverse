import { useEffect, useState } from "react";

import { latestKernelFile } from "./lib/results";
import { Kernels } from "./pages/Kernels";
import { LiveGpu } from "./pages/LiveGpu";
import { Overview } from "./pages/Overview";
import { Playground } from "./pages/Playground";
import { WebGpu } from "./pages/WebGpu";

const PAGES = [
  { path: "overview", title: "Overview", render: () => <Overview /> },
  { path: "kernels", title: "Kernels", render: () => <Kernels /> },
  { path: "live", title: "Live GPU", render: () => <LiveGpu /> },
  { path: "playground", title: "Playground", render: () => <Playground /> },
  { path: "webgpu", title: "WebGPU", render: () => <WebGpu /> },
] as const;

type Theme = "light" | "dark";

function currentPath(): string {
  return window.location.hash.replace(/^#\/?/, "") || "overview";
}

function initialTheme(): Theme {
  const saved = localStorage.getItem("theme");
  if (saved === "light" || saved === "dark") return saved;
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function App() {
  const [path, setPath] = useState(currentPath);
  const [theme, setTheme] = useState<Theme>(initialTheme);
  const page = PAGES.find((p) => p.path === path) ?? PAGES[0];

  useEffect(() => {
    const onHash = () => setPath(currentPath());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("theme", theme);
  }, [theme]);

  useEffect(() => {
    document.title = `${page.title} · Roboverse`;
    document.getElementById("main")?.focus({ preventScroll: true });
  }, [page]);

  const env = latestKernelFile?.environment;

  return (
    <div className="shell">
      <a
        className="skip-link"
        href="#main"
        onClick={(e) => {
          e.preventDefault();
          document.getElementById("main")?.focus();
        }}
      >
        Skip to content
      </a>
      <header className="sidebar">
        <a className="brand" href="#/overview">
          <img src="/favicon.svg" width="24" height="24" alt="" />
          Roboverse
        </a>
        <nav className="nav" aria-label="Main">
          {PAGES.map((p) => (
            <a
              key={p.path}
              href={`#/${p.path}`}
              aria-current={p.path === page.path ? "page" : undefined}
            >
              {p.title}
            </a>
          ))}
        </nav>
        <div className="sidebar-footer">
          {env && (
            <span className="env">
              {env.gpu.replace("NVIDIA GeForce ", "")}
              <br />
              Driver {env.driver} · CUDA {env.cuda}
            </span>
          )}
          <button
            type="button"
            className="button button-quiet"
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
          >
            {theme === "dark" ? "Light theme" : "Dark theme"}
          </button>
        </div>
      </header>
      <main id="main" className="main" tabIndex={-1}>
        {page.render()}
      </main>
    </div>
  );
}
