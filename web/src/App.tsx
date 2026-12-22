import { useEffect, useState } from "react";

import { Bolt, Moon, Sun } from "./components/Icons";
import { useGatewayOnline } from "./lib/api";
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
  return localStorage.getItem("theme") === "light" ? "light" : "dark";
}

export function App() {
  const [path, setPath] = useState(currentPath);
  const [theme, setTheme] = useState<Theme>(initialTheme);
  const online = useGatewayOnline();
  const page = PAGES.find((p) => p.path === path) ?? PAGES[0];
  const gpu = latestKernelFile?.environment.gpu.replace("NVIDIA GeForce ", "");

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
    window.scrollTo({ top: 0 });
  }, [page]);

  return (
    <>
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
      <header className="header">
        <div className="header-inner">
          <a className="brand" href="#/overview">
            <span className="brand-mark">
              <Bolt size={17} />
            </span>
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
          <div className="header-end">
            {gpu && (
              <span className="chip chip-env" title={online ? "Gateway online" : "Gateway offline"}>
                <span className={online ? "dot" : "dot dot-off"} />
                {gpu}
              </span>
            )}
            <button
              type="button"
              className="icon-button"
              onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            >
              {theme === "dark" ? <Sun /> : <Moon />}
            </button>
          </div>
        </div>
      </header>
      <main id="main" className="main" tabIndex={-1}>
        <div key={page.path}>{page.render()}</div>
      </main>
    </>
  );
}
