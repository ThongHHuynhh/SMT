// App shell: left nav rail, hash routing, light/dark theme.
import { useEffect, useRef, useState, type ReactNode } from "react";
import { CatalogProvider } from "./catalog";
import { unsavedWork } from "./lib/dirty";
import { DeploymentsPage } from "./pages/DeploymentsPage";
import { EditorPage } from "./pages/EditorPage";
import { EventsPage } from "./pages/EventsPage";
import { LabelPage } from "./pages/LabelPage";
import { LivePage } from "./pages/LivePage";
import { MetricsPage } from "./pages/MetricsPage";
import { RunPage } from "./pages/RunPage";
import { TeachPage } from "./pages/TeachPage";

type Route = "editor" | "run" | "live" | "metrics" | "label" | "teach" | "deployments" | "events";

const icon = (d: string) => (
  <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
    <path d={d} />
  </svg>
);

const NAV: { route: Route; label: string; tip: string; icon: ReactNode }[] = [
  { route: "editor", label: "Editor", tip: "Build and deploy node graphs", icon: icon("M5 6h4v4H5zM15 14h4v4h-4zM9 8h3a2 2 0 0 1 2 2v4a2 2 0 0 0 2 2") },
  { route: "run", label: "Run", tip: "Run a graph on a video and inspect the timeline", icon: icon("M7 5l12 7-12 7z") },
  { route: "live", label: "Live", tip: "Monitor the station camera with the deployed graph", icon: icon("M3 7h12v10H3zM15 10l6-3v10l-6-3") },
  { route: "metrics", label: "Metrics", tip: "Counts, rates and times per hour, shift or day", icon: icon("M5 20V10M12 20V4M19 20v-7") },
  { route: "label", label: "Label", tip: "Mark procedure steps in videos", icon: icon("M4 12h16M8 8v8M16 8v8") },
  { route: "teach", label: "Teach", tip: "Teach steps from demo videos and score them on test videos", icon: icon("M4 19V9l8-5 8 5v10M9 19v-6h6v6") },
  { route: "deployments", label: "Deploys", tip: "Deployment revisions and rollback", icon: icon("M12 3v12M7 10l5 5 5-5M5 21h14") },
  { route: "events", label: "Events", tip: "Stored events, newest first", icon: icon("M4 6h16M4 12h16M4 18h10") },
];

function readRoute(): Route {
  const r = window.location.hash.replace(/^#\/?/, "").split(/[/?]/)[0];
  return NAV.some((n) => n.route === r) ? (r as Route) : "editor";
}

function initialTheme(): "light" | "dark" {
  try {
    const t = localStorage.getItem("vi-theme");
    if (t === "light" || t === "dark") return t;
  } catch {
    /* storage blocked */
  }
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function App() {
  const [route, setRoute] = useState<Route>(readRoute);
  const [theme, setTheme] = useState(initialTheme);

  // Leaving a page with unsaved work asks first (nav clicks, back/forward, typed URLs, tab close).
  const routeRef = useRef(route);
  routeRef.current = route;
  useEffect(() => {
    const onHash = () => {
      const next = readRoute();
      if (next === routeRef.current) return;
      const unsaved = unsavedWork();
      if (unsaved && !window.confirm(`Discard unsaved ${unsaved}?`)) {
        history.replaceState(null, "", `#/${routeRef.current}`);
        return;
      }
      setRoute(next);
    };
    const onUnload = (e: BeforeUnloadEvent) => {
      if (unsavedWork()) e.preventDefault();
    };
    window.addEventListener("hashchange", onHash);
    window.addEventListener("beforeunload", onUnload);
    return () => {
      window.removeEventListener("hashchange", onHash);
      window.removeEventListener("beforeunload", onUnload);
    };
  }, []);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("vi-theme", theme);
    } catch {
      /* storage blocked */
    }
  }, [theme]);

  return (
    <CatalogProvider>
      <div className="grid h-full grid-cols-[64px_minmax(0,1fr)]">
        <nav className="flex flex-col items-center gap-1 border-r border-line bg-panel py-2" aria-label="Pages" data-testid="nav">
          {NAV.map((n) => (
            <a
              key={n.route}
              href={`#/${n.route}`}
              title={n.tip}
              aria-current={route === n.route ? "page" : undefined}
              className={`flex h-12 w-14 flex-col items-center justify-center gap-0.5 rounded-lg text-[10px] no-underline ${
                route === n.route ? "bg-accent text-accent-fg" : "text-muted hover:bg-raised hover:text-fg"
              }`}
            >
              {n.icon}
              {n.label}
            </a>
          ))}
          <button
            type="button"
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            title={theme === "dark" ? "Light theme" : "Dark theme"}
            aria-label="Toggle theme"
            className="mt-auto flex h-9 w-9 items-center justify-center rounded-full text-muted hover:bg-raised hover:text-fg"
          >
            {theme === "dark" ? icon("M12 4V2M12 22v-2M4 12H2M22 12h-2M5.6 5.6 4.2 4.2M19.8 19.8l-1.4-1.4M5.6 18.4l-1.4 1.4M19.8 4.2l-1.4 1.4M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8z") : icon("M20 14.5A8 8 0 0 1 9.5 4 8 8 0 1 0 20 14.5z")}
          </button>
        </nav>
        <main className="flex min-h-0 min-w-0 flex-col" data-testid="main">
          {route === "editor" && <EditorPage />}
          {route === "run" && <RunPage />}
          {route === "live" && <LivePage />}
          {route === "metrics" && <MetricsPage />}
          {route === "label" && <LabelPage />}
          {route === "teach" && <TeachPage />}
          {route === "deployments" && <DeploymentsPage />}
          {route === "events" && <EventsPage />}
        </main>
      </div>
    </CatalogProvider>
  );
}
