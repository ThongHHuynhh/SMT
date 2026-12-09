// App shell: left nav rail, hash routing, light/dark theme.
import { useEffect, useRef, useState, type ReactNode } from "react";
import { CatalogProvider } from "./catalog";
import { TabbedPage, type SubTab } from "./components/subtabs";
import { unsavedWork } from "./lib/dirty";
import { AlertsPage } from "./pages/AlertsPage";
import { DevicesPage, StationsPage } from "./pages/CamerasPage";
import { DashboardPage } from "./pages/DashboardPage";
import { DeploymentsPage } from "./pages/DeploymentsPage";
import { EditorPage } from "./pages/EditorPage";
import { EventsPage } from "./pages/EventsPage";
import { InspectionsPage } from "./pages/InspectionsPage";
import { ModelCallsPage } from "./pages/ModelCallsPage";
import { OccurrencesPage } from "./pages/OccurrencesPage";
import { LabelPage } from "./pages/LabelPage";
import { LivePage } from "./pages/LivePage";
import { MetricsPage } from "./pages/MetricsPage";
import { RunPage } from "./pages/RunPage";
import { TeachPage } from "./pages/TeachPage";
import { WorkflowPage } from "./pages/WorkflowPage";

type Route = "editor" | "run" | "steps" | "cameras" | "live" | "results";

/** Sub-pages per page; the first is the default. */
const SUBS: Partial<Record<Route, SubTab[]>> = {
  steps: [
    { key: "label", label: "Label", tip: "Mark where each step happens in a video" },
    { key: "teach", label: "Teach", tip: "Teach the steps from demo videos and score them on test videos" },
  ],
  cameras: [
    { key: "devices", label: "Devices", tip: "Cameras of this PC: scan, add, name" },
    { key: "stations", label: "Stations", tip: "Group cameras into stations; a camera is in one station" },
  ],
  live: [
    { key: "camera", label: "Camera", tip: "Run the deployed graph on the station camera" },
    { key: "workflow", label: "Workflow", tip: "The running workflow: end results per camera, each node's results, inputs and outputs (last 2 minutes, memory only)" },
    { key: "deployments", label: "Deployments", tip: "Deployed graph revisions and rollback" },
  ],
  results: [
    { key: "dashboard", label: "Dashboard", tip: "Your dashboard per station, camera, workflow and node" },
    { key: "metrics", label: "Metrics", tip: "Counts, rates and times per hour, shift or day" },
    { key: "events", label: "Events", tip: "Every stored event, newest first, with where it came from" },
    { key: "alerts", label: "Alerts", tip: "Alerts raised by the Event manager: acknowledge, close, play the clip" },
    { key: "inspections", label: "Inspections", tip: "Each check's outcome with its evidence; correct it with a reason" },
    { key: "actions", label: "Actions", tip: "Counted and uncertain actions with the evidence sent to the model; correct them" },
    { key: "calls", label: "Model calls", tip: "What each vision model was given and said, and the verdict read from it (Live and editor runs, memory only)" },
  ],
};

// Old addresses (bookmarks) of pages that became sub-pages.
const MOVED: Record<string, [Route, string]> = {
  label: ["steps", "label"], teach: ["steps", "teach"], deployments: ["live", "deployments"],
  metrics: ["results", "metrics"], events: ["results", "events"],
};

const icon = (d: string) => (
  <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
    <path d={d} />
  </svg>
);

const NAV: { route: Route; label: string; tip: string; icon: ReactNode }[] = [
  { route: "editor", label: "Editor", tip: "Build and deploy node graphs", icon: icon("M5 6h4v4H5zM15 14h4v4h-4zM9 8h3a2 2 0 0 1 2 2v4a2 2 0 0 0 2 2") },
  { route: "run", label: "Run", tip: "Run a graph on a video and inspect the timeline", icon: icon("M7 5l12 7-12 7z") },
  { route: "steps", label: "Steps", tip: "Label procedure steps in videos and teach them", icon: icon("M4 12h16M8 8v8M16 8v8") },
  { route: "cameras", label: "Cameras", tip: "Cameras of this PC and the stations they belong to", icon: icon("M4 8h3l2-2h6l2 2h3v11H4zM12 10.5a3 3 0 1 0 0 6 3 3 0 0 0 0-6z") },
  { route: "live", label: "Live", tip: "Station camera with the deployed graph, its results per node, and deployments", icon: icon("M3 7h12v10H3zM15 10l6-3v10l-6-3") },
  { route: "results", label: "Results", tip: "Metrics, events and alerts stored by the live camera", icon: icon("M5 20V10M12 20V4M19 20v-7") },
];

type Place = { route: Route; sub: string };
const placeKey = (p: Place) => (p.sub ? `${p.route}/${p.sub}` : p.route);

function readPlace(): Place {
  const [r = "", s = ""] = window.location.hash.replace(/^#\/?/, "").split("?")[0]!.split("/");
  const moved = Object.hasOwn(MOVED, r) ? MOVED[r] : undefined;
  const route: Route = moved ? moved[0] : NAV.some((n) => n.route === r) ? (r as Route) : "editor";
  const subs = Object.hasOwn(SUBS, route) ? SUBS[route] : undefined;
  const sub = moved ? moved[1] : subs?.some((t) => t.key === s) ? s : subs?.[0]?.key ?? "";
  return { route, sub };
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
  const [place, setPlace] = useState<Place>(readPlace);
  const { route, sub } = place;
  const [theme, setTheme] = useState(initialTheme);

  // Leaving a page with unsaved work asks first (nav clicks, back/forward, typed URLs, tab close).
  const placeRef = useRef(place);
  placeRef.current = place;
  useEffect(() => {
    const onHash = () => {
      const next = readPlace();
      if (placeKey(next) === placeKey(placeRef.current)) {
        history.replaceState(null, "", `#/${placeKey(next)}`); // same page under an old address
        return;
      }
      const unsaved = unsavedWork();
      if (unsaved && !window.confirm(`Discard unsaved ${unsaved}?`)) {
        history.replaceState(null, "", `#/${placeKey(placeRef.current)}`);
        return;
      }
      setPlace(next);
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
  // Show the canonical address (old bookmarks such as #/events become #/results/events).
  useEffect(() => {
    const want = `#/${placeKey(place)}`;
    if (window.location.hash !== want) history.replaceState(null, "", want);
  }, [place]);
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
          {SUBS[route] && (
            <TabbedPage tabs={SUBS[route]!} active={sub} hrefFor={(k) => `#/${route}/${k}`}>
              {sub === "label" && <LabelPage />}
              {sub === "teach" && <TeachPage />}
              {sub === "devices" && <DevicesPage />}
              {sub === "stations" && <StationsPage />}
              {sub === "camera" && <LivePage />}
              {sub === "workflow" && <WorkflowPage />}
              {sub === "deployments" && <DeploymentsPage />}
              {sub === "dashboard" && <DashboardPage />}
              {sub === "metrics" && <MetricsPage />}
              {sub === "events" && <EventsPage />}
              {sub === "alerts" && <AlertsPage />}
              {sub === "inspections" && <InspectionsPage />}
              {sub === "actions" && <OccurrencesPage />}
              {sub === "calls" && <ModelCallsPage />}
            </TabbedPage>
          )}
        </main>
      </div>
    </CatalogProvider>
  );
}
