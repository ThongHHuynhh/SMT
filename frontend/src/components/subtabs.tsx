// A page with sub-tabs: one toolbar holds the tabs and the open sub-page's own controls,
// so the bar keeps one height and place whichever sub-page is open.
import { createContext, useContext, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { Toolbar } from "./ui";

// undefined: not inside a tabbed page; null: inside one, its bar not mounted yet.
const BarSlot = createContext<HTMLElement | null | undefined>(undefined);

export type SubTab = { key: string; label: string; tip: string };

export function TabbedPage({ tabs, active, hrefFor, children }: {
  tabs: SubTab[]; active: string; hrefFor: (key: string) => string; children: ReactNode;
}) {
  const [slot, setSlot] = useState<HTMLElement | null>(null);
  return (
    <>
      <Toolbar>
        <nav className="inline-flex shrink-0 overflow-hidden rounded-lg border border-line" aria-label="Sub-pages" data-testid="subtabs">
          {tabs.map((t, i) => (
            <a key={t.key} href={hrefFor(t.key)} title={t.tip} aria-current={t.key === active ? "page" : undefined}
              className={`flex h-7 w-24 items-center justify-center text-xs no-underline ${i ? "border-l border-line" : ""} ${t.key === active ? "bg-accent text-accent-fg" : "text-fg hover:bg-raised"}`}>
              {t.label}
            </a>
          ))}
        </nav>
        <div ref={setSlot} className="flex min-w-0 flex-1 items-center gap-2" data-testid="page-bar" />
      </Toolbar>
      <BarSlot.Provider value={slot}>{children}</BarSlot.Provider>
    </>
  );
}

/** A sub-page's toolbar controls: inside its tabbed page's bar, or a toolbar of its own. */
export function PageBar({ children }: { children: ReactNode }) {
  const slot = useContext(BarSlot);
  if (slot === undefined) return <Toolbar>{children}</Toolbar>;
  return slot ? createPortal(children, slot) : null;
}
