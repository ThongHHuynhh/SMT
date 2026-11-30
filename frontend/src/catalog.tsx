// Node catalogue (GET /nodes), loaded once and shared.
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api, errorText, type Catalog, type NodeType } from "./api";

type CatalogState = {
  catalog: Catalog | null;
  error: string | null;
  byType: Map<string, NodeType>;
  reload: () => void;
};

const Ctx = createContext<CatalogState>({ catalog: null, error: null, byType: new Map(), reload: () => {} });

export function CatalogProvider({ children }: { children: ReactNode }) {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [error, setError] = useState<string | null>(null);
  const reload = useCallback(() => {
    setError(null);
    api.nodes().then(setCatalog, (e) => setError(errorText(e)));
  }, []);
  useEffect(reload, [reload]);
  const value = useMemo(
    () => ({ catalog, error, reload, byType: new Map((catalog?.nodes ?? []).map((n) => [n.type, n])) }),
    [catalog, error, reload],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export const useCatalog = () => useContext(Ctx);
