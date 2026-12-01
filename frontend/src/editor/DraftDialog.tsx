// Draft a graph from a written goal with an LLM (G6). The draft opens in the editor unsaved;
// saving and deploying stay with the person. Provider settings live in the same dialog.
import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { api, errorText, type AssistConfig, type AssistDraft, type AssistProviderName, type AssistProviderPatch, type Graph, type MetricSpec } from "../api";
import { Button } from "../components/ui";

const ORDER: AssistProviderName[] = ["local", "anthropic", "openai", "claude_cli", "codex_cli"];
const LOGIN_CMD: Partial<Record<AssistProviderName, string>> = { claude_cli: "uv run vi assist login claude", codex_cli: "uv run vi assist login codex" };
const NAME_RE = /^[A-Za-z0-9_-]{1,64}$/;

type Tone = "muted" | "ok" | "danger";
const toneClass: Record<Tone, string> = { muted: "text-muted", ok: "text-ok", danger: "text-danger" };

function keyText(p: { key?: string; key_env?: string | null }): string {
  if (p.key === "saved") return "Saved";
  if (p.key === "env") return `From ${p.key_env}`;
  return "None";
}

function List({ title, items, tone = "" }: { title: string; items: string[]; tone?: string }) {
  if (!items.length) return null;
  return (
    <details open className="py-1">
      <summary className="cursor-pointer text-xs text-muted">{title} ({items.length})</summary>
      {items.map((t, i) => <div key={i} className={`truncate pl-3 text-xs leading-5 ${tone}`} title={t}>{t}</div>)}
    </details>
  );
}

export function DraftDialog({ takenNames, onOpen, onClose }: {
  takenNames: Set<string>; onOpen: (name: string, graph: Graph) => void; onClose: () => void;
}) {
  const [config, setConfig] = useState<AssistConfig | null>(null);
  const [provider, setProvider] = useState<AssistProviderName>("local");
  const [view, setView] = useState<"result" | "settings">("result");
  const [goal, setGoal] = useState("");
  const [draft, setDraft] = useState<AssistDraft | null>(null);
  const [name, setName] = useState("");
  const [busy, setBusy] = useState<"" | "draft" | "test" | "save" | "metrics">("");
  const [started, setStarted] = useState(0);
  const [now, setNow] = useState(0);
  const [status, setStatus] = useState<{ text: string; tone: Tone }>({ text: "", tone: "muted" });
  const [form, setForm] = useState<AssistProviderPatch>({});
  const dialogRef = useRef<HTMLDialogElement>(null);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    api.assistConfig().then((c) => { setConfig(c); setProvider(c.provider); }, (e) => setStatus({ text: `Settings: ${errorText(e)}`, tone: "danger" }));
  }, []);
  useEffect(() => {
    const dialog = dialogRef.current;
    const before = document.activeElement as HTMLElement | null;
    dialog?.showModal();
    return () => {
      abort.current?.abort();
      dialog?.close();
      before?.focus?.();
    };
  }, []);
  useEffect(() => {
    if (busy !== "draft") return;
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [busy]);
  useEffect(() => setForm({}), [provider]); // unsent edits belong to the provider they were typed for

  const p = config?.providers[provider];
  const isCli = provider === "claude_cli" || provider === "codex_cli";
  const nameProblem = !draft?.graph ? "" : !NAME_RE.test(name) ? "Name: letters, digits, - and _" : takenNames.has(name) ? `${name} exists` : "";

  const choose = (next: AssistProviderName) => {
    setProvider(next);
    api.setAssistConfig({ provider: next }).then(setConfig, (e) => setStatus({ text: errorText(e), tone: "danger" }));
  };

  const runDraft = async () => {
    abort.current?.abort();
    const ctrl = new AbortController();
    abort.current = ctrl;
    setBusy("draft");
    setStarted(Date.now());
    setNow(Date.now());
    setStatus({ text: "", tone: "muted" });
    setView("result");
    try {
      const d = await api.assistDraft(goal, provider, ctrl.signal);
      setDraft(d);
      setName(`draft-${d.id.slice(0, 6)}`);
      setStatus(d.ok ? { text: `Compiles · ${d.rounds} round${d.rounds > 1 ? "s" : ""} · ${d.model} · ${d.elapsed_s.toFixed(0)} s`, tone: "ok" }
        : { text: `${d.problems.length} problem${d.problems.length > 1 ? "s" : ""} left after ${d.rounds} rounds`, tone: "danger" });
    } catch (e) {
      if (!ctrl.signal.aborted) setStatus({ text: errorText(e), tone: "danger" });
    } finally {
      if (abort.current === ctrl) setBusy("");
    }
  };

  const saveSettings = async () => {
    setBusy("save");
    try {
      const c = await api.setAssistConfig({ provider, providers: { [provider]: form } });
      setConfig(c);
      setForm({});
      setStatus({ text: "Saved", tone: "ok" });
    } catch (e) {
      setStatus({ text: errorText(e), tone: "danger" });
    } finally {
      setBusy("");
    }
  };

  const clearKey = async () => {
    try {
      setConfig(await api.setAssistConfig({ providers: { [provider]: { api_key: "" } } }));
      setStatus({ text: "Key removed", tone: "muted" });
    } catch (e) {
      setStatus({ text: errorText(e), tone: "danger" });
    }
  };

  const test = async () => {
    setBusy("test");
    setStatus({ text: "", tone: "muted" });
    try {
      const r = await api.assistTest(provider);
      setStatus(r.ok ? { text: `Answered · ${r.model} · ${r.elapsed_s.toFixed(1)} s`, tone: "ok" } : { text: r.error ?? "Failed", tone: "danger" });
    } catch (e) {
      setStatus({ text: errorText(e), tone: "danger" });
    } finally {
      setBusy("");
    }
  };

  const addMetrics = async (metrics: MetricSpec[]) => {
    setBusy("metrics");
    try {
      const existing = new Set((await api.metrics()).map((m) => m.name));
      const fresh = metrics.filter((m) => !existing.has(m.name));
      for (const m of fresh) await api.saveMetric(m);
      const kept = metrics.length - fresh.length;
      setStatus({ text: `Added ${fresh.length} metric${fresh.length === 1 ? "" : "s"}${kept ? ` · ${kept} kept (name exists)` : ""}`, tone: "ok" });
    } catch (e) {
      setStatus({ text: `Metrics: ${errorText(e)}`, tone: "danger" });
    } finally {
      setBusy("");
    }
  };

  // Keys stay in the dialog so the graph editor's shortcuts (delete, undo) do not fire.
  const onKey = (e: KeyboardEvent<HTMLDialogElement>) => {
    e.stopPropagation();
    if (e.key === "Escape") {
      e.preventDefault();
      onClose();
    }
  };

  const field = (label: string, tip: string, control: React.ReactNode) => (
    <label className="flex h-9 items-center gap-2 text-xs" title={tip}>
      <span className="w-20 shrink-0 text-muted">{label}</span>
      {control}
    </label>
  );

  const shown = <K extends keyof AssistProviderPatch>(k: K, fallback: AssistProviderPatch[K]) => (form[k] ?? fallback) as AssistProviderPatch[K];
  const elapsed = busy === "draft" ? Math.max(0, Math.round((now - started) / 1000)) : 0;
  const statusText = busy === "draft" ? `Drafting… ${elapsed} s` : busy === "test" ? "Asking…" : status.text;

  return (
    <dialog ref={dialogRef} aria-label="Draft graph" data-testid="draft-dialog" onKeyDown={onKey} onCancel={(e) => e.preventDefault()}
      onClose={(e) => { if (!e.currentTarget.open) onClose(); }}
      className="m-auto overflow-visible bg-transparent p-0 text-fg backdrop:bg-black/40">
      <div className="flex h-[600px] w-[760px] flex-col overflow-hidden rounded-lg border border-line bg-panel">
        <div className="flex h-11 shrink-0 items-center gap-2 border-b border-line px-3">
          <span className="font-medium">Draft graph</span>
          <div className="flex-1" />
          <select className="field w-48" value={provider} aria-label="Provider" title="Who drafts the graph" disabled={!config || busy === "draft"}
            onChange={(e) => choose(e.target.value as AssistProviderName)}>
            {ORDER.map((n) => <option key={n} value={n}>{config?.providers[n]?.title ?? n}</option>)}
          </select>
          <span className="w-40 truncate text-xs text-muted" title={p?.model || "Provider default"} data-testid="draft-model">{p ? p.model || "default model" : ""}</span>
          <div className="inline-flex overflow-hidden rounded-lg border border-line" role="tablist">
            {(["result", "settings"] as const).map((v, i) => (
              <button key={v} type="button" role="tab" aria-selected={view === v}
                className={`h-7 w-20 ${i ? "border-l border-line" : ""} ${view === v ? "bg-raised font-medium" : "hover:bg-raised"}`}
                onClick={() => setView(v)}>{v === "result" ? "Result" : "Settings"}</button>
            ))}
          </div>
          <button type="button" className="h-7 w-7 rounded-full text-muted hover:bg-raised hover:text-fg" aria-label="Close" title="Close (Esc)" onClick={onClose}>✕</button>
        </div>

        <div className="shrink-0 px-3 pt-3">
          <textarea className="field w-full resize-none py-1" style={{ height: 96 }} value={goal} maxLength={4000} aria-label="Goal" data-testid="draft-goal"
            placeholder="Goal, e.g. count glasses put on the tray; alert if a cycle takes over 90 s"
            title="What to measure or detect, in plain words. The draft opens unsaved for review."
            onChange={(e) => setGoal(e.target.value)} />
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-3 py-2" data-testid="draft-body">
          {view === "settings" ? (
            p ? (
              <div data-testid="draft-settings">
                {field("Model", isCli ? "Empty = the CLI's default model" : provider === "local" ? "Name of a model on the local server" : "Model id",
                  <><input className="field flex-1" value={shown("model", p.model) ?? ""} aria-label="Model" onChange={(e) => setForm({ ...form, model: e.target.value })} /><span className="w-14 shrink-0" /></>)}
                {!isCli && field("URL", provider === "local" ? "OpenAI-compatible server (Ollama, LM Studio, llama.cpp). Changing it removes a saved key." : "Fixed",
                  <><input className="field flex-1" value={shown("base_url", p.base_url) ?? ""} readOnly={provider !== "local"} aria-label="URL"
                    onChange={(e) => setForm({ ...form, base_url: e.target.value })} /><span className="w-14 shrink-0" /></>)}
                {!isCli && field("Key", "Write-only: saved on the server, never shown again",
                  <>
                    <input className="field flex-1" type="password" autoComplete="off" value={form.api_key ?? ""} placeholder={keyText(p)} aria-label="API key"
                      onChange={(e) => setForm({ ...form, api_key: e.target.value })} />
                    <Button small className={`w-14 ${p.key === "saved" ? "" : "invisible"}`} onClick={() => void clearKey()} title="Remove the saved key">Clear</Button>
                  </>)}
                {isCli && field("Login", `Own: the app's own sign-in (${LOGIN_CMD[provider]}). Existing: this machine's normal login.`,
                  <select className="field w-40" value={shown("login", p.login) ?? "own"} aria-label="Login"
                    onChange={(e) => setForm({ ...form, login: e.target.value as "own" | "existing" })}>
                    <option value="own">Own</option>
                    <option value="existing">Existing</option>
                  </select>)}
                {field("Timeout", "Seconds per reply",
                  <input className="field w-24" type="number" min={5} max={1800} value={shown("timeout_s", p.timeout_s) ?? 180} aria-label="Timeout"
                    onChange={(e) => setForm({ ...form, timeout_s: Number(e.target.value) })} />)}
                <div className="flex h-10 items-center gap-2 pl-[88px]">
                  <Button className="w-20" disabled={busy !== "" || !Object.keys(form).length} onClick={() => void saveSettings()}>Save</Button>
                  <Button className="w-20" disabled={busy !== ""} onClick={() => void test()} title="One tiny call; uses the account's quota">Test</Button>
                </div>
              </div>
            ) : null
          ) : draft ? (
            <div data-testid="draft-result">
              <div className="line-clamp-2 text-sm" title={draft.summary}>{draft.summary || <span className="text-muted">No summary</span>}</div>
              <List title="Problems" items={draft.problems} tone="text-danger" />
              <List title="To do" items={draft.todo} />
              <List title="Review" items={draft.review} tone="text-warn" />
              <List title="Metrics" items={draft.metrics.map((m) => `${m.name}: ${m.title || m.measure}`)} />
              <List title="Warnings" items={draft.warnings} />
            </div>
          ) : (
            <div className="flex h-full items-center justify-center text-muted">No draft</div>
          )}
        </div>

        <div className="flex h-7 shrink-0 items-center px-3 text-xs" data-testid="draft-status">
          <span className={`truncate ${busy ? "text-muted" : toneClass[status.tone]}`} title={statusText}>{statusText}</span>
        </div>
        <div className="flex h-12 shrink-0 items-center gap-2 border-t border-line px-3">
          <input className={`field w-48 ${draft?.graph ? "" : "invisible"}`} value={name} aria-label="Graph name" aria-invalid={Boolean(nameProblem)}
            title={nameProblem || "Name of the new graph; it is saved only when you press Save in the editor"} onChange={(e) => setName(e.target.value)} />
          <Button className={`w-28 ${draft?.metrics.length ? "" : "invisible"}`} disabled={busy !== ""} title="Save the drafted metric definitions (existing names are kept)"
            onClick={() => draft && void addMetrics(draft.metrics)}>Add metrics</Button>
          <div className="flex-1" />
          <Button className={`w-20 ${draft?.graph ? "" : "invisible"}`} disabled={Boolean(nameProblem) || busy === "draft"} title={nameProblem || "Open in the editor, unsaved"}
            onClick={() => draft?.graph && onOpen(name, draft.graph)}>Open</Button>
          <Button variant="primary" className="w-28" disabled={!goal.trim() || busy !== "" || !config} onClick={() => void runDraft()} data-testid="draft-run">
            {busy === "draft" ? "Drafting…" : draft ? "Draft again" : "Draft"}
          </Button>
        </div>
      </div>
    </dialog>
  );
}
