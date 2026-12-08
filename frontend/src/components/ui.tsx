// Small shared controls. Buttons: 8px radius (small 6px); inputs 6px (see .field in index.css).
import { useEffect, useRef, useState, type ButtonHTMLAttributes, type ReactNode } from "react";

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "default" | "primary" | "danger" | "ghost";
  small?: boolean;
  large?: boolean; // HMI size (editor toolbar)
};

export function Button({ variant = "default", small, large, className = "", type = "button", ...rest }: ButtonProps) {
  const look = {
    default: "border border-line bg-panel text-fg hover:bg-raised",
    primary: "border border-accent bg-accent text-accent-fg hover:brightness-110",
    danger: "border border-line bg-panel text-danger hover:bg-raised",
    ghost: "border border-transparent bg-transparent text-fg hover:bg-raised",
  }[variant];
  const size = small ? "h-6 px-2 rounded-md text-xs" : large ? "h-9 px-4 rounded-lg text-[15px]" : "h-7 px-3 rounded-lg";
  return (
    <button
      type={type}
      className={`${size} ${look} inline-flex shrink-0 items-center justify-center gap-1 whitespace-nowrap transition-[scale,filter] duration-75 enabled:active:scale-[0.96] enabled:active:brightness-90 disabled:cursor-not-allowed disabled:opacity-45 ${className}`}
      {...rest}
    />
  );
}

/** Top bar of a page or panel. Fixed height so content never shifts. */
export function Toolbar({ children, className = "", tall }: { children: ReactNode; className?: string; tall?: boolean }) {
  return <div className={`flex ${tall ? "h-14 gap-3" : "h-11 gap-2"} shrink-0 items-center border-b border-line bg-panel px-3 ${className}`}>{children}</div>;
}

export type Tone = "muted" | "ok" | "warn" | "danger";
const toneClass: Record<Tone, string> = { muted: "text-muted", ok: "text-ok", warn: "text-warn", danger: "text-danger" };

/** One-line status in a fixed slot; full text in the tooltip. */
export function StatusLine({ text, tone = "muted", className = "" }: { text: string; tone?: Tone; className?: string }) {
  return (
    <div className={`flex h-7 shrink-0 items-center border-t border-line bg-panel px-3 text-xs ${className}`} data-testid="status">
      <span className={`truncate ${toneClass[tone]}`} title={text}>
        {text}
      </span>
    </div>
  );
}

export function SectionTitle({ children, right }: { children: ReactNode; right?: ReactNode }) {
  return (
    <div className="flex h-8 shrink-0 items-center justify-between px-3 text-[11px] font-semibold tracking-wide text-muted uppercase">
      <span>{children}</span>
      {right}
    </div>
  );
}

/** Centered message in an empty slot. */
export function Empty({ children }: { children: ReactNode }) {
  return <div className="flex h-full w-full items-center justify-center text-muted">{children}</div>;
}

export function Toggle({ checked, onChange, label, title }: { checked: boolean; onChange: (v: boolean) => void; label: string; title?: string }) {
  return (
    <label className="inline-flex cursor-pointer items-center gap-2 select-none" title={title}>
      <span
        role="switch"
        aria-checked={checked}
        aria-label={label}
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === " " || e.key === "Enter") {
            e.preventDefault();
            onChange(!checked);
          }
        }}
        onClick={() => onChange(!checked)}
        className={`relative inline-block h-4 w-7 rounded-full transition-colors ${checked ? "bg-accent" : "bg-line"}`}
      >
        <span className={`absolute top-0.5 h-3 w-3 rounded-full bg-white transition-all ${checked ? "left-3.5" : "left-0.5"}`} />
      </span>
      <span>{label}</span>
    </label>
  );
}

/** Width of an element, kept current with ResizeObserver. */
export function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    setWidth(el.clientWidth);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

/** Two-click confirm: first click arms, second runs. Disarms after 3 s. */
export function useConfirm(): [string | null, (key: string, run: () => void) => void] {
  const [armed, setArmed] = useState<string | null>(null);
  useEffect(() => {
    if (!armed) return;
    const t = setTimeout(() => setArmed(null), 3000);
    return () => clearTimeout(t);
  }, [armed]);
  return [
    armed,
    (key, run) => {
      if (armed === key) {
        setArmed(null);
        run();
      } else setArmed(key);
    },
  ];
}

export function isTyping(e: KeyboardEvent): boolean {
  const t = e.target as HTMLElement | null;
  if (!t) return false;
  return t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable;
}

export function fmtDate(iso: string | undefined | null): string {
  if (!iso) return "–";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}
