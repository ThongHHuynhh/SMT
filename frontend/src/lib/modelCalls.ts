// Results → Model calls: how a verdict looks and the counts per verdict.
import type { ModelCall } from "../api";
import type { Tone } from "../components/ui";

const TONES: Record<string, Tone> = {
  verified: "ok", valid: "ok", confirmed: "ok",
  deviation: "danger", failed: "danger",
  unknown: "warn", invalid: "warn", unobservable: "warn", uncertain: "warn",
};

export const verdictTone = (verdict: string): Tone => TONES[verdict] ?? "muted";

export const NO_VERDICT = "no verdict";

/** The call's first verdict, "failed" when the model gave none, else "no verdict". */
export function mainVerdict(c: ModelCall): string {
  if (c.verdicts.length) return c.verdicts[0]!.verdict;
  return c.error ? "failed" : NO_VERDICT;
}

/** Calls per main verdict, most frequent first. */
export function tally(calls: ModelCall[]): [string, number][] {
  const counts = new Map<string, number>();
  for (const c of calls) counts.set(mainVerdict(c), (counts.get(mainVerdict(c)) ?? 0) + 1);
  return [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
}

export function valueText(value: unknown): string {
  if (value === null || value === undefined) return "–";
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}

export const clock = (at: number) => new Date(at * 1000).toLocaleTimeString([], { hour12: false });

export function sizeText(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}
