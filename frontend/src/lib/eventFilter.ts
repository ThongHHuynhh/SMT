// Event filter params (backend app/platform/filters.py EventFilter): read, edit, check.

export type EventFilterValue = {
  categories?: string[];
  subject?: string;
  track_id?: string;
  zone_id?: string;
  action?: string;
  camera_id?: string;
  verification?: string[]; // any of these results, e.g. deviation for a failed check
};
/** Backend VerificationStatus. */
export const VERIFICATIONS = ["verified", "deviation", "unknown", "insufficient_evidence", "unsupported", "not_applicable"] as const;
export const TEXT_KEYS = ["subject", "zone_id", "track_id", "action", "camera_id"] as const;
export type TextKey = (typeof TEXT_KEYS)[number];
export const TEXT_LABELS: Record<TextKey, string> = { subject: "Subject", zone_id: "Zone", track_id: "Track", action: "Action", camera_id: "Camera" };

/** A params value as a filter; anything that is not one reads as "match all". */
export function readFilter(value: unknown): EventFilterValue {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return {};
  const v = value as Record<string, unknown>;
  const out: EventFilterValue = {};
  if (Array.isArray(v.categories)) out.categories = v.categories.filter((c): c is string => typeof c === "string");
  if (Array.isArray(v.verification)) out.verification = v.verification.filter((c): c is string => typeof c === "string");
  for (const k of TEXT_KEYS) if (typeof v[k] === "string" && v[k]) out[k] = v[k] as string;
  return out;
}

/** Drop empty parts. An emptied filter stays {} ("all events"): it must not fall back to
 * the node's default, which may be narrower. "Reset to default" restores that. */
export function cleanFilter(f: EventFilterValue): EventFilterValue {
  const out: EventFilterValue = {};
  if (f.categories?.length) out.categories = [...new Set(f.categories)];
  if (f.verification?.length) out.verification = [...new Set(f.verification)];
  for (const k of TEXT_KEYS) if (f[k]) out[k] = f[k];
  return out;
}

/** Column sizes, as backend FILTER_TEXT_LIMITS. */
export const TEXT_LIMITS: Record<TextKey, number> = { subject: 128, zone_id: 64, track_id: 64, action: 256, camera_id: 64 };

/** Same rules as the backend: * and ? only, no [ ] \\, no control characters. */
export function patternProblem(text: string, limit = Infinity): string | null {
  if (text.length > limit) return `at most ${limit} characters`;
  if (/[[\]\\]/.test(text)) return "only * and ? are wildcards";
  // Backend refuses Unicode categories Cc (control), Cs (surrogate), Cn (unassigned).
  if (/[\p{Cc}\p{Cs}\p{Cn}]/u.test(text)) return "no control or unassigned characters";
  return null;
}

/** One line, e.g. "zone_entered · zone spot · hand:*" or "all events". */
export function filterSummary(f: EventFilterValue): string {
  const parts = [...(f.categories ?? [])];
  for (const k of TEXT_KEYS) if (f[k]) parts.push(`${TEXT_LABELS[k].toLowerCase()} ${f[k]}`);
  if (f.verification?.length) parts.push(`result ${f.verification.join("/")}`);
  return parts.length ? parts.join(" · ") : "all events";
}
