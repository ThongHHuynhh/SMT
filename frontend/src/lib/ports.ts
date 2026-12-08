// Port wiring rules. Must match backend `ports_compatible` (backend/app/platform/types.py).

export function portsCompatible(source: string, target: string): boolean {
  return source === target || source === "any" || target === "any";
}

const KNOWN: Record<string, string> = {
  clip: "#3b82f6",
  signal: "#f59e0b",
  events: "#ef4444",
  embedding: "#8b5cf6",
  action_scores: "#10b981",
  pose: "#d946ef",
  detections: "#06b6d4",
  tracks: "#0ea5e9",
  process_state: "#ec4899",
  count: "#84cc16",
  trigger: "#f97316",
  boolean: "#eab308",
  records: "#a855f7",
  image: "#14b8a6",
  // Typed VLM observations (versioned batches; see backend app/platform/observations.py)
  evidence: "#0891b2",
  predictions: "#7c3aed",
  observations: "#2563eb",
  states: "#059669",
  raw_results: "#a16207",
  occurrences: "#be185d",
  any: "#9ca3af",
};

/** A stable colour per port type; unknown types get a hashed hue. */
export function portColor(type: string): string {
  const known = KNOWN[type];
  if (known) return known;
  let h = 0;
  for (const ch of type) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return `hsl(${h % 360} 65% 50%)`;
}
