// Pure helpers for the metrics column chart: a readable value axis and label spacing.

/** "Nice" ticks (1, 2 or 5 × 10^n apart) from at most `min` to at least `max`, always
 * including 0, about `count` steps. Negative values get ticks below zero. */
export function niceTicks(max: number, count = 4, min = 0): number[] {
  const lo = Math.min(0, Number.isFinite(min) ? min : 0);
  const hi = Math.max(0, Number.isFinite(max) ? max : 0);
  if (hi === lo) return [0, 1];
  const raw = (hi - lo) / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw) ?? 10 * power;
  const ticks: number[] = [];
  const first = Math.floor(lo / step + 1e-9) * step;
  for (let v = first; v < hi + step * 0.999; v += step) ticks.push(Number(v.toPrecision(12)) || 0);
  return ticks;
}

/** Show every n-th column label so labels of `labelPx` fit in `slotPx` columns. */
export function labelEvery(slotPx: number, labelPx: number): number {
  if (!(slotPx > 0)) return 1;
  return Math.max(1, Math.ceil(labelPx / slotPx));
}

/** Short label for a period on the axis: "14:00" for hours, "12-01" for days, "12-01 S2" for shifts. */
export function shortLabel(label: string, period: string): string {
  const space = label.indexOf(" ");
  const date = space < 0 ? label : label.slice(0, space);
  const rest = space < 0 ? "" : label.slice(space + 1);
  const md = date.slice(5);
  if (period === "hour" || period === "5min") return `${label.slice(11, 16)}${label.includes("again") ? "*" : ""}`;
  if (period === "shift") return `${md} S${rest.replace(/\D/g, "")}`;
  return md;
}

/** A value for people: integers plain, others to 3 significant digits, with the unit. */
export function formatValue(value: number | null, unit: string): string {
  if (value === null) return "–";
  const text = Number.isInteger(value) ? String(value) : String(Number(value.toPrecision(3)));
  return unit === "%" ? `${text}%` : unit ? `${text} ${unit}` : text;
}
