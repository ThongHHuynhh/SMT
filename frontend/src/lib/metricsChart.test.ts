import { describe, expect, it } from "vitest";
import { formatValue, labelEvery, niceTicks, shortLabel } from "./metricsChart";

describe("metrics chart helpers", () => {
  it("picks nice ticks that reach the maximum", () => {
    expect(niceTicks(14)).toEqual([0, 5, 10, 15]);
    expect(niceTicks(1)).toEqual([0, 0.5, 1]);
    expect(niceTicks(237, 4)).toEqual([0, 100, 200, 300]);
    expect(niceTicks(0)).toEqual([0, 1]);
    expect(niceTicks(10, 4, -10)).toEqual([-10, -5, 0, 5, 10]);
    expect(niceTicks(0, 4, -3)).toEqual([-3, -2, -1, 0]);
  });

  it("spaces labels so they fit", () => {
    expect(labelEvery(40, 36)).toBe(1);
    expect(labelEvery(12, 36)).toBe(3);
    expect(labelEvery(0, 36)).toBe(1);
  });

  it("shortens period labels and formats values", () => {
    expect(shortLabel("2026-12-01 14:00", "hour")).toBe("14:00");
    expect(shortLabel("2026-11-01 01:00 (again)", "hour")).toBe("01:00*");
    expect(shortLabel("2026-12-01 shift 2", "shift")).toBe("12-01 S2");
    expect(shortLabel("2026-12-01", "day")).toBe("12-01");
    expect(formatValue(14, "")).toBe("14");
    expect(formatValue(12.3456, "s")).toBe("12.3 s");
    expect(formatValue(50, "%")).toBe("50%");
    expect(formatValue(null, "s")).toBe("–");
  });
});
