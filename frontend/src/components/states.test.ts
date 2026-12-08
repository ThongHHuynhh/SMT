import { describe, expect, it } from "vitest";
import { modelsText, queueText } from "./states";

const stats = (o: Partial<Record<string, number | null>>) => ({ pending: 0, oldest_age_s: null, submitted: 0, completed: 0, rejected: 0, timeouts: 0, failed: 0, run_s_p50: null, run_s_p95: null, wait_s_p50: null, wait_s_p95: null, ...o }) as never;

describe("live model status lines", () => {
  it("summarises the vision-model queues", () => {
    expect(queueText(undefined)).toBe("–");
    expect(queueText({ a: stats({ pending: 2, oldest_age_s: 1.24, run_s_p50: 0.5, rejected: 1 }) })).toBe("2 waiting · 1.2 s · 0.5 s/answer · 1 refused");
    expect(queueText({ a: stats({ run_s_p50: 0.25 }) })).toBe("0 waiting · 0.3 s/answer");
  });
  it("says whether warm-up is done", () => {
    expect(modelsText({})).toBe("–");
    expect(modelsText({ a: "ready", b: "loading" })).toBe("loading 1 of 2");
    expect(modelsText({ a: "ready" })).toBe("ready");
    expect(modelsText({ a: "error: ModelUnavailable" })).toBe("1 failed");
  });
});
