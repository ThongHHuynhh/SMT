import { describe, expect, it } from "vitest";
import type { ModelCall } from "../api";
import { mainVerdict, NO_VERDICT, sizeText, tally, valueText, verdictTone } from "./modelCalls";

const call = (o: Partial<ModelCall>): ModelCall => ({
  seq: 1, call_id: "c", at: 0, source: "live", run_id: "r", station_id: "s", node_id: "ask", camera_id: "cam0",
  frame_ts: null, model_id: "m", prompt: "p", answer: "yes", latency_s: 0.1, error: null, truncated: false,
  sent: 1, pictures: 1, verdicts: [], ...o,
});
const v = (verdict: string) => ({ node_id: "check", verdict, value: null, reason: "" });

describe("model calls", () => {
  it("takes the first verdict, failed for an error, else none", () => {
    expect(mainVerdict(call({ verdicts: [v("deviation"), v("valid")] }))).toBe("deviation");
    expect(mainVerdict(call({ error: "timed out" }))).toBe("failed");
    expect(mainVerdict(call({}))).toBe(NO_VERDICT);
  });
  it("counts calls per verdict, most first", () => {
    const calls = [call({ verdicts: [v("valid")] }), call({ verdicts: [v("invalid")] }), call({ verdicts: [v("valid")] }), call({})];
    expect(tally(calls)).toEqual([["valid", 2], ["invalid", 1], [NO_VERDICT, 1]]);
  });
  it("colours verdicts and writes values and sizes plainly", () => {
    expect([verdictTone("verified"), verdictTone("deviation"), verdictTone("unobservable"), verdictTone("not_applicable")])
      .toEqual(["ok", "danger", "warn", "muted"]);
    expect([valueText(true), valueText(null), valueText(3), valueText("closed")]).toEqual(["yes", "–", "3", "closed"]);
    expect([sizeText(2048), sizeText(3 * 1024 * 1024)]).toEqual(["2 KB", "3.0 MB"]);
  });
});
