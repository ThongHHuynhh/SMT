import { describe, expect, it } from "vitest";
import type { JSONSchema } from "../api";
import { schemaToFields } from "./schemaForm";

describe("list widgets", () => {
  it("get the filter categories and each item's choices from the schema", () => {
    const schema: JSONSchema = {
      properties: { rules: { type: "array", items: { $ref: "#/$defs/PolicyRule" }, "x-widget": "policy_rules" } },
      $defs: {
        PolicyRule: { type: "object", properties: {
          name: { type: "string" },
          level: { type: "string", enum: ["info", "warn", "alert"] },
          group_by: { type: "string", enum: ["track", "none"] },
        } },
        EventFilter: { type: "object", properties: { categories: { type: "array", items: { $ref: "#/$defs/EventCategory" } } } },
        EventCategory: { type: "string", enum: ["zone_entered", "touched"] },
      },
    };
    const [field] = schemaToFields(schema);
    expect(field!.widget).toBe("policy_rules");
    expect(field!.categories).toEqual(["zone_entered", "touched"]);
    expect(field!.itemEnums).toEqual({ level: ["info", "warn", "alert"], group_by: ["track", "none"] });
  });
});
