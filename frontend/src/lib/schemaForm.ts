// Turn a node's Pydantic JSON Schema into inspector form fields, and check values against it.
import type { JSONSchema } from "../api";

export type FieldKind = "number" | "integer" | "string" | "boolean" | "enum" | "json";

export type FormField = {
  key: string;
  label: string;
  kind: FieldKind;
  description: string;
  nullable: boolean;
  required: boolean;
  hasDefault: boolean;
  default: unknown;
  options: (string | number)[];
  minimum?: number;
  maximum?: number;
  exclusiveMinimum?: number;
  exclusiveMaximum?: number;
  multipleOf?: number;
  widget?: string; // from "x-widget": a custom editor replaces the generic control
  labels?: Record<string, string>; // from "x-option-labels": display names for enum options
  categories?: string[]; // list widgets: event categories their filters may pick
  itemEnums?: Record<string, string[]>; // list widgets: choices per item property
  columns?: string[]; // "table" widget: the item properties, one column each
  columnInfo?: Record<string, ColumnInfo>; // "table" widget: per column, from the item schema
};

/** One table column: its label and help, longest text, and whether it must be filled. */
export type ColumnInfo = { title: string; description: string; maxLength?: number; required: boolean };

const enumOf = (s: JSONSchema): string[] | null =>
  Array.isArray(s.enum) ? s.enum.filter((v): v is string => typeof v === "string") : null;

function resolveRef(ref: string, root: JSONSchema): JSONSchema {
  const m = /^#\/(\$defs|definitions)\/(.+)$/.exec(ref);
  if (!m) return {};
  const defs = m[1] === "$defs" ? root.$defs : root.definitions;
  return defs?.[m[2] ?? ""] ?? {};
}

function deref(schema: JSONSchema, root: JSONSchema): JSONSchema {
  let s = schema;
  for (let i = 0; i < 10 && s.$ref; i++) {
    const { $ref, ...rest } = s;
    s = { ...resolveRef($ref, root), ...rest };
  }
  if (s.allOf && s.allOf.length === 1 && s.allOf[0]) {
    const { allOf, ...rest } = s;
    s = { ...deref(allOf[0]!, root), ...rest };
  }
  return s;
}

const isNull = (s: JSONSchema) => s.type === "null";

function humanize(key: string): string {
  const s = key.replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** One form field per top-level property, in schema order. */
export function schemaToFields(schema: JSONSchema): FormField[] {
  const props = schema.properties ?? {};
  const required = new Set(schema.required ?? []);
  return Object.entries(props).map(([key, raw]) => {
    let s = deref(raw, schema);
    let nullable = false;
    const variants = s.anyOf ?? s.oneOf;
    if (variants) {
      const nonNull = variants.filter((v) => !isNull(v));
      nullable = nonNull.length < variants.length;
      if (nonNull.length === 1 && nonNull[0]) {
        const { anyOf: _a, oneOf: _o, ...outer } = s;
        s = { ...deref(nonNull[0], schema), ...outer };
      }
    }
    if (Array.isArray(s.type)) {
      nullable = nullable || s.type.includes("null");
      const t = s.type.filter((t) => t !== "null");
      s = { ...s, type: t.length === 1 ? t[0] : t };
    }
    let kind: FieldKind = "json";
    let options: (string | number)[] = [];
    if (Array.isArray(s.enum)) {
      kind = "enum";
      options = s.enum.filter((v): v is string | number => typeof v === "string" || typeof v === "number");
    } else if (s.type === "number") kind = "number";
    else if (s.type === "integer") kind = "integer";
    else if (s.type === "string") kind = "string";
    else if (s.type === "boolean") kind = "boolean";
    const hasDefault = "default" in raw || "default" in s;
    const field: FormField = {
      key,
      label: raw.title ?? humanize(key),
      kind,
      description: raw.description ?? s.description ?? "",
      nullable,
      required: required.has(key),
      hasDefault,
      default: "default" in raw ? raw.default : s.default,
      options,
    };
    const widget = raw["x-widget"] ?? s["x-widget"];
    if (widget) field.widget = widget;
    const labels = raw["x-option-labels"] ?? s["x-option-labels"];
    if (labels && kind === "enum") field.labels = labels;
    if (widget && widget !== "event_filter" && s.type === "array" && s.items) {
      const cats = schema.$defs?.EventFilter?.properties?.categories?.items;
      field.categories = cats ? enumOf(deref(cats, schema)) ?? [] : [];
      const item = deref(s.items, schema);
      field.itemEnums = {};
      for (const [k, v] of Object.entries(item.properties ?? {})) {
        const choices = enumOf(deref(v, schema));
        if (choices) field.itemEnums[k] = choices;
      }
      if (widget === "multi") field.options = enumOf(item) ?? [];
      if (widget === "table") {
        field.columns = Object.keys(item.properties ?? {});
        const needed = new Set(item.required ?? []);
        field.columnInfo = Object.fromEntries(Object.entries(item.properties ?? {}).map(([k, raw]) => {
          const prop = deref(raw, schema);
          return [k, { title: raw.title ?? humanize(k), description: raw.description ?? prop.description ?? "",
            maxLength: typeof prop.maxLength === "number" ? prop.maxLength : undefined, required: needed.has(k) }];
        }));
      }
    }
    if (widget === "event_filter") {
      // The category choices live in the filter's own schema: categories.items.enum.
      const items = s.properties?.categories?.items;
      const choices = items ? deref(items, schema).enum : undefined;
      field.options = (choices ?? []).filter((v): v is string => typeof v === "string");
    }
    for (const k of ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"] as const) {
      if (typeof s[k] === "number") field[k] = s[k];
    }
    return field;
  });
}

/** True when value is a whole multiple of step, allowing float rounding (0.3 is a multiple of 0.1). */
export function isMultiple(value: number, step: number): boolean {
  if (!(step > 0)) return true;
  const nearest = Math.round(value / step) * step;
  return Math.abs(value - nearest) <= 8 * Number.EPSILON * Math.max(Math.abs(value), step);
}

/** Problem with `value` for `field`, or null when fine. `undefined` means "use the default". */
export function checkValue(field: FormField, value: unknown): string | null {
  if (value === undefined) return field.required && !field.hasDefault ? "Required" : null;
  if (value === null) return field.nullable ? null : "Required";
  switch (field.kind) {
    case "number":
    case "integer": {
      if (typeof value !== "number" || !Number.isFinite(value)) return "Not a number";
      if (field.kind === "integer" && !Number.isInteger(value)) return "Whole number";
      if (field.minimum !== undefined && value < field.minimum) return `≥ ${field.minimum}`;
      if (field.maximum !== undefined && value > field.maximum) return `≤ ${field.maximum}`;
      if (field.exclusiveMinimum !== undefined && value <= field.exclusiveMinimum) return `> ${field.exclusiveMinimum}`;
      if (field.exclusiveMaximum !== undefined && value >= field.exclusiveMaximum) return `< ${field.exclusiveMaximum}`;
      if (field.multipleOf !== undefined && !isMultiple(value, field.multipleOf)) return `Multiple of ${field.multipleOf}`;
      return null;
    }
    case "string":
      return typeof value === "string" ? null : "Not text";
    case "boolean":
      return typeof value === "boolean" ? null : "Not true/false";
    case "enum":
      return field.options.includes(value as string | number) ? null : "Not an option";
    default:
      return null;
  }
}

/** Text typed into a number/integer input → value. Empty → null if nullable, else undefined (default). */
export function parseNumberInput(field: FormField, text: string): unknown {
  const t = text.trim();
  if (t === "") return field.nullable ? null : undefined;
  const n = Number(t);
  return Number.isNaN(n) ? t : n;
}

/** Short range hint, e.g. "0 < x ≤ 30", for tooltips. */
export function rangeText(field: FormField): string {
  const lo = field.exclusiveMinimum !== undefined ? `${field.exclusiveMinimum} <` : field.minimum !== undefined ? `${field.minimum} ≤` : "";
  const hi = field.exclusiveMaximum !== undefined ? `< ${field.exclusiveMaximum}` : field.maximum !== undefined ? `≤ ${field.maximum}` : "";
  const step = field.multipleOf !== undefined ? `multiple of ${field.multipleOf}` : "";
  if (!lo && !hi) return step;
  return [[lo, "x", hi].filter(Boolean).join(" "), step].filter(Boolean).join(", ");
}

/** Display name of an enum option: its label when the schema gives one, else the value. */
export function optionLabel(field: FormField, option: string | number): string {
  return field.labels?.[String(option)] ?? String(option);
}
