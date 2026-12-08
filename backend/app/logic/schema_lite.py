"""A small, documented subset of JSON Schema for raw-prompt answers, checked in our code.

Supported keywords: ``type`` (object, array, string, number, integer, boolean, null),
``properties``, ``required``, ``additionalProperties`` (true / false), ``items``, ``enum``,
``minimum``, ``maximum``, ``minLength``, ``maxLength``, ``minItems``, ``maxItems``, and the
annotations ``title`` / ``description``. Anything else is refused when the schema is set, so
a schema can never ask for more than this checker enforces. Depth is at most 8.
"""

import math
from typing import Any

TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}
KEYWORDS = {"type", "properties", "required", "additionalProperties", "items", "enum",
            "minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems", "title",
            "description"}
MAX_DEPTH = 8
MAX_ERRORS = 5


def check_schema(schema: Any, depth: int = 0) -> None:
    """Raise ``ValueError`` when ``schema`` uses something outside the subset."""
    if depth > MAX_DEPTH:
        raise ValueError(f"schema nests deeper than {MAX_DEPTH}")
    if not isinstance(schema, dict):
        raise ValueError("a schema is a JSON object")
    unknown = set(schema) - KEYWORDS
    if unknown:
        raise ValueError(f"unsupported schema keywords: {', '.join(sorted(unknown))}")
    kind = schema.get("type")
    if kind is None and "enum" not in schema:
        raise ValueError("each schema needs a type or an enum")
    if kind is not None and kind not in TYPES:
        raise ValueError(f"unsupported type {kind!r}")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        raise ValueError("enum must be a non-empty list")
    for key in ("minimum", "maximum"):
        if key in schema and (isinstance(schema[key], bool)
                              or not isinstance(schema[key], int | float)):
            raise ValueError(f"{key} must be a number")
    for key in ("minLength", "maxLength", "minItems", "maxItems"):
        if key in schema and (isinstance(schema[key], bool) or not isinstance(schema[key], int)
                              or schema[key] < 0):
            raise ValueError(f"{key} must be a whole number of 0 or more")
    if "additionalProperties" in schema and not isinstance(schema["additionalProperties"], bool):
        raise ValueError("additionalProperties must be true or false")
    props = schema.get("properties", {})
    if not isinstance(props, dict):
        raise ValueError("properties must be an object")
    for sub in props.values():
        check_schema(sub, depth + 1)
    required = schema.get("required", [])
    if not isinstance(required, list) or any(r not in props for r in required):
        raise ValueError("required names must be listed in properties")
    if "items" in schema:
        check_schema(schema["items"], depth + 1)


def validate(schema: dict[str, Any], value: Any, path: str = "$") -> list[str]:
    """Problems with ``value`` against ``schema`` (empty: valid), at most MAX_ERRORS."""
    errors: list[str] = []
    _check(schema, value, path, errors)
    return errors[:MAX_ERRORS]


def _type_ok(kind: str, value: Any) -> bool:
    if kind == "object":
        return isinstance(value, dict)
    if kind == "array":
        return isinstance(value, list)
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "null":
        return value is None
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    if isinstance(value, float) and not math.isfinite(value):
        return False
    return kind == "number" or (isinstance(value, int) or float(value).is_integer())


def _check(schema: dict[str, Any], value: Any, path: str, errors: list[str]) -> None:
    if len(errors) >= MAX_ERRORS:
        return
    kind = schema.get("type")
    if kind is not None and not _type_ok(kind, value):
        errors.append(f"{path}: expected {kind}")
        return
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: not one of {schema['enum']}")
        return
    if isinstance(value, int | float) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: below {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: above {schema['maximum']}")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            errors.append(f"{path}: shorter than {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: longer than {schema['maxLength']}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            errors.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for k, item in enumerate(value):
                _check(schema["items"], item, f"{path}[{k}]", errors)
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{path}.{name}: missing")
        if schema.get("additionalProperties") is False:
            for name in value:
                if name not in props:
                    errors.append(f"{path}.{name}: not allowed")
        for name, sub in props.items():
            if name in value:
                _check(sub, value[name], f"{path}.{name}", errors)


def lookup(value: Any, path: str) -> tuple[bool, Any]:
    """(found, field) for a dotted path like ``lid.state`` or ``items.0``."""
    current = value
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return False, None
    return True, current
