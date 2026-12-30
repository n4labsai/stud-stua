"""Registry loader, FunctionGemma syntax formatter/parser, and lightweight schema validator.

Core design:
- STUA (Speech to Useful Actions) exposes executable tools from `registry/tools/*.json`.
- STUD (Speech to Useful Data) exposes data record schemas from `registry/schemas/*.json`
  as FunctionGemma extraction functions named `extract_<schema_name>`.
  This lets a single 270M FunctionGemma checkpoint serve both STUD and STUA using its
  native `<start_function_call>call:name{...}<end_function_call>` control tokens.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

STUD_PREFIX = "extract_"

START_CALL = "<start_function_call>"
END_CALL = "<end_function_call>"
ESCAPE = "<escape>"

DEVELOPER_HEADER_STUA = (
    "Current date and time given in YYYY-MM-DDTHH:MM:SS format: {now_iso}\n"
    "Day of week is {weekday}\n"
    "Mode: STUA (Speech to Useful Actions). Emit zero or more tool calls for actionable requests; "
    "emit no call if no action is requested.\n"
    "You are a model that can do function calling with the following functions"
)

DEVELOPER_HEADER_STUD = (
    "Current date and time given in YYYY-MM-DDTHH:MM:SS format: {now_iso}\n"
    "Day of week is {weekday}\n"
    "Mode: STUD (Speech to Useful Data). Extract zero or more typed data records using the extract_* functions; "
    "emit no call if the utterance contains no useful structured data.\n"
    "You are a model that can do function calling with the following functions"
)


@dataclass
class Registry:
    schemas: dict[str, dict[str, Any]] = field(default_factory=dict)
    tools: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_dir(cls, registry_dir: str | Path) -> "Registry":
        root = Path(registry_dir)
        schemas: dict[str, dict[str, Any]] = {}
        tools: dict[str, dict[str, Any]] = {}
        for p in sorted((root / "schemas").glob("*.json")):
            spec = json.loads(p.read_text(encoding="utf-8"))
            schemas[spec["name"]] = spec
        for p in sorted((root / "tools").glob("*.json")):
            spec = json.loads(p.read_text(encoding="utf-8"))
            tools[spec["name"]] = spec
        return cls(schemas=schemas, tools=tools)

    def stud_tool_declarations(
        self, names: list[str] | None = None, extra_schemas: list[dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        selected = [self.schemas[n] for n in (names if names is not None else sorted(self.schemas))]
        if extra_schemas:
            selected.extend(extra_schemas)
        decls = []
        for s in selected:
            decls.append(schema_to_function_decl(s))
        return decls

    def stua_tool_declarations(
        self, names: list[str] | None = None, extra_tools: list[dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        selected = [self.tools[n] for n in (names if names is not None else sorted(self.tools))]
        if extra_tools:
            selected.extend(extra_tools)
        return [tool_to_function_decl(t) for t in selected]


def _normalize_schema_types(obj: Any) -> Any:
    """Return a deep copy with lowercase JSON Schema types (Transformers chat template format)."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "type" and isinstance(v, str):
                out[k] = v.lower()
            else:
                out[k] = _normalize_schema_types(v)
        return out
    if isinstance(obj, list):
        return [_normalize_schema_types(x) for x in obj]
    return copy.deepcopy(obj)


def schema_to_function_decl(schema_spec: dict[str, Any]) -> dict[str, Any]:
    """Convert a STUD record schema into an OpenAI/HF tool declaration for FunctionGemma."""
    name = schema_spec["name"]
    fn_name = name if name.startswith(STUD_PREFIX) else f"{STUD_PREFIX}{name}"
    return {
        "type": "function",
        "function": {
            "name": fn_name,
            "description": f"Extract a `{name}` data record. {schema_spec.get('description', '')}".strip(),
            "parameters": _normalize_schema_types(schema_spec["parameters"]),
        },
    }


def tool_to_function_decl(tool_spec: dict[str, Any]) -> dict[str, Any]:
    """Convert a STUA tool spec into an OpenAI/HF tool declaration for FunctionGemma."""
    return {
        "type": "function",
        "function": {
            "name": tool_spec["name"],
            "description": tool_spec.get("description", ""),
            "parameters": _normalize_schema_types(tool_spec["parameters"]),
        },
    }


def build_developer_message(mode: str, reference_time: str | datetime) -> str:
    """Build FunctionGemma's developer prompt with ISO timestamp and weekday."""
    dt = datetime.fromisoformat(reference_time) if isinstance(reference_time, str) else reference_time
    now_iso = dt.strftime("%Y-%m-%dT%H:%M:%S")
    weekday = dt.strftime("%A")
    template = DEVELOPER_HEADER_STUD if mode == "stud" else DEVELOPER_HEADER_STUA
    return template.format(now_iso=now_iso, weekday=weekday)


# ---------------------------------------------------------------------------
# FunctionGemma canonical call formatting & deterministic recursive parser
# ---------------------------------------------------------------------------


def _format_fg_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if val is None:
        return "null"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        return f"{ESCAPE}{val}{ESCAPE}"
    if isinstance(val, list):
        return "[" + ",".join(_format_fg_value(v) for v in val) + "]"
    if isinstance(val, dict):
        items = sorted(val.items(), key=lambda kv: kv[0])
        return "{" + ",".join(f"{k}:{_format_fg_value(v)}" for k, v in items if v is not None) + "}"
    return f"{ESCAPE}{val}{ESCAPE}"


def format_function_call(name: str, arguments: dict[str, Any]) -> str:
    """Serialize one call into FunctionGemma's exact token format."""
    body = _format_fg_value(arguments or {})
    return f"{START_CALL}call:{name}{body}{END_CALL}"


def format_stud_records(records: list[dict[str, Any]]) -> str:
    """Serialize a list of STUD records `[{'type': ..., 'data': {...}}]` into FunctionGemma calls."""
    if not records:
        return "No structured data found."
    parts = []
    for rec in records:
        rtype = rec["type"]
        fn_name = rtype if rtype.startswith(STUD_PREFIX) else f"{STUD_PREFIX}{rtype}"
        parts.append(format_function_call(fn_name, rec.get("data", {})))
    return "".join(parts)


def format_stua_actions(actions: list[dict[str, Any]]) -> str:
    """Serialize a list of STUA actions `[{'name': ..., 'arguments': {...}}]` into FunctionGemma calls."""
    if not actions:
        return "No action needed."
    return "".join(format_function_call(a["name"], a.get("arguments", {})) for a in actions)


class _FGParser:
    """Recursive-descent parser for FunctionGemma `{k:<escape>v<escape>,...}` payloads."""

    def __init__(self, text: str) -> None:
        self.s = text
        self.n = len(text)
        self.i = 0

    def _skip_ws(self) -> None:
        while self.i < self.n and self.s[self.i] in " \t\r\n":
            self.i += 1

    def parse_value(self) -> Any:
        self._skip_ws()
        if self.i >= self.n:
            raise ValueError("Unexpected end of input")
        if self.s.startswith(ESCAPE, self.i):
            return self._parse_escaped_string()
        ch = self.s[self.i]
        if ch == "{":
            return self.parse_object()
        if ch == "[":
            return self._parse_array()
        if ch in ('"', "'"):
            return self._parse_quoted_string(ch)
        return self._parse_primitive()

    def _parse_escaped_string(self) -> str:
        self.i += len(ESCAPE)
        end = self.s.find(ESCAPE, self.i)
        if end == -1:
            raise ValueError("Unterminated <escape> string")
        val = self.s[self.i : end]
        self.i = end + len(ESCAPE)
        return val

    def _parse_quoted_string(self, quote: str) -> str:
        self.i += 1
        out: list[str] = []
        while self.i < self.n:
            ch = self.s[self.i]
            if ch == "\\" and self.i + 1 < self.n:
                out.append(self.s[self.i + 1])
                self.i += 2
            elif ch == quote:
                self.i += 1
                return "".join(out)
            else:
                out.append(ch)
                self.i += 1
        raise ValueError("Unterminated quoted string")

    def _parse_array(self) -> list[Any]:
        self.i += 1  # '['
        items: list[Any] = []
        self._skip_ws()
        if self.i < self.n and self.s[self.i] == "]":
            self.i += 1
            return items
        while self.i < self.n:
            items.append(self.parse_value())
            self._skip_ws()
            if self.i < self.n and self.s[self.i] == ",":
                self.i += 1
                continue
            if self.i < self.n and self.s[self.i] == "]":
                self.i += 1
                return items
            raise ValueError(f"Expected ',' or ']' at {self.i}")
        raise ValueError("Unterminated array")

    def parse_object(self) -> dict[str, Any]:
        self._skip_ws()
        if self.i >= self.n or self.s[self.i] != "{":
            raise ValueError(f"Expected '{{' at {self.i}")
        self.i += 1
        obj: dict[str, Any] = {}
        self._skip_ws()
        if self.i < self.n and self.s[self.i] == "}":
            self.i += 1
            return obj
        while self.i < self.n:
            self._skip_ws()
            if self.s.startswith(ESCAPE, self.i):
                key = self._parse_escaped_string()
            elif self.s[self.i] in ('"', "'"):
                key = self._parse_quoted_string(self.s[self.i])
            else:
                start = self.i
                while self.i < self.n and self.s[self.i] not in ":,} \t\r\n":
                    self.i += 1
                key = self.s[start : self.i]
            self._skip_ws()
            if self.i >= self.n or self.s[self.i] != ":":
                raise ValueError(f"Expected ':' after key {key!r} at {self.i}")
            self.i += 1
            val = self.parse_value()
            obj[key] = val
            self._skip_ws()
            if self.i < self.n and self.s[self.i] == ",":
                self.i += 1
                continue
            if self.i < self.n and self.s[self.i] == "}":
                self.i += 1
                return obj
            raise ValueError(f"Expected ',' or '}}' at {self.i}")
        raise ValueError("Unterminated object")

    def _parse_primitive(self) -> Any:
        start = self.i
        while self.i < self.n and self.s[self.i] not in ",}] \t\r\n":
            self.i += 1
        raw = self.s[start : self.i]
        low = raw.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if low == "null":
            return None
        try:
            if "." in raw or "e" in low:
                return float(raw)
            return int(raw)
        except ValueError:
            return raw


_CALL_BLOCK_RE = re.compile(
    r"(?:<start_function_call>)?\s*call:([A-Za-z_][A-Za-z0-9_]*)\s*(\{.*?\})\s*(?:<end_function_call>)?",
    re.DOTALL,
)


def parse_function_calls(text: str) -> list[dict[str, Any]]:
    """Extract all FunctionGemma calls from raw decoded model output.

    Supports both preserved special tokens (`<start_function_call>...<end_function_call>`)
    and `skip_special_tokens=True` output (`call:foo{...}`).
    """
    calls: list[dict[str, Any]] = []
    pos = 0
    marker = "call:"
    while True:
        idx = text.find(marker, pos)
        if idx == -1:
            break
        # Parse function name
        name_start = idx + len(marker)
        j = name_start
        while j < len(text) and (text[j].isalnum() or text[j] == "_"):
            j += 1
        name = text[name_start:j]
        if not name:
            pos = name_start
            continue
        while j < len(text) and text[j] in " \t\r\n":
            j += 1
        if j >= len(text) or text[j] != "{":
            pos = j
            continue
        parser = _FGParser(text[j:])
        try:
            args = parser.parse_object()
            calls.append({"name": name, "arguments": args})
            pos = j + parser.i
        except ValueError:
            pos = j + 1
    return calls


def calls_to_stud_records(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert parsed `extract_<type>` calls into clean STUD records."""
    records = []
    for c in calls:
        name = c["name"]
        rtype = name[len(STUD_PREFIX) :] if name.startswith(STUD_PREFIX) else name
        records.append({"type": rtype, "data": c.get("arguments", {})})
    return records


# ---------------------------------------------------------------------------
# Lightweight JSON-Schema validator (no external dependencies required)
# ---------------------------------------------------------------------------


def validate_against_parameters(
    data: dict[str, Any], parameters: dict[str, Any]
) -> list[str]:
    """Validate an arguments/record dict against an object JSON schema. Returns error strings."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return [f"Expected object, got {type(data).__name__}"]
    props = parameters.get("properties", {})
    required = parameters.get("required", [])
    for req in required:
        if req not in data or data[req] is None or data[req] == "":
            errors.append(f"Missing required field: {req}")
    for key, val in data.items():
        if key not in props:
            errors.append(f"Unknown field: {key}")
            continue
        spec = props[key]
        expected = spec.get("type", "").lower()
        if expected == "string" and not isinstance(val, str):
            errors.append(f"{key}: expected string, got {type(val).__name__}")
        elif expected == "integer" and (isinstance(val, bool) or not isinstance(val, int)):
            errors.append(f"{key}: expected integer, got {type(val).__name__}")
        elif expected == "number" and (isinstance(val, bool) or not isinstance(val, (int, float))):
            errors.append(f"{key}: expected number, got {type(val).__name__}")
        elif expected == "boolean" and not isinstance(val, bool):
            errors.append(f"{key}: expected boolean, got {type(val).__name__}")
        elif expected == "array":
            if not isinstance(val, list):
                errors.append(f"{key}: expected array, got {type(val).__name__}")
            else:
                item_spec = spec.get("items", {})
                item_enum = item_spec.get("enum")
                item_type = item_spec.get("type", "").lower()
                for idx, item in enumerate(val):
                    if item_type == "string" and not isinstance(item, str):
                        errors.append(f"{key}[{idx}]: expected string")
                    if item_enum and item not in item_enum:
                        errors.append(f"{key}[{idx}]: {item!r} not in {item_enum}")
        if "enum" in spec and val not in spec["enum"]:
            errors.append(f"{key}: {val!r} not in {spec['enum']}")
        if "minimum" in spec and isinstance(val, (int, float)) and not isinstance(val, bool):
            if val < spec["minimum"]:
                errors.append(f"{key}: {val} < minimum {spec['minimum']}")
    return errors


def validate_stud_record(record: dict[str, Any], registry: Registry) -> list[str]:
    rtype = record.get("type")
    if rtype not in registry.schemas:
        return [f"Unknown STUD schema: {rtype!r}"]
    return validate_against_parameters(record.get("data", {}), registry.schemas[rtype]["parameters"])


def validate_stua_action(action: dict[str, Any], registry: Registry) -> list[str]:
    name = action.get("name")
    if name not in registry.tools:
        return [f"Unknown STUA tool: {name!r}"]
    return validate_against_parameters(action.get("arguments", {}), registry.tools[name]["parameters"])
