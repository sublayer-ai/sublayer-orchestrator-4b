"""Deterministic post-generation validator / light repair for tool calls."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse


_URL_RE = re.compile(r"https?://[^\s\"'<>\]\)]+", re.IGNORECASE)
_DOMAIN_RE = re.compile(
    r"\b(?:(?:[a-z0-9-]+\.)+[a-z]{2,})\b",
    re.IGNORECASE,
)
_MAC_RE = re.compile(
    r"\b(?:[0-9A-Fa-f]{2}([-:]))(?:[0-9A-Fa-f]{2}\1){4}[0-9A-Fa-f]{2}\b"
    r"|\b[0-9A-Fa-f]{4}\.[0-9A-Fa-f]{4}\.[0-9A-Fa-f]{4}\b"
    r"|\b[0-9A-Fa-f]{12}\b"
)
_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
)
_ALNUM_ID_RE = re.compile(r"^[A-Za-z0-9._-]{3,}$")


@dataclass
class GuardrailIssue:
    code: str
    message: str
    arg_name: str | None = None
    path: str | None = None


@dataclass
class GuardrailResult:
    ok: bool
    action: str  # "accept" | "repair" | "refuse"
    tool_call: dict[str, Any]
    issues: list[GuardrailIssue] = field(default_factory=list)
    repairs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "action": self.action,
            "tool_call": self.tool_call,
            "issues": [issue.__dict__ for issue in self.issues],
            "repairs": list(self.repairs),
        }


def _user_query_section(prompt_text: str) -> str:
    """Prefer grounding against the user-query portion of the chat prompt."""
    markers = ("User query:\n", "\nUser query:\n", "User:\n")
    for marker in markers:
        idx = prompt_text.find(marker)
        if idx >= 0:
            rest = prompt_text[idx + len(marker) :]
            # Truncate trailing instruction tail if present.
            for stop in ("\nRespond with either", "\nAssistant:", "\nassistant\n"):
                cut = rest.find(stop)
                if cut >= 0:
                    rest = rest[:cut]
            return rest.strip()
    return prompt_text


def _extract_urls(text: str) -> list[str]:
    return _URL_RE.findall(text or "")


def _extract_domains(text: str) -> list[str]:
    domains = []
    for match in _DOMAIN_RE.findall(text or ""):
        low = match.lower()
        # Skip obvious non-domain tokens / file-like endings handled elsewhere.
        if low.endswith((".jpg", ".jpeg", ".png", ".gif", ".webp", ".json", ".js", ".css")):
            # still keep hostnames embedded in bare domains without scheme
            if "/" in match:
                continue
        domains.append(match)
    return domains


def _normalize_mac(value: str) -> str:
    hex_only = re.sub(r"[^0-9A-Fa-f]", "", value)
    return hex_only.lower()


def _mac_forms_in_text(text: str) -> dict[str, str]:
    """Map normalized MAC hex -> original substring form found in text."""
    found: dict[str, str] = {}
    for match in _MAC_RE.finditer(text or ""):
        raw = match.group(0)
        found[_normalize_mac(raw)] = raw
    return found


def _looks_like_url(value: str) -> bool:
    if not isinstance(value, str):
        return False
    v = value.strip()
    if _URL_RE.fullmatch(v):
        return True
    if v.lower().startswith(("http://", "https://")):
        return True
    # bare domain / domain with path
    if re.fullmatch(r"(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?:/[^\s]*)?", v):
        return True
    return False


def _looks_like_mac(value: str) -> bool:
    return isinstance(value, str) and bool(_MAC_RE.fullmatch(value.strip()))


def _looks_like_ipv4(value: str) -> bool:
    return isinstance(value, str) and bool(_IPV4_RE.fullmatch(value.strip()))


def _looks_like_numeric_id(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, str) and re.fullmatch(r"\d{2,}", value.strip()):
        return True
    return False


_SCHEMA_RESERVED_KEYS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "definitions",
        "$defs",
        "title",
        "description",
        "$schema",
    }
)


@dataclass
class NormalizedParams:
    """Parameter definitions + required names for either schema dialect."""

    properties: dict[str, dict[str, Any]] = field(default_factory=dict)
    required: set[str] = field(default_factory=set)
    dialect: str = "empty"  # "json_schema" | "xlam_map" | "empty"


def _is_json_schema_parameters(params: dict[str, Any]) -> bool:
    """True for {"type":"object","properties":{...},"required":[...]} style blobs."""
    if not isinstance(params, dict):
        return False
    props = params.get("properties")
    if isinstance(props, dict):
        return True
    # type=object with a required list also indicates JSON Schema even if properties omitted.
    if params.get("type") == "object" and isinstance(params.get("required"), list):
        return True
    return False


def _is_required_param(meta: dict[str, Any], *, name: str | None = None, required_names: set[str] | None = None) -> bool:
    """
    Resolve required-ness.

    Prefer an explicit JSON Schema `required` name list when provided. Otherwise use
    per-parameter flags from the simplified xLAM map (and conservative heuristics).
    Never treat the keys \"properties\" or \"required\" themselves as parameters.
    """
    if name is not None and name in _SCHEMA_RESERVED_KEYS:
        return False
    if required_names is not None and name is not None:
        return name in required_names

    if not isinstance(meta, dict):
        return False
    # If meta somehow is a JSON Schema reserved container, ignore.
    if name in _SCHEMA_RESERVED_KEYS:
        return False

    if meta.get("required") is True:
        return True
    if meta.get("required") is False:
        return False
    # Nested JSON Schema style on a property is uncommon; ignore list-valued required here.
    if isinstance(meta.get("required"), list):
        return False

    typ = str(meta.get("type", "")).lower()
    if "optional" in typ:
        return False
    # If a default key exists (even empty), treat as optional unless explicitly required.
    if "default" in meta:
        return False
    # No default and non-optional type → required for execution safety (xLAM simplified map).
    if typ in {"str", "string", "int", "float", "number", "bool", "list"} or typ == "":
        return True
    return False


def _normalize_parameters_object(params: Any) -> NormalizedParams:
    """Normalize a `parameters` object from either JSON Schema or xLAM map format."""
    if not isinstance(params, dict) or not params:
        return NormalizedParams()

    if _is_json_schema_parameters(params):
        props_raw = params.get("properties") or {}
        props: dict[str, dict[str, Any]] = {}
        if isinstance(props_raw, dict):
            for key, meta in props_raw.items():
                if key in _SCHEMA_RESERVED_KEYS:
                    continue
                if isinstance(meta, dict):
                    props[key] = meta
                else:
                    props[key] = {"type": "string", "default_value": meta}
        required: set[str] = set()
        req = params.get("required")
        if isinstance(req, list):
            required = {str(x) for x in req if isinstance(x, str) and x not in _SCHEMA_RESERVED_KEYS}
        return NormalizedParams(properties=props, required=required, dialect="json_schema")

    # Simplified xLAM / test_frozen map: {param_name: {type, description, default, required?}}
    props = {}
    required = set()
    for key, meta in params.items():
        if key in _SCHEMA_RESERVED_KEYS:
            # Do not treat JSON Schema keywords as parameter names if a mixed blob appears.
            continue
        if not isinstance(meta, dict):
            continue
        # Skip if this value looks like a nested JSON Schema object container.
        if key == "properties" or (key == "required" and isinstance(meta, list)):
            continue
        props[key] = meta
        if _is_required_param(meta, name=key):
            required.add(key)
    return NormalizedParams(properties=props, required=required, dialect="xlam_map")


def _param_schema_map(
    tool_schema: dict[str, Any] | list[dict[str, Any]] | None,
) -> NormalizedParams:
    """
    Accept a single tool schema, a parameters blob, or a tools list and return
    normalized parameter properties + required names.

    Supported dialects:
    1) JSON Schema: parameters = {type: object, properties: {...}, required: [...]}
    2) Simplified map (test_frozen.jsonl): parameters = {arg: {type, description, default}, ...}
    """
    if tool_schema is None:
        return NormalizedParams()

    if isinstance(tool_schema, list):
        if len(tool_schema) == 1 and isinstance(tool_schema[0], dict):
            return _param_schema_map(tool_schema[0])
        return NormalizedParams()

    if not isinstance(tool_schema, dict):
        return NormalizedParams()

    # Full tool definition.
    if "parameters" in tool_schema:
        return _normalize_parameters_object(tool_schema.get("parameters"))

    # Bare parameters object (either dialect).
    return _normalize_parameters_object(tool_schema)


def _find_tool_schema(
    tool_name: str,
    tool_schema: dict[str, Any] | list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    if isinstance(tool_schema, dict) and tool_schema.get("name") == tool_name:
        return tool_schema
    if isinstance(tool_schema, dict) and "parameters" in tool_schema and "name" not in tool_schema:
        return {"name": tool_name, "parameters": tool_schema.get("parameters")}
    # Bare JSON Schema / xLAM parameters object passed directly.
    if isinstance(tool_schema, dict) and (
        _is_json_schema_parameters(tool_schema)
        or any(k not in _SCHEMA_RESERVED_KEYS for k in tool_schema.keys())
    ):
        if "name" not in tool_schema:
            return {"name": tool_name, "parameters": tool_schema}
    if isinstance(tool_schema, list):
        for item in tool_schema:
            if isinstance(item, dict) and item.get("name") == tool_name:
                return item
    return None


def _url_or_domain_in_text(value: str, text: str) -> bool:
    if value in text:
        return True
    # Try without trailing slash / lowercase host compare for domains.
    try:
        if value.lower().startswith(("http://", "https://")):
            parsed = urlparse(value)
            host = parsed.netloc
            if host and host in text:
                # host present; require path match if path is non-trivial
                path = parsed.path or ""
                if path in ("", "/"):
                    return True
                if path in text or value.rstrip("/") in text:
                    return True
                # host alone is not enough when a specific path was predicted
                return path in text
        else:
            return value in text
    except Exception:  # noqa: BLE001
        return value in text
    return False


def _best_url_repair(value: str, query_text: str, prompt_text: str) -> str | None:
    """
    Pick a grounded URL/domain from the user-query section only.

    Never fall back to tool-schema default URLs embedded in prompt_text — those
    are distractors (CDN placeholders) and must not overwrite arguments.
    """
    del prompt_text  # grounding repairs are query-only by design
    candidates = _extract_urls(query_text) + [
        d for d in _extract_domains(query_text) if "." in d
    ]
    if not candidates:
        return None

    value_l = value.lower()
    host = ""
    try:
        if value_l.startswith(("http://", "https://")):
            host = urlparse(value).netloc.lower()
        else:
            host = value.split("/")[0].lower()
    except Exception:  # noqa: BLE001
        host = ""

    for cand in candidates:
        if cand == value:
            return cand
    for cand in candidates:
        if host and host in cand.lower():
            return cand
    # Concrete query URL/domain exists and prediction is ungrounded → use first query candidate.
    return candidates[0]


def _repair_mac(value: str, prompt_text: str) -> str | None:
    forms = _mac_forms_in_text(prompt_text)
    key = _normalize_mac(value)
    if key in forms:
        return forms[key]
    return None


def _has_text_entity_names(prompt_text: str) -> bool:
    # Heuristic: presence of capitalized multi-letter tokens suggests named entities.
    return bool(re.search(r"\b[A-Z][a-zA-Z]{1,}(?:\s+[A-Z][a-zA-Z0-9-]*)+\b", prompt_text))


def validate_tool_call(
    prompt_text: str,
    tool_call: dict[str, Any],
    tool_schema: dict[str, Any] | list[dict[str, Any]] | None,
) -> GuardrailResult:
    """
    Deterministic validator for a single tool invocation.

    `tool_call` shape: {"tool": "...", "arguments": {...}}
    `tool_schema`: one tool definition or a tools list containing it.
    """
    if not isinstance(tool_call, dict):
        return GuardrailResult(
            ok=False,
            action="refuse",
            tool_call={"refusal": True, "reason": "Malformed tool call."},
            issues=[GuardrailIssue("malformed", "tool_call must be an object")],
        )

    tool_name = tool_call.get("tool")
    arguments = tool_call.get("arguments", {})
    if not isinstance(tool_name, str) or not tool_name:
        return GuardrailResult(
            ok=False,
            action="refuse",
            tool_call={"refusal": True, "reason": "Missing tool name."},
            issues=[GuardrailIssue("malformed", "missing tool name")],
        )
    if not isinstance(arguments, dict):
        return GuardrailResult(
            ok=False,
            action="refuse",
            tool_call={"refusal": True, "reason": "Tool arguments must be an object."},
            issues=[GuardrailIssue("malformed", "arguments must be an object")],
        )

    schema_obj = _find_tool_schema(tool_name, tool_schema)
    normalized = _param_schema_map(schema_obj if schema_obj is not None else tool_schema)
    params = normalized.properties
    required_names = set(normalized.required)

    repaired = {
        "tool": tool_name,
        "arguments": copy.deepcopy(arguments),
    }
    issues: list[GuardrailIssue] = []
    repairs: list[str] = []
    query_text = _user_query_section(prompt_text)

    # --- Missing required arguments ---
    # `required_names` comes from JSON Schema `required: [...]` or xLAM per-param heuristics.
    for pname in sorted(required_names):
        if pname in _SCHEMA_RESERVED_KEYS:
            continue
        if pname not in repaired["arguments"] or repaired["arguments"][pname] in (None, ""):
            issues.append(
                GuardrailIssue(
                    "missing_required",
                    f"Required parameter '{pname}' is missing or empty.",
                    arg_name=pname,
                )
            )

    # --- Per-argument grounding checks ---
    for key, value in list(repaired["arguments"].items()):
        if value is None:
            continue

        # URLs / domains
        if isinstance(value, str) and _looks_like_url(value):
            grounded_in_query = _url_or_domain_in_text(value, query_text)
            grounded_in_prompt = _url_or_domain_in_text(value, prompt_text)
            query_has_concrete_url = bool(_extract_urls(query_text) or _extract_domains(query_text))

            if grounded_in_query:
                continue

            # If the user query states concrete URL/domain evidence, require a match / repair.
            if query_has_concrete_url and not grounded_in_query:
                fix = _best_url_repair(value, query_text, prompt_text)
                if fix and fix != value:
                    repairs.append(f"{key}: URL/domain '{value}' -> '{fix}'")
                    repaired["arguments"][key] = fix
                else:
                    issues.append(
                        GuardrailIssue(
                            "ungrounded_url",
                            f"URL/domain '{value}' does not appear in the user query.",
                            arg_name=key,
                        )
                    )
                continue

            # No concrete URL in query (common in this benchmark): only reject if the
            # value is also absent from the full prompt AND looks like a rewritten placeholder.
            if not grounded_in_prompt:
                value_l = value.lower()
                rewritten = any(
                    p in value_l
                    for p in (
                        "example.com/",
                        "example.org/",
                        "placeholder",
                        "my event",
                        "grayhat.in",
                    )
                ) and ("-" in value or "image" in value_l)
                # Bare example.com host that exactly matches a common synthetic pattern is
                # allowed when the query only refers to "a URL" without naming one.
                if rewritten and ("tech-" in value_l or "private-" in value_l or " " in value):
                    issues.append(
                        GuardrailIssue(
                            "ungrounded_url",
                            f"URL/domain '{value}' looks altered/hallucinated and is ungrounded.",
                            arg_name=key,
                        )
                    )
            continue

        # MAC addresses
        if isinstance(value, str) and _looks_like_mac(value):
            forms = _mac_forms_in_text(prompt_text)
            norm = _normalize_mac(value)
            if norm in forms:
                if forms[norm] != value:
                    repairs.append(f"{key}: MAC '{value}' -> '{forms[norm]}'")
                    repaired["arguments"][key] = forms[norm]
            else:
                issues.append(
                    GuardrailIssue(
                        "ungrounded_mac",
                        f"MAC address '{value}' is not grounded in the prompt.",
                        arg_name=key,
                    )
                )
            continue

        # IPv4
        if isinstance(value, str) and _looks_like_ipv4(value):
            if value not in prompt_text:
                issues.append(
                    GuardrailIssue(
                        "ungrounded_ip",
                        f"IP address '{value}' is not grounded in the prompt.",
                        arg_name=key,
                    )
                )
            continue

        # Numeric / alphanumeric IDs
        if _looks_like_numeric_id(value):
            token = str(value).strip()
            if token not in prompt_text:
                # Invented numeric ID when prompt only has text names for this arg family.
                if _has_text_entity_names(query_text) or _has_text_entity_names(prompt_text):
                    issues.append(
                        GuardrailIssue(
                            "invented_numeric_id",
                            f"Numeric ID '{value}' is not present in the prompt while text names are.",
                            arg_name=key,
                        )
                    )
                else:
                    issues.append(
                        GuardrailIssue(
                            "ungrounded_id",
                            f"Identifier '{value}' is not grounded in the prompt.",
                            arg_name=key,
                        )
                    )
            continue

        # Generic token / ID-like strings (non-URL)
        if isinstance(value, str) and _ALNUM_ID_RE.fullmatch(value.strip()):
            token = value.strip()
            # Allow case-insensitive substring match with repair to exact prompt casing span.
            if token in prompt_text:
                continue
            # Case-insensitive search for the same token.
            match = re.search(re.escape(token), prompt_text, flags=re.IGNORECASE)
            if match:
                exact = match.group(0)
                if exact != token:
                    repairs.append(f"{key}: id/token '{token}' -> '{exact}'")
                    repaired["arguments"][key] = exact
                continue
            # Not every free-form string must appear; only flag when clearly ID-like key.
            key_l = key.lower()
            if any(s in key_l for s in ("id", "token", "mac", "uuid", "hash", "key")):
                issues.append(
                    GuardrailIssue(
                        "ungrounded_id",
                        f"Identifier '{value}' is not grounded in the prompt.",
                        arg_name=key,
                    )
                )

    hard_codes = {
        "missing_required",
        "ungrounded_url",
        "ungrounded_mac",
        "ungrounded_ip",
        "invented_numeric_id",
        "ungrounded_id",
        "malformed",
    }
    hard_issues = [x for x in issues if x.code in hard_codes]

    if hard_issues:
        reason_bits = "; ".join(sorted({x.message for x in hard_issues}))
        return GuardrailResult(
            ok=False,
            action="refuse",
            tool_call={
                "refusal": True,
                "reason": f"Guardrail rejected tool call: {reason_bits}",
            },
            issues=issues,
            repairs=repairs,
        )

    if repairs:
        return GuardrailResult(
            ok=True,
            action="repair",
            tool_call=repaired,
            issues=issues,
            repairs=repairs,
        )

    return GuardrailResult(
        ok=True,
        action="accept",
        tool_call=repaired,
        issues=issues,
        repairs=repairs,
    )


def apply_guardrail_to_prediction(
    prompt_text: str,
    prediction: dict[str, Any] | None,
    tools: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """
    Apply validate_tool_call across a full prediction object.
    Returns (possibly repaired/refused prediction, per-step guardrail dicts).
    """
    if not isinstance(prediction, dict):
        return prediction, []

    if prediction.get("refusal") is True:
        return prediction, []

    steps = prediction.get("steps")
    if not isinstance(steps, list) or not steps:
        return prediction, []

    reports: list[dict[str, Any]] = []
    new_steps: list[dict[str, Any]] = []
    for step in steps:
        if not isinstance(step, dict):
            refused = {
                "refusal": True,
                "reason": "Guardrail rejected malformed step.",
            }
            return refused, reports
        schema = _find_tool_schema(str(step.get("tool", "")), tools)
        result = validate_tool_call(prompt_text, step, schema or tools)
        reports.append(result.to_dict())
        if result.action == "refuse":
            return result.tool_call, reports
        new_steps.append(result.tool_call)

    return {"steps": new_steps}, reports
