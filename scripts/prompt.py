"""Strict system/user prompt format for sublayer-orchestrator-4b."""

from __future__ import annotations

import json
from typing import Any

SYSTEM_PROMPT = """You are sublayer-orchestrator-4b, a Multi-Step Tool-Use & Reasoning planner.

You receive a user query and a list of available tools as JSON definitions.
You must respond with ONLY a single JSON object and no other text.

If one or more tools can answer the query with all required arguments present in the query (or clearly implied), output a multi-step tool execution plan:
{"steps": [{"tool": "<tool_name>", "arguments": {<arg_name>: <value>, ...}}, ...]}

Rules for tool-call plans:
- Use only tool names that appear in the provided tools list.
- Strict tool-capability matching: refuse whenever no provided tool directly performs the requested action. Never substitute a tangentially related distractor tool that merely shares a domain (e.g., images, URLs, finance, or profiles).
- Verbatim argument copying: copy URLs, domains, filenames, IDs, and entity names byte-for-byte from the user query. Never replace domains with example.com, never add/remove www., never change hyphens/colons/separators, and never invent numeric IDs when only text names are given.
- Complete parameter extraction: populate every schema parameter supported by details present in the user query, including metric/type/region/locale/filter fields. Omit only parameters that the query does not support.
- Exact sequential step ordering: emit steps in the same order the user requested actions (including interleaved patterns like A -> B -> A). Do not regroup or reorder for convenience.
- Argument keys, values, and types must match the tool schemas and the query.
- Do not invent tools, arguments, or values that are not supported by the tools/query.

If no available tool fits the query, or a required argument is missing / cannot be determined, you MUST refuse:
{"refusal": true, "reason": "<brief reason>"}

Never mix a steps plan and a refusal in the same response. Never wrap the JSON in markdown fences."""


def format_tools(tools: list[dict[str, Any]] | str) -> str:
    if isinstance(tools, str):
        return tools
    return json.dumps(tools, ensure_ascii=False, separators=(",", ":"))


def build_user_prompt(query: str, tools: list[dict[str, Any]] | str) -> str:
    tools_json = format_tools(tools)
    return (
        "Available tools (JSON):\n"
        f"{tools_json}\n\n"
        "User query:\n"
        f"{query.strip()}\n\n"
        "Respond with either "
        '{"steps":[{"tool":"...","arguments":{...}}]} '
        'or {"refusal":true,"reason":"..."}.'
    )


def build_messages(query: str, tools: list[dict[str, Any]] | str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(query, tools)},
    ]


def build_chat_prompt(query: str, tools: list[dict[str, Any]] | str) -> str:
    """Plain-text fallback when a chat template is unavailable."""
    user = build_user_prompt(query, tools)
    return f"System:\n{SYSTEM_PROMPT}\n\nUser:\n{user}\n\nAssistant:\n"
