"""Controlled schema-only tool executor for Orchestrator-4B evaluations.

xLAM tool definitions do not ship live API backends in this repository.
This executor therefore validates and "executes" tool calls against the
provided tool schemas only — no network I/O. Success means the call is
executable under the schema contract, not that a remote service returned data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class StepExecutionResult:
    ok: bool
    tool: str | None
    error_code: str | None = None
    message: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "tool": self.tool,
            "error_code": self.error_code,
            "message": self.message,
            "arguments": self.arguments,
        }


@dataclass
class PlanExecutionResult:
    """Outcome of executing a predicted plan in the controlled environment."""

    plan_executable: bool
    steps: list[StepExecutionResult] = field(default_factory=list)
    failure_kind: str | None = None  # parse|schema|tool_missing|arg_invalid|refusal|empty
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_executable": self.plan_executable,
            "failure_kind": self.failure_kind,
            "message": self.message,
            "steps": [s.to_dict() for s in self.steps],
        }


def _tool_index(tools: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for tool in tools or []:
        name = tool.get("name")
        if isinstance(name, str) and name:
            index[name] = tool
    return index


def _parameters_blob(tool: dict[str, Any]) -> dict[str, Any]:
    """Support xLAM `parameters` and JSON-Schema-style `parameters.properties`."""
    params = tool.get("parameters")
    if not isinstance(params, dict):
        return {}
    # JSON Schema dialect
    if isinstance(params.get("properties"), dict):
        return params
    # xLAM flat dialect: {arg: {type, required, ...}, ...}
    return params


def _required_args(params: dict[str, Any]) -> list[str]:
    if "properties" in params and isinstance(params.get("properties"), dict):
        req = params.get("required")
        if isinstance(req, list):
            return [str(x) for x in req]
        # fall through: some schemas mark required on each property
        out = []
        for name, spec in params["properties"].items():
            if isinstance(spec, dict) and spec.get("required") is True:
                out.append(str(name))
        return out
    out = []
    for name, spec in params.items():
        if name in {"type", "properties", "required", "additionalProperties"}:
            continue
        if isinstance(spec, dict) and spec.get("required") is True:
            out.append(str(name))
    return out


def _property_specs(params: dict[str, Any]) -> dict[str, Any]:
    if isinstance(params.get("properties"), dict):
        return params["properties"]
    specs = {}
    for name, spec in params.items():
        if name in {"type", "properties", "required", "additionalProperties"}:
            continue
        if isinstance(spec, dict):
            specs[str(name)] = spec
    return specs


def _type_ok(value: Any, expected: Any) -> bool:
    if expected is None:
        return True
    if isinstance(expected, list):
        return any(_type_ok(value, e) for e in expected)
    t = str(expected).lower()
    if t in {"string", "str"}:
        return isinstance(value, str)
    if t in {"integer", "int"}:
        return isinstance(value, int) and not isinstance(value, bool)
    if t in {"number", "float"}:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t in {"boolean", "bool"}:
        return isinstance(value, bool)
    if t in {"array", "list"}:
        return isinstance(value, list)
    if t in {"object", "dict"}:
        return isinstance(value, dict)
    return True


def execute_step(step: dict[str, Any], tools: list[dict[str, Any]]) -> StepExecutionResult:
    if not isinstance(step, dict):
        return StepExecutionResult(False, None, "malformed_step", "Step is not an object")
    tool_name = step.get("tool")
    args = step.get("arguments")
    if not isinstance(tool_name, str) or not tool_name:
        return StepExecutionResult(False, None, "missing_tool_name", "Missing tool name")
    if not isinstance(args, dict):
        return StepExecutionResult(False, tool_name, "missing_arguments", "arguments must be an object")

    index = _tool_index(tools)
    tool = index.get(tool_name)
    if tool is None:
        return StepExecutionResult(
            False,
            tool_name,
            "unknown_tool",
            f"Tool '{tool_name}' is not in the provided tool list",
            args,
        )

    params = _parameters_blob(tool)
    required = _required_args(params)
    missing = [r for r in required if r not in args]
    if missing:
        return StepExecutionResult(
            False,
            tool_name,
            "missing_required_args",
            f"Missing required arguments: {missing}",
            args,
        )

    specs = _property_specs(params)
    for key, value in args.items():
        spec = specs.get(str(key))
        if not isinstance(spec, dict):
            continue
        expected = spec.get("type")
        if expected is not None and not _type_ok(value, expected):
            return StepExecutionResult(
                False,
                tool_name,
                "type_mismatch",
                f"Argument '{key}' expected type {expected}, got {type(value).__name__}",
                args,
            )

    # Controlled success: schema-valid call is treated as executed.
    return StepExecutionResult(True, tool_name, None, "schema_execution_ok", args)


def execute_prediction(
    parsed: dict[str, Any] | None,
    *,
    tools: list[dict[str, Any]],
    schema_ok: bool,
) -> PlanExecutionResult:
    """Execute a parsed prediction in the controlled schema environment."""
    if parsed is None:
        return PlanExecutionResult(False, failure_kind="parse", message="Unparseable prediction")
    if not schema_ok:
        return PlanExecutionResult(False, failure_kind="schema", message="Schema-invalid prediction")

    if parsed.get("refusal") is True:
        # Refusals are not tool executions; they are a valid terminal action.
        return PlanExecutionResult(
            True,
            failure_kind=None,
            message="refusal_terminal",
        )

    steps = parsed.get("steps")
    if not isinstance(steps, list) or not steps:
        return PlanExecutionResult(False, failure_kind="empty", message="No steps to execute")

    results: list[StepExecutionResult] = []
    for step in steps:
        result = execute_step(step, tools)
        results.append(result)
        if not result.ok:
            return PlanExecutionResult(
                False,
                steps=results,
                failure_kind=result.error_code or "arg_invalid",
                message=result.message,
            )
    return PlanExecutionResult(True, steps=results, message="all_steps_executable")
