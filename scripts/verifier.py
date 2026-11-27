"""Deterministic grading for sublayer-orchestrator-4b predictions."""

from __future__ import annotations

import json
import re
from typing import Any


SLICE_TAGS = (
    "single_step",
    "multi_step",
    "unseen_domain",
    "refusal_or_missing_arg",
)


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return text


def parse_prediction(raw: str | dict[str, Any] | None) -> tuple[bool, Any | None]:
    """Return (parse_valid, parsed_object)."""
    if isinstance(raw, dict):
        return True, raw
    if raw is None:
        return False, None
    text = _strip_code_fence(str(raw))
    if not text:
        return False, None
    try:
        return True, json.loads(text)
    except (json.JSONDecodeError, TypeError):
        # Best-effort: first JSON object substring
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                return True, json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return False, None
        return False, None


def schema_valid(obj: Any) -> bool:
    """Valid `steps` plan or `refusal` object (mutually exclusive)."""
    if not isinstance(obj, dict):
        return False
    has_steps = "steps" in obj
    has_refusal = "refusal" in obj
    if has_steps and has_refusal:
        return False
    if has_steps:
        steps = obj["steps"]
        if not isinstance(steps, list) or len(steps) == 0:
            return False
        for step in steps:
            if not isinstance(step, dict):
                return False
            if not isinstance(step.get("tool"), str) or not step["tool"]:
                return False
            args = step.get("arguments")
            if not isinstance(args, dict):
                return False
        return True
    if has_refusal:
        if obj.get("refusal") is not True:
            return False
        reason = obj.get("reason")
        return isinstance(reason, str) and bool(reason.strip())
    return False


def _is_refusal_target(target: dict[str, Any]) -> bool:
    return bool(target.get("refusal") is True)


def _target_steps(target: dict[str, Any]) -> list[dict[str, Any]]:
    steps = target.get("steps")
    if isinstance(steps, list):
        return steps
    return []


def tool_exact(pred: dict[str, Any], target: dict[str, Any]) -> bool:
    if _is_refusal_target(target):
        return pred.get("refusal") is True
    if "steps" not in pred:
        return False
    pred_tools = [s.get("tool") for s in pred.get("steps", [])]
    gold_tools = [s.get("tool") for s in _target_steps(target)]
    return pred_tools == gold_tools


def _norm_value(v: Any) -> Any:
    """Normalize for exact arg comparison while preserving types where possible."""
    if isinstance(v, dict):
        return {str(k): _norm_value(val) for k, val in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, list):
        return [_norm_value(x) for x in v]
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, int) and not isinstance(v, bool):
        return v
    if isinstance(v, float):
        return v
    return v


def arg_exact(pred: dict[str, Any], target: dict[str, Any]) -> bool:
    if _is_refusal_target(target):
        return pred.get("refusal") is True
    if "steps" not in pred:
        return False
    pred_steps = pred.get("steps", [])
    gold_steps = _target_steps(target)
    if len(pred_steps) != len(gold_steps):
        return False
    for p, g in zip(pred_steps, gold_steps):
        if p.get("tool") != g.get("tool"):
            return False
        if _norm_value(p.get("arguments", {})) != _norm_value(g.get("arguments", {})):
            return False
    return True


def refusal_acc(pred: dict[str, Any], target: dict[str, Any]) -> bool | None:
    """
    Score refusal behavior when the gold target is a refusal.
    Returns None when the sample is not a refusal case (not applicable).
    """
    if not _is_refusal_target(target):
        return None
    # Correct refuse vs falsely invoke tools
    if pred.get("refusal") is True and "steps" not in pred:
        return True
    if "steps" in pred:
        return False
    return False


def assign_slice_tags(
    target: dict[str, Any],
    *,
    unseen_domain: bool = False,
) -> list[str]:
    """Assign slice tags for a gold sample."""
    tags: list[str] = []
    if _is_refusal_target(target):
        tags.append("refusal_or_missing_arg")
    else:
        steps = _target_steps(target)
        if len(steps) >= 2:
            tags.append("multi_step")
        elif len(steps) == 1:
            tags.append("single_step")
    if unseen_domain:
        tags.append("unseen_domain")
    return tags


def grade_sample(
    prediction_raw: str | dict[str, Any] | None,
    target: dict[str, Any],
) -> dict[str, Any]:
    parse_ok, parsed = parse_prediction(prediction_raw)
    schema_ok = bool(parse_ok and schema_valid(parsed))
    tool_ok = bool(schema_ok and tool_exact(parsed, target))  # type: ignore[arg-type]
    arg_ok = bool(schema_ok and arg_exact(parsed, target))  # type: ignore[arg-type]

    refusal_score = None
    if _is_refusal_target(target):
        if schema_ok:
            refusal_score = refusal_acc(parsed, target)  # type: ignore[arg-type]
        else:
            refusal_score = False

    if _is_refusal_target(target):
        strict = bool(
            parse_ok
            and schema_ok
            and tool_ok
            and arg_ok
            and refusal_score is True
        )
    else:
        strict = bool(parse_ok and schema_ok and tool_ok and arg_ok)

    return {
        "parse_valid": bool(parse_ok),
        "schema_valid": schema_ok,
        "tool_exact": tool_ok,
        "arg_exact": arg_ok,
        "refusal_acc": refusal_score,
        "strict_task_pass": strict,
        "parsed": parsed if parse_ok else None,
    }


def aggregate_metrics(
    graded: list[dict[str, Any]],
    slice_tags_per_sample: list[list[str]] | None = None,
) -> dict[str, Any]:
    n = len(graded)
    if n == 0:
        return {"n": 0}

    def _mean(key: str, only_non_null: bool = False) -> float:
        vals = []
        for g in graded:
            v = g.get(key)
            if only_non_null and v is None:
                continue
            if v is None:
                continue
            vals.append(1.0 if v else 0.0)
        if not vals:
            return float("nan")
        return sum(vals) / len(vals)

    overall = {
        "n": n,
        "parse_valid": _mean("parse_valid"),
        "schema_valid": _mean("schema_valid"),
        "tool_exact": _mean("tool_exact"),
        "arg_exact": _mean("arg_exact"),
        "refusal_acc": _mean("refusal_acc", only_non_null=True),
        "strict_task_pass": _mean("strict_task_pass"),
    }

    slices: dict[str, Any] = {}
    if slice_tags_per_sample is not None:
        for tag in SLICE_TAGS:
            idxs = [i for i, tags in enumerate(slice_tags_per_sample) if tag in tags]
            if not idxs:
                slices[tag] = {"n": 0}
                continue
            sub = [graded[i] for i in idxs]
            slices[tag] = {
                "n": len(sub),
                "parse_valid": sum(1 for g in sub if g["parse_valid"]) / len(sub),
                "schema_valid": sum(1 for g in sub if g["schema_valid"]) / len(sub),
                "tool_exact": sum(1 for g in sub if g["tool_exact"]) / len(sub),
                "arg_exact": sum(1 for g in sub if g["arg_exact"]) / len(sub),
                "strict_task_pass": sum(1 for g in sub if g["strict_task_pass"]) / len(sub),
            }
            if tag == "refusal_or_missing_arg":
                refusal_vals = [g["refusal_acc"] for g in sub if g["refusal_acc"] is not None]
                slices[tag]["refusal_acc"] = (
                    sum(1 for v in refusal_vals if v) / len(refusal_vals) if refusal_vals else float("nan")
                )

    return {"overall": overall, "slices": slices}
