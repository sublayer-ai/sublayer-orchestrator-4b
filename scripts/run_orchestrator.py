#!/usr/bin/env python3
"""CLI + importable runner for the merged Qwen3.5-4B orchestrator with guardrails."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from guardrail import validate_tool_call  # noqa: E402
from prompt import build_chat_prompt, build_messages, build_user_prompt  # noqa: E402
from verifier import parse_prediction  # noqa: E402

DEFAULT_MODEL_DIR = ROOT / "outputs" / "qwen35_4b_orchestrator_merged"
DEFAULT_MAX_MEMORY = {0: "13GiB", "cpu": "5GiB"}


@dataclass
class GuardrailedStep:
    action: str
    raw_tool_call: dict[str, Any]
    final_tool_call: dict[str, Any]
    issues: list[dict[str, Any]] = field(default_factory=list)
    repairs: list[str] = field(default_factory=list)
    execution: dict[str, Any] | None = None


@dataclass
class OrchestratorResult:
    query: str
    tools: list[dict[str, Any]]
    prompt_text: str
    raw_generation: str
    parsed: dict[str, Any] | None
    parse_ok: bool
    steps: list[GuardrailedStep] = field(default_factory=list)
    final_plan: dict[str, Any] | None = None
    refused: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "tools": self.tools,
            "prompt_text": self.prompt_text,
            "raw_generation": self.raw_generation,
            "parsed": self.parsed,
            "parse_ok": self.parse_ok,
            "refused": self.refused,
            "final_plan": self.final_plan,
            "steps": [asdict(s) for s in self.steps],
        }


def _offline_mode() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip() in {"1", "true", "True", "yes", "YES"}


def _extract_assistant_text(decoded: str) -> str:
    text = decoded.strip()
    for marker in ("assistant\n", "Assistant:\n", "<|im_start|>assistant\n"):
        if marker in text:
            text = text.split(marker)[-1].strip()
    if text.endswith("<|im_end|>"):
        text = text[: -len("<|im_end|>")].strip()
    return text


def render_generation_prompt(tokenizer, query: str, tools: list[dict[str, Any]]) -> str:
    """Match eval_benchmark / train prompt construction."""
    messages = build_messages(query, tools)
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    return build_chat_prompt(query, tools)


def load_orchestrator_model(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    *,
    max_memory: dict[Any, str] | None = None,
):
    """Load merged orchestrator weights (bf16, ROCm-friendly memory caps)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = Path(model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    local_files_only = _offline_mode()
    if max_memory is None:
        max_memory = dict(DEFAULT_MAX_MEMORY)

    print(
        f"Loading orchestrator from {model_dir} "
        f"(bf16, device_map=auto, max_memory={max_memory}, "
        f"HF_HUB_OFFLINE={local_files_only})"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        max_memory=max_memory,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    model.eval()
    return model, tokenizer


def generate_raw(
    model,
    tokenizer,
    query: str,
    tools: list[dict[str, Any]],
    *,
    max_new_tokens: int = 512,
) -> tuple[str, str]:
    """Return (raw_generation, chat_prompt_used_for_generation)."""
    import torch

    chat_prompt = render_generation_prompt(tokenizer, query, tools)
    inputs = tokenizer(chat_prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    input_len = int(inputs["input_ids"].shape[-1])

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    gen_ids = out[0][input_len:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    text = _extract_assistant_text(text)
    return text, chat_prompt


def stub_execute_tool(tool_call: dict[str, Any]) -> dict[str, Any]:
    """Safe dry-run executor — does not call any external API."""
    return {
        "status": "dry_run",
        "executed": False,
        "tool": tool_call.get("tool"),
        "arguments": tool_call.get("arguments", {}),
        "result": {
            "message": "Stub executor: tool call accepted by guardrail but not executed.",
        },
    }


def apply_guardrails_and_maybe_execute(
    *,
    prompt_text: str,
    parsed: dict[str, Any] | None,
    tools: list[dict[str, Any]],
    execute: bool = False,
) -> tuple[list[GuardrailedStep], dict[str, Any] | None, bool]:
    """
    Validate each parsed tool call.
    Returns (steps, final_plan, refused).
    """
    if not isinstance(parsed, dict):
        refused = {
            "refusal": True,
            "reason": "Model output was not valid JSON.",
        }
        step = GuardrailedStep(
            action="refuse",
            raw_tool_call={},
            final_tool_call=refused,
            issues=[{"code": "parse_error", "message": "Invalid JSON tool plan"}],
        )
        return [step], refused, True

    if parsed.get("refusal") is True:
        step = GuardrailedStep(
            action="refuse",
            raw_tool_call=parsed,
            final_tool_call=parsed,
            issues=[],
        )
        return [step], parsed, True

    steps_in = parsed.get("steps")
    if not isinstance(steps_in, list) or not steps_in:
        refused = {
            "refusal": True,
            "reason": "Model output had no executable steps.",
        }
        step = GuardrailedStep(
            action="refuse",
            raw_tool_call=parsed,
            final_tool_call=refused,
            issues=[{"code": "empty_steps", "message": "No steps in plan"}],
        )
        return [step], refused, True

    out_steps: list[GuardrailedStep] = []
    final_steps: list[dict[str, Any]] = []

    for raw_step in steps_in:
        if not isinstance(raw_step, dict):
            refused = {
                "refusal": True,
                "reason": "Guardrail rejected malformed step.",
            }
            step = GuardrailedStep(
                action="refuse",
                raw_tool_call={"invalid": raw_step},
                final_tool_call=refused,
                issues=[{"code": "malformed", "message": "Step is not an object"}],
            )
            out_steps.append(step)
            return out_steps, refused, True

        tool_name = str(raw_step.get("tool", ""))
        schema = next((t for t in tools if isinstance(t, dict) and t.get("name") == tool_name), tools)
        result = validate_tool_call(prompt_text, raw_step, schema)

        if result.action == "refuse":
            step = GuardrailedStep(
                action="refuse",
                raw_tool_call=raw_step,
                final_tool_call=result.tool_call,
                issues=[i.__dict__ for i in result.issues],
                repairs=list(result.repairs),
            )
            out_steps.append(step)
            print("[guardrail] REFUSE")
            for issue in result.issues:
                print(f"  - {issue.code}: {issue.message}")
            print(f"  tool_call: {json.dumps(result.tool_call, ensure_ascii=False)}")
            return out_steps, result.tool_call, True

        if result.action == "repair":
            print("[guardrail] REPAIR")
            for item in result.repairs:
                print(f"  - {item}")
            final_call = result.tool_call
        else:
            print(f"[guardrail] ACCEPT tool={result.tool_call.get('tool')}")
            final_call = result.tool_call

        execution = None
        if execute:
            execution = stub_execute_tool(final_call)
            print(f"[executor] dry-run -> {json.dumps(execution, ensure_ascii=False)}")
        else:
            execution = stub_execute_tool(final_call)
            print(f"[executor] dry-run (default) -> {json.dumps(execution, ensure_ascii=False)}")

        out_steps.append(
            GuardrailedStep(
                action=result.action,
                raw_tool_call=raw_step,
                final_tool_call=final_call,
                issues=[i.__dict__ for i in result.issues],
                repairs=list(result.repairs),
                execution=execution,
            )
        )
        final_steps.append(final_call)

    return out_steps, {"steps": final_steps}, False


def run_orchestrator(
    query: str,
    tools: list[dict[str, Any]],
    *,
    model=None,
    tokenizer=None,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    max_new_tokens: int = 512,
    execute: bool = False,
    max_memory: dict[Any, str] | None = None,
) -> OrchestratorResult:
    """
    Importable entrypoint: generate -> parse -> guardrail -> dry-run stub execute.
    """
    if model is None or tokenizer is None:
        model, tokenizer = load_orchestrator_model(model_dir, max_memory=max_memory)

    # Guardrail grounding uses the same user-facing prompt body as training/eval.
    prompt_text = build_user_prompt(query, tools)
    raw_generation, _chat_prompt = generate_raw(
        model,
        tokenizer,
        query,
        tools,
        max_new_tokens=max_new_tokens,
    )
    parse_ok, parsed = parse_prediction(raw_generation)
    parsed_dict = parsed if isinstance(parsed, dict) else None

    steps, final_plan, refused = apply_guardrails_and_maybe_execute(
        prompt_text=prompt_text,
        parsed=parsed_dict,
        tools=tools,
        execute=execute,
    )

    return OrchestratorResult(
        query=query,
        tools=tools,
        prompt_text=prompt_text,
        raw_generation=raw_generation,
        parsed=parsed_dict,
        parse_ok=parse_ok,
        steps=steps,
        final_plan=final_plan,
        refused=refused,
    )


def print_summary(result: OrchestratorResult) -> None:
    print("\n========== ORCHESTRATOR SUMMARY ==========")
    print(f"Query: {result.query}")
    print(f"Parse OK: {result.parse_ok}")
    print("\n--- Raw generation ---")
    print(result.raw_generation)
    print("\n--- Parsed ---")
    print(json.dumps(result.parsed, ensure_ascii=False, indent=2))
    print("\n--- Guardrail decisions ---")
    for i, step in enumerate(result.steps):
        print(f"[{i}] action={step.action}")
        if step.repairs:
            print(f"    repairs: {step.repairs}")
        if step.issues:
            print(f"    issues: {json.dumps(step.issues, ensure_ascii=False)}")
        print(f"    raw:   {json.dumps(step.raw_tool_call, ensure_ascii=False)}")
        print(f"    final: {json.dumps(step.final_tool_call, ensure_ascii=False)}")
        if step.execution is not None:
            print(f"    exec:  {json.dumps(step.execution, ensure_ascii=False)}")
    print("\n--- Final plan ---")
    print(json.dumps(result.final_plan, ensure_ascii=False, indent=2))
    print(f"Refused: {result.refused}")
    print("==========================================\n")


def _load_tools_arg(tools_arg: str) -> list[dict[str, Any]]:
    path = Path(tools_arg)
    if path.exists():
        obj = json.loads(path.read_text(encoding="utf-8"))
    else:
        obj = json.loads(tools_arg)
    if isinstance(obj, dict) and "tools" in obj:
        obj = obj["tools"]
    if not isinstance(obj, list):
        raise ValueError("--tools must be a JSON list (or a file containing one / {tools:[...]})")
    return obj


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True, help="User query string")
    parser.add_argument(
        "--tools",
        required=True,
        help="JSON tools list string, or path to a JSON file",
    )
    parser.add_argument(
        "--model_dir",
        default=str(DEFAULT_MODEL_DIR),
        help="Path to merged orchestrator weights",
    )
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run the dry-run/stub executor on accepted/repaired calls (always non-network)",
    )
    parser.add_argument(
        "--json_out",
        default=None,
        help="Optional path to write the full OrchestratorResult JSON",
    )
    args = parser.parse_args(argv)

    tools = _load_tools_arg(args.tools)
    result = run_orchestrator(
        args.query,
        tools,
        model_dir=args.model_dir,
        max_new_tokens=args.max_new_tokens,
        execute=bool(args.execute),
    )
    print_summary(result)

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {out}")

    return 0 if result.parse_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
