#!/usr/bin/env python3
"""Evaluate a model/adapter on data/test_frozen.jsonl and update the benchmark report."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from compute_logger import ComputeLogger  # noqa: E402
from prompt import build_messages  # noqa: E402
from verifier import aggregate_metrics, grade_sample  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_assistant_text(decoded: str) -> str:
    text = decoded.strip()
    # Prefer content after the last assistant marker if the decode includes the prompt.
    for marker in ("assistant\n", "Assistant:\n", "<|im_start|>assistant\n"):
        if marker in text:
            text = text.split(marker)[-1].strip()
    if text.endswith("<|im_end|>"):
        text = text[: -len("<|im_end|>")].strip()
    return text


def load_model(model_id: str, adapter_path: str | None, dtype: str = "bf16"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }.get(dtype, torch.bfloat16)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def generate_one(
    model,
    tokenizer,
    query: str,
    tools: list[dict[str, Any]],
    max_new_tokens: int = 512,
) -> tuple[str, int]:
    import torch

    messages = build_messages(query, tools)
    try:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        # Older templates may not accept enable_thinking.
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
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
    text = extract_assistant_text(text)
    return text, int(gen_ids.numel())


def fmt_pct(x: float) -> str:
    if x != x:  # NaN
        return "n/a"
    return f"{100.0 * x:.1f}%"


def render_report(
    *,
    model_id: str,
    adapter_path: str | None,
    metrics: dict[str, Any],
    compute_md: str,
    preds_path: Path,
    test_path: Path,
    test_sha256: str | None,
) -> str:
    overall = metrics["overall"]
    slices = metrics.get("slices", {})
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# Benchmark Report — sublayer-orchestrator-4b",
        "",
        f"_Last updated: {now}_",
        "",
        "## Run configuration",
        "",
        f"- **model_id**: `{model_id}`",
        f"- **adapter_path**: `{adapter_path or '(none — base model)'}`",
        f"- **test_set**: `{test_path.as_posix()}`",
        f"- **test_frozen.sha256**: `{test_sha256 or 'n/a'}`",
        f"- **predictions**: `{preds_path.as_posix()}`",
        "- **generation**: `enable_thinking=False`, `max_new_tokens=512`, `do_sample=False`",
        "",
        "## Overall metrics",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| n | {overall.get('n', 0)} |",
        f"| parse_valid | {fmt_pct(overall.get('parse_valid', float('nan')))} |",
        f"| schema_valid | {fmt_pct(overall.get('schema_valid', float('nan')))} |",
        f"| tool_exact | {fmt_pct(overall.get('tool_exact', float('nan')))} |",
        f"| arg_exact | {fmt_pct(overall.get('arg_exact', float('nan')))} |",
        f"| refusal_acc | {fmt_pct(overall.get('refusal_acc', float('nan')))} |",
        f"| strict_task_pass | {fmt_pct(overall.get('strict_task_pass', float('nan')))} |",
        "",
        "## Slice breakdowns",
        "",
    ]
    for tag, sm in slices.items():
        lines.append(f"### `{tag}` (n={sm.get('n', 0)})")
        lines.append("")
        if sm.get("n", 0) == 0:
            lines.append("_No samples._")
            lines.append("")
            continue
        lines.append("| metric | value |")
        lines.append("| --- | --- |")
        for key in (
            "parse_valid",
            "schema_valid",
            "tool_exact",
            "arg_exact",
            "refusal_acc",
            "strict_task_pass",
        ):
            if key in sm:
                lines.append(f"| {key} | {fmt_pct(sm[key])} |")
        lines.append("")

    lines.extend(
        [
            "## Inference compute telemetry",
            "",
            compute_md,
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--test_path", default=str(ROOT / "data" / "test_frozen.jsonl"))
    parser.add_argument("--output_preds", default=str(ROOT / "outputs" / "base_preds.jsonl"))
    parser.add_argument("--report_path", default=str(ROOT / "docs" / "benchmark_report.md"))
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--limit", type=int, default=None, help="Optional sample cap for smoke tests.")
    args = parser.parse_args()

    test_path = Path(args.test_path)
    preds_path = Path(args.output_preds)
    report_path = Path(args.report_path)
    hash_path = test_path.with_suffix(test_path.suffix + ".sha256")
    if not hash_path.exists():
        # Conventional companion file name.
        hash_path = test_path.parent / "test_frozen.sha256"
    test_sha = hash_path.read_text(encoding="utf-8").strip() if hash_path.exists() else None

    rows = load_jsonl(test_path)
    if args.limit is not None:
        rows = rows[: args.limit]

    print(f"Loading model {args.model_id} ...")
    model, tokenizer = load_model(args.model_id, args.adapter_path, dtype=args.dtype)

    clog = ComputeLogger(phase="eval")
    clog.extra = {
        "model_id": args.model_id,
        "adapter_path": args.adapter_path,
        "max_new_tokens": args.max_new_tokens,
    }
    clog.start()

    graded: list[dict[str, Any]] = []
    tags_list: list[list[str]] = []
    preds_path.parent.mkdir(parents=True, exist_ok=True)

    with preds_path.open("w", encoding="utf-8") as out_f:
        for i, row in enumerate(rows):
            with clog.sample() as meta:
                pred_text, n_tok = generate_one(
                    model,
                    tokenizer,
                    row["query"],
                    row["tools"],
                    max_new_tokens=args.max_new_tokens,
                )
                meta["output_tokens"] = n_tok

            g = grade_sample(pred_text, row["target"])
            graded.append(g)
            tags_list.append(list(row.get("slice_tags") or []))

            rec = {
                "id": row.get("id", f"row_{i}"),
                "prediction_raw": pred_text,
                "prediction": g.get("parsed"),
                "target": row["target"],
                "slice_tags": row.get("slice_tags"),
                "metrics": {
                    k: g[k]
                    for k in (
                        "parse_valid",
                        "schema_valid",
                        "tool_exact",
                        "arg_exact",
                        "refusal_acc",
                        "strict_task_pass",
                    )
                },
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (i + 1) % 10 == 0 or (i + 1) == len(rows):
                print(f"  evaluated {i + 1}/{len(rows)}")

    clog.stop()
    compute_path = preds_path.with_suffix(".compute.json")
    compute_metrics = clog.save(compute_path)
    metrics = aggregate_metrics(graded, tags_list)

    report = render_report(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        metrics=metrics,
        compute_md=clog.as_markdown(),
        preds_path=preds_path.relative_to(ROOT) if preds_path.is_absolute() else preds_path,
        test_path=test_path.relative_to(ROOT) if test_path.is_absolute() else test_path,
        test_sha256=test_sha,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    metrics_path = preds_path.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps({"metrics": metrics, "compute": compute_metrics.to_dict()}, indent=2))
    print(f"Wrote predictions → {preds_path}")
    print(f"Wrote report → {report_path}")


if __name__ == "__main__":
    main()
