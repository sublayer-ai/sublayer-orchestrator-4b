#!/usr/bin/env python3
"""bf16 LoRA SFT for Qwen/Qwen3.5-4B on ROCm (sublayer-orchestrator-4b)."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from compute_logger import ComputeLogger  # noqa: E402
from prompt import build_chat_prompt, build_messages  # noqa: E402


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid config: {path}")
    return cfg


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            for key in ("query", "tools", "target"):
                if key not in obj:
                    raise ValueError(f"{path}:{line_no}: missing '{key}'")
            rows.append(obj)
    return rows


def render_prompt(tokenizer, query: str, tools: Any) -> str:
    """Match scripts/eval_benchmark.py prompt construction exactly."""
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


def tokenize_example(
    row: dict[str, Any],
    tokenizer,
    max_seq_length: int,
) -> dict[str, list[int]]:
    prompt = render_prompt(tokenizer, row["query"], row["tools"])
    target_text = json.dumps(row["target"], ensure_ascii=False, separators=(",", ":"))
    eos = tokenizer.eos_token or ""
    target_text = target_text + eos

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]

    input_ids = prompt_ids + target_ids
    if len(input_ids) > max_seq_length:
        input_ids = input_ids[:max_seq_length]

    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = [-100] * prompt_len + input_ids[prompt_len:]
    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = ROOT / path
    return path


def find_latest_checkpoint(output_dir: Path) -> str | None:
    """Return latest checkpoint-* directory under output_dir, if any."""
    ckpts: list[tuple[int, Path]] = []
    for path in output_dir.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        suffix = path.name.split("-")[-1]
        if suffix.isdigit():
            ckpts.append((int(suffix), path))
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return str(ckpts[-1][1])


def resolve_resume_checkpoint(value: str | None, output_dir: Path) -> str | bool | None:
    """Map CLI resume flag to Trainer.resume_from_checkpoint argument."""
    if value is None:
        return None
    if value.strip().lower() == "auto":
        latest = find_latest_checkpoint(output_dir)
        if latest is None:
            print(f"No checkpoint-* found under {output_dir}; starting fresh.")
            return None
        print(f"Auto-resume from {latest}")
        return latest
    path = Path(value)
    if not path.is_absolute():
        # Prefer path relative to CWD, then under output_dir.
        candidates = [path, output_dir / path, ROOT / path]
        for cand in candidates:
            if cand.exists():
                return str(cand.resolve())
        return str((ROOT / path).resolve())
    return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "lora_qwen35_4b.yaml"),
        help="Path to LoRA training YAML config",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Optional override to cap training steps (smoke tests / chunk runs)",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Optional override for training.output_dir",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        default=None,
        help='Checkpoint path, or "auto" to pick the latest checkpoint-* in output_dir',
    )
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    model_id = cfg.get("base_model", "Qwen/Qwen3.5-4B")
    lora_cfg = cfg.get("lora", {})
    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("training", {})

    train_path = resolve_path(data_cfg.get("train_path", "data/train.jsonl"))
    val_path = resolve_path(data_cfg.get("val_path", "data/val.jsonl"))
    max_seq_length = int(data_cfg.get("max_seq_length", 1536))
    output_dir = resolve_path(args.output_dir or train_cfg.get("output_dir", "outputs/lora_qwen35_4b"))
    output_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    seed = int(train_cfg.get("seed", 42))
    set_seed(seed)

    print(f"Loading tokenizer/model: {model_id} (bf16 LoRA)")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    if torch.cuda.is_available():
        model = model.to("cuda")

    model.config.use_cache = False
    if train_cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    target_modules = lora_cfg.get("target_modules", "all-linear")
    peft_config = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        task_type=str(lora_cfg.get("task_type", "CAUSAL_LM")),
        target_modules=target_modules,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    print(f"Loading train/val from {train_path} / {val_path}")
    train_rows = load_jsonl(train_path)
    val_rows = load_jsonl(val_path)
    train_tok = [tokenize_example(r, tokenizer, max_seq_length) for r in train_rows]
    val_tok = [tokenize_example(r, tokenizer, max_seq_length) for r in val_rows]
    train_ds = Dataset.from_list(train_tok)
    val_ds = Dataset.from_list(val_tok)

    # Drop large Python copies now that HF Datasets own the tensors/lists.
    del train_rows, val_rows, train_tok, val_tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    training_args_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": int(train_cfg.get("per_device_train_batch_size", 1)),
        "per_device_eval_batch_size": int(train_cfg.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": int(train_cfg.get("gradient_accumulation_steps", 16)),
        "learning_rate": float(train_cfg.get("learning_rate", 1e-4)),
        "num_train_epochs": float(train_cfg.get("epochs", 2)),
        # transformers v5 accepts warmup_steps (not warmup_ratio); reuse config value as requested.
        "warmup_steps": float(train_cfg.get("warmup_ratio", 0.03)),
        "weight_decay": float(train_cfg.get("weight_decay", 0.0)),
        "lr_scheduler_type": str(train_cfg.get("lr_scheduler_type", "cosine")),
        "logging_steps": int(train_cfg.get("logging_steps", 10)),
        "eval_strategy": str(train_cfg.get("eval_strategy", "epoch")),
        "save_strategy": str(train_cfg.get("save_strategy", "steps")),
        "save_steps": int(train_cfg.get("save_steps", 20)),
        "save_total_limit": int(train_cfg.get("save_total_limit", 3)),
        "bf16": bool(train_cfg.get("bf16", True)),
        "fp16": bool(train_cfg.get("fp16", False)),
        "gradient_checkpointing": bool(train_cfg.get("gradient_checkpointing", True)),
        "report_to": train_cfg.get("report_to", "none"),
        "seed": seed,
        "remove_unused_columns": False,
        "dataloader_pin_memory": False,
    }
    if args.max_steps is not None:
        training_args_kwargs["max_steps"] = int(args.max_steps)
        # Short chunk runs: skip eval, but keep step checkpoints for resume.
        if args.max_steps < 50:
            training_args_kwargs["eval_strategy"] = "no"

    allowed = set(inspect.signature(TrainingArguments.__init__).parameters)
    training_args_kwargs = {k: v for k, v in training_args_kwargs.items() if k in allowed}
    training_args = TrainingArguments(**training_args_kwargs)
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
        pad_to_multiple_of=8,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds if training_args_kwargs.get("eval_strategy") != "no" else None,
        data_collator=data_collator,
        processing_class=tokenizer,
    )

    resume_from_checkpoint = resolve_resume_checkpoint(args.resume_from_checkpoint, output_dir)

    clog = ComputeLogger(phase="train")
    clog.extra = {
        "model_id": model_id,
        "output_dir": str(output_dir),
        "max_seq_length": max_seq_length,
        "max_steps": args.max_steps,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "resume_from_checkpoint": resume_from_checkpoint,
    }
    clog.start()
    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    clog.stop()

    clog.n_samples = len(train_ds)
    tokens_seen = getattr(trainer.state, "num_input_tokens_seen", None)
    if tokens_seen is None:
        # Fallback: approximate tokens from trainer step/batch settings.
        steps = trainer.state.global_step or 1
        eff_batch = (
            training_args.per_device_train_batch_size
            * training_args.gradient_accumulation_steps
            * max(1, getattr(training_args, "world_size", 1))
        )
        tokens_seen = int(steps * eff_batch * max_seq_length)
    clog.total_output_tokens = int(tokens_seen)

    compute_path = output_dir / "train_compute.json"
    metrics = clog.save(compute_path)
    (output_dir / "train_result.json").write_text(
        json.dumps(
            {
                "train_metrics": dict(train_result.metrics),
                "compute": metrics.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved LoRA adapter + tokenizer -> {output_dir}")
    print(f"Compute telemetry -> {compute_path}")
    print(clog.as_markdown())

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
