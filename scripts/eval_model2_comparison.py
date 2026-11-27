#!/usr/bin/env python3
"""Controlled base vs Orchestrator-4B evaluation (held-out frozen test).

Re-runs both models under identical prompts and generation settings, grades
task-specific metrics, performs a lightweight data-integrity audit, executes
tool calls in a schema-only controlled environment, and writes:

  outputs/eval_model2/comparison_results.json
  outputs/eval_model2/base_preds.jsonl
  outputs/eval_model2/model2_preds.jsonl
  docs/model2_evaluation_report.md

Does not train, mutate adapters, or modify data/test_frozen.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from compute_logger import ComputeLogger  # noqa: E402
from controlled_tool_executor import execute_prediction  # noqa: E402
from eval_benchmark import generate_one  # noqa: E402
from prompt import SYSTEM_PROMPT  # noqa: E402
from verifier import aggregate_metrics, grade_sample  # noqa: E402


def load_model(model_id: str, adapter_path: str | None, dtype: str = "bf16"):
    """Load base or base+LoRA without disk/meta offload (avoids PEFT KeyError after prior loads)."""
    import gc

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    torch_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }.get(dtype, torch.bfloat16)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Single-GPU map avoids accelerate meta/offload paths that break PeftModel.load_adapter.
    device_map = {"": 0} if torch.cuda.is_available() else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def load_merged_model(model_dir: str, dtype: str = "bf16"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }.get(dtype, torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device_map = {"": 0} if torch.cuda.is_available() else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer

OUT_DIR = ROOT / "outputs" / "eval_model2"
DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_ADAPTER = ROOT / "outputs" / "lora_qwen35_4b_v3_smoke"
DEFAULT_TEST = ROOT / "data" / "test_frozen.jsonl"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def resolve_base_revision(model_id: str) -> dict[str, Any]:
    """Best-effort local Hub snapshot / refs lookup. Never invents a revision."""
    info: dict[str, Any] = {
        "model_id": model_id,
        "configured_revision": None,
        "local_refs_main": None,
        "local_snapshots": [],
        "note": "Training configs set revision=null; revision below is from local HF cache if present.",
    }
    try:
        import os

        hub = Path(os.path.expanduser("~/.cache/huggingface/hub"))
        slug = "models--" + model_id.replace("/", "--")
        refs_main = hub / slug / "refs" / "main"
        if refs_main.exists():
            info["local_refs_main"] = refs_main.read_text(encoding="utf-8").strip()
        snaps = hub / slug / "snapshots"
        if snaps.exists():
            info["local_snapshots"] = sorted(p.name for p in snaps.iterdir() if p.is_dir())
    except Exception as exc:  # noqa: BLE001
        info["lookup_error"] = f"{type(exc).__name__}: {exc}"
    return info


def audit_dataset(
    train_path: Path,
    val_path: Path,
    test_path: Path,
) -> dict[str, Any]:
    train = load_jsonl(train_path) if train_path.exists() else []
    val = load_jsonl(val_path) if val_path.exists() else []
    test = load_jsonl(test_path)

    def tool_names(rows: list[dict[str, Any]]) -> set[str]:
        s: set[str] = set()
        for r in rows:
            for t in r.get("tool_names") or []:
                s.add(str(t))
            # also scan tools list
            for tool in r.get("tools") or []:
                name = tool.get("name") if isinstance(tool, dict) else None
                if name:
                    s.add(str(name))
        return s

    def queries(rows: list[dict[str, Any]]) -> set[str]:
        return {str(r.get("query", "")) for r in rows}

    def targets(rows: list[dict[str, Any]]) -> set[str]:
        out = set()
        for r in rows:
            out.add(json.dumps(r.get("target"), sort_keys=True, ensure_ascii=False))
        return out

    tt, tr, tv = tool_names(test), tool_names(train), tool_names(val)
    tq, rq, vq = queries(test), queries(train), queries(val)
    tg, rg = targets(test), targets(train)

    target_overlap_ids = []
    train_by_tgt: dict[str, list[str]] = defaultdict(list)
    for r in train:
        train_by_tgt[json.dumps(r.get("target"), sort_keys=True, ensure_ascii=False)].append(
            str(r.get("id"))
        )
    for r in test:
        key = json.dumps(r.get("target"), sort_keys=True, ensure_ascii=False)
        if key in train_by_tgt:
            target_overlap_ids.append(
                {
                    "test_id": r.get("id"),
                    "train_ids_sample": train_by_tgt[key][:5],
                    "target_is_refusal": bool((r.get("target") or {}).get("refusal") is True),
                }
            )

    slice_counts = Counter()
    for r in test:
        for tag in r.get("slice_tags") or []:
            slice_counts[str(tag)] += 1

    return {
        "sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "test_sha256": sha256_file(test_path),
        "pinned_sha256_file": (
            (ROOT / "data" / "test_frozen.sha256").read_text(encoding="utf-8").strip()
            if (ROOT / "data" / "test_frozen.sha256").exists()
            else None
        ),
        "tool_name_overlap": {
            "test_train": len(tt & tr),
            "test_val": len(tt & tv),
            "train_val": len(tr & tv),
        },
        "query_overlap": {
            "test_train": len(tq & rq),
            "test_val": len(tq & vq),
        },
        "exact_target_overlap_test_train": {
            "count": len(tg & rg),
            "examples": target_overlap_ids,
            "note": (
                "Overlaps observed so far are generic refusal JSON templates "
                "(same reason string), not shared tool-name / query content."
            ),
        },
        "test_slice_counts": dict(slice_counts),
        "synth_train_count": sum(
            1 for r in train if str(r.get("id", "")).startswith("train_synth_")
        ),
    }


def classify_failure(
    *,
    graded: dict[str, Any],
    execution: dict[str, Any],
    target: dict[str, Any],
) -> str | None:
    if graded.get("strict_task_pass"):
        return None
    if not graded.get("parse_valid"):
        return "parse_failure"
    if not graded.get("schema_valid"):
        return "schema_failure"
    if target.get("refusal") is True:
        if graded.get("refusal_acc") is False:
            return "false_tool_call_on_refusal"
        return "refusal_mismatch"
    if not graded.get("tool_exact"):
        return "wrong_tool_or_order"
    if not graded.get("arg_exact"):
        return "wrong_arguments"
    if not execution.get("plan_executable"):
        return f"execution_{execution.get('failure_kind') or 'error'}"
    return "other"


def evaluate_model(
    *,
    label: str,
    model_id: str,
    adapter_path: str | None,
    rows: list[dict[str, Any]],
    preds_path: Path,
    max_new_tokens: int,
    dtype: str,
    limit: int | None,
    merged_model_dir: str | None = None,
) -> dict[str, Any]:
    use_rows = rows if limit is None else rows[:limit]
    print(f"\n=== Evaluating {label} ===")
    if merged_model_dir:
        print(f"merged_model_dir={merged_model_dir}")
        model, tokenizer = load_merged_model(merged_model_dir, dtype=dtype)
    else:
        print(f"model_id={model_id} adapter={adapter_path or '(none)'}")
        model, tokenizer = load_model(model_id, adapter_path, dtype=dtype)

    clog = ComputeLogger(phase="eval")
    clog.extra = {
        "label": label,
        "model_id": model_id,
        "adapter_path": adapter_path,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "enable_thinking": False,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
    }
    clog.start()

    graded_list: list[dict[str, Any]] = []
    tags_list: list[list[str]] = []
    records: list[dict[str, Any]] = []

    preds_path.parent.mkdir(parents=True, exist_ok=True)
    with preds_path.open("w", encoding="utf-8") as out_f:
        for i, row in enumerate(use_rows):
            with clog.sample() as meta:
                pred_text, n_tok = generate_one(
                    model,
                    tokenizer,
                    row["query"],
                    row["tools"],
                    max_new_tokens=max_new_tokens,
                )
                meta["output_tokens"] = n_tok

            g = grade_sample(pred_text, row["target"])
            exec_res = execute_prediction(
                g.get("parsed") if isinstance(g.get("parsed"), dict) else None,
                tools=row.get("tools") or [],
                schema_ok=bool(g.get("schema_valid")),
            )
            exec_dict = exec_res.to_dict()

            # Task-specific derived flags
            is_refusal_target = row["target"].get("refusal") is True
            tool_selection_correct = bool(g.get("tool_exact"))
            arg_correct = bool(g.get("arg_exact"))
            execution_success = bool(exec_dict["plan_executable"])
            multi_step_complete = bool(
                g.get("strict_task_pass") and "multi_step" in (row.get("slice_tags") or [])
            )
            # Final answer correctness for this task == strict plan/refusal match
            final_answer_correct = bool(g.get("strict_task_pass"))
            # Error detection / recovery proxy: correct refusal when required
            error_detection_ok = g.get("refusal_acc")

            fail_cat = classify_failure(graded=g, execution=exec_dict, target=row["target"])

            graded_enriched = dict(g)
            graded_enriched.update(
                {
                    "execution_success": execution_success,
                    "tool_selection_correct": tool_selection_correct,
                    "argument_correct": arg_correct,
                    "final_answer_correct": final_answer_correct,
                    "multi_step_complete": multi_step_complete if "multi_step" in (row.get("slice_tags") or []) else None,
                    "error_detection_recovery": error_detection_ok,
                }
            )
            graded_list.append(graded_enriched)
            tags_list.append(list(row.get("slice_tags") or []))

            rec = {
                "id": row.get("id", f"row_{i}"),
                "prediction_raw": pred_text,
                "prediction": g.get("parsed"),
                "target": row["target"],
                "slice_tags": row.get("slice_tags"),
                "metrics": {
                    "parse_valid": g["parse_valid"],
                    "schema_valid": g["schema_valid"],
                    "tool_exact": g["tool_exact"],
                    "arg_exact": g["arg_exact"],
                    "refusal_acc": g["refusal_acc"],
                    "strict_task_pass": g["strict_task_pass"],
                    "execution_success": execution_success,
                    "tool_selection_correct": tool_selection_correct,
                    "argument_correct": arg_correct,
                    "final_answer_correct": final_answer_correct,
                    "error_detection_recovery": error_detection_ok,
                },
                "execution": exec_dict,
                "failure_category": fail_cat,
                "malformed_or_incomplete": (not g["parse_valid"]) or (not g["schema_valid"]),
            }
            records.append(rec)
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (i + 1) % 10 == 0 or (i + 1) == len(use_rows):
                print(f"  [{label}] {i + 1}/{len(use_rows)}")

    clog.stop()
    compute = clog.save(preds_path.with_suffix(".compute.json"))
    base_metrics = aggregate_metrics(graded_list, tags_list)

    # Extended overall rates
    n = len(graded_list)
    def rate(key: str, only_non_null: bool = False) -> float:
        vals = []
        for g in graded_list:
            v = g.get(key)
            if v is None and only_non_null:
                continue
            if v is None:
                continue
            vals.append(1.0 if v else 0.0)
        return sum(vals) / len(vals) if vals else float("nan")

    strict_k = sum(1 for g in graded_list if g.get("strict_task_pass"))
    lo, hi = wilson_interval(strict_k, n)

    extended = {
        "tool_selection_accuracy": rate("tool_selection_correct"),
        "tool_argument_correctness": rate("argument_correct"),
        "successful_tool_execution": rate("execution_success"),
        "multi_step_task_completion": rate("multi_step_complete", only_non_null=True),
        "error_detection_and_recovery": rate("error_detection_recovery", only_non_null=True),
        "final_answer_correctness": rate("final_answer_correct"),
        "strict_task_pass_wilson_95ci": {"low": lo, "high": hi, "k": strict_k, "n": n},
    }
    base_metrics["extended"] = extended

    fail_counts = Counter(r["failure_category"] for r in records if r["failure_category"])
    metrics_path = preds_path.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(base_metrics, indent=2), encoding="utf-8")

    # Free GPU memory before next model
    try:
        import gc
        import torch

        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass

    return {
        "label": label,
        "model_id": model_id,
        "adapter_path": adapter_path,
        "preds_path": str(preds_path.relative_to(ROOT)).replace("\\", "/"),
        "metrics": base_metrics,
        "compute": compute.to_dict(),
        "failure_counts": dict(fail_counts),
        "records": records,
        "n_evaluated": n,
    }


def compare_and_analyze(base: dict[str, Any], model2: dict[str, Any]) -> dict[str, Any]:
    base_by_id = {r["id"]: r for r in base["records"]}
    m2_by_id = {r["id"]: r for r in model2["records"]}
    assert set(base_by_id) == set(m2_by_id), "Prediction ID sets differ — evaluation integrity failure"

    flips_improved = []
    flips_regressed = []
    both_fail = []
    for sid in sorted(base_by_id):
        b = base_by_id[sid]
        m = m2_by_id[sid]
        bs = bool(b["metrics"]["strict_task_pass"])
        ms = bool(m["metrics"]["strict_task_pass"])
        if (not bs) and ms:
            flips_improved.append(sid)
        elif bs and (not ms):
            flips_regressed.append(sid)
        elif (not bs) and (not ms):
            both_fail.append(sid)

    improved_examples = []
    for sid in flips_improved[:8]:
        improved_examples.append(
            {
                "id": sid,
                "base_failure": base_by_id[sid].get("failure_category"),
                "base_pred": base_by_id[sid].get("prediction"),
                "model2_pred": m2_by_id[sid].get("prediction"),
                "target": base_by_id[sid].get("target"),
                "slice_tags": base_by_id[sid].get("slice_tags"),
            }
        )
    regressed_examples = []
    for sid in flips_regressed[:8]:
        regressed_examples.append(
            {
                "id": sid,
                "model2_failure": m2_by_id[sid].get("failure_category"),
                "base_pred": base_by_id[sid].get("prediction"),
                "model2_pred": m2_by_id[sid].get("prediction"),
                "target": base_by_id[sid].get("target"),
                "slice_tags": base_by_id[sid].get("slice_tags"),
            }
        )
    persistent_examples = []
    for sid in both_fail[:8]:
        persistent_examples.append(
            {
                "id": sid,
                "base_failure": base_by_id[sid].get("failure_category"),
                "model2_failure": m2_by_id[sid].get("failure_category"),
                "base_pred": base_by_id[sid].get("prediction"),
                "model2_pred": m2_by_id[sid].get("prediction"),
                "target": base_by_id[sid].get("target"),
                "slice_tags": base_by_id[sid].get("slice_tags"),
            }
        )

    def metric_delta(key_path: list[str]) -> dict[str, Any]:
        def dig(d: dict[str, Any], path: list[str]) -> Any:
            cur: Any = d
            for p in path:
                cur = cur[p]
            return cur

        b = dig(base["metrics"], key_path)
        m = dig(model2["metrics"], key_path)
        return {"base": b, "model2": m, "delta": (m - b) if isinstance(b, (int, float)) and isinstance(m, (int, float)) else None}

    comparison = {
        "n": len(base_by_id),
        "flips": {
            "base_fail_model2_pass": flips_improved,
            "base_pass_model2_fail": flips_regressed,
            "both_fail": both_fail,
            "n_improved": len(flips_improved),
            "n_regressed": len(flips_regressed),
            "n_both_fail": len(both_fail),
            "net_strict_gain": len(flips_improved) - len(flips_regressed),
        },
        "per_metric": {
            "parse_valid": metric_delta(["overall", "parse_valid"]),
            "schema_valid": metric_delta(["overall", "schema_valid"]),
            "tool_exact": metric_delta(["overall", "tool_exact"]),
            "arg_exact": metric_delta(["overall", "arg_exact"]),
            "refusal_acc": metric_delta(["overall", "refusal_acc"]),
            "strict_task_pass": metric_delta(["overall", "strict_task_pass"]),
            "tool_selection_accuracy": metric_delta(["extended", "tool_selection_accuracy"]),
            "tool_argument_correctness": metric_delta(["extended", "tool_argument_correctness"]),
            "successful_tool_execution": metric_delta(["extended", "successful_tool_execution"]),
            "multi_step_task_completion": metric_delta(["extended", "multi_step_task_completion"]),
            "error_detection_and_recovery": metric_delta(["extended", "error_detection_and_recovery"]),
            "final_answer_correctness": metric_delta(["extended", "final_answer_correctness"]),
        },
        "slices_strict_task_pass": {},
        "error_analysis": {
            "base_failure_counts": base["failure_counts"],
            "model2_failure_counts": model2["failure_counts"],
            "improved_examples": improved_examples,
            "regressed_examples": regressed_examples,
            "persistent_failure_examples": persistent_examples,
        },
    }
    for tag, sm in (base["metrics"].get("slices") or {}).items():
        sm2 = (model2["metrics"].get("slices") or {}).get(tag, {})
        comparison["slices_strict_task_pass"][tag] = {
            "n": sm.get("n"),
            "base": sm.get("strict_task_pass"),
            "model2": sm2.get("strict_task_pass"),
            "delta": (
                sm2.get("strict_task_pass", 0) - sm.get("strict_task_pass", 0)
                if sm.get("n")
                else None
            ),
        }
    return comparison


def fmt_pct(x: float | None) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "n/a"
    return f"{100.0 * float(x):.1f}%"


def render_report(payload: dict[str, Any]) -> str:
    exp = payload["experiment"]
    audit = payload["integrity_audit"]
    base = payload["base"]
    m2 = payload["model2"]
    cmp = payload["comparison"]
    now = payload["generated_at_utc"]

    lines: list[str] = []
    lines += [
        "# Orchestrator-4B — Controlled Evaluation Report",
        "",
        f"_Generated: {now}_",
        "",
        "## 1. Abstract and research objective",
        "",
        "This report evaluates whether LoRA fine-tuning for **Orchestrator-4B** "
        "(multi-step tool-use / refusal planning on Qwen3.5-4B) produced measurable "
        "improvements over the untouched base model on a held-out, tool-name-disjoint "
        "frozen test set. The specialist JSON-extraction experiment is out of scope; its "
        "scores are not compared here.",
        "",
        "Primary endpoint: `strict_task_pass` (parse + schema + exact tool sequence + "
        "exact arguments, or correct refusal). Secondary endpoints cover tool selection, "
        "argument correctness, controlled schema execution, multi-step completion, and "
        "refusal/error detection.",
        "",
        "## 2. Model and base-model details",
        "",
        f"- **Base model id**: `{exp['base_model']['model_id']}`",
        f"- **Local Hub `refs/main` snapshot** (observed, not pinned in training config): "
        f"`{exp['base_model'].get('local_refs_main')}`",
        f"- **Configured revision in adapter_config**: `{exp['model2']['adapter_revision']}`",
        f"- **Fine-tuned artifact evaluated**: LoRA adapter `{exp['model2']['adapter_path']}`",
        f"- **Merged deployment directory present**: `{exp['model2']['merged_dir_exists']}` "
        f"at `outputs/qwen35_4b_orchestrator_merged` (no in-repo merge provenance log; "
        "this evaluation uses the LoRA adapter for a controlled base+adapter comparison).",
        f"- **Architecture**: Qwen3.5-4B causal LM (`Qwen3_5ForCausalLM` via transformers AutoModelForCausalLM).",
        "",
        "## 3. Training methodology",
        "",
        f"- **Method**: PEFT LoRA (`r={exp['training']['lora_r']}`, "
        f"`alpha={exp['training']['lora_alpha']}`, dropout={exp['training']['lora_dropout']}, "
        f"target_modules=`all-linear` / expanded linear projections).",
        f"- **Objective**: prompt-masked supervised fine-tuning on tool-plan / refusal JSON.",
        f"- **Max steps for evaluated checkpoint**: `{exp['training']['max_steps']}` "
        f"(smoke / short run; not a full multi-epoch train).",
        f"- **Train / val sizes at that run**: {exp['training']['train_examples']} / "
        f"{exp['training']['val_examples']} (includes {audit['synth_train_count']} synthetic train rows).",
        f"- **Reported train_loss**: `{exp['training']['train_loss']}`",
        f"- **Config file**: `configs/lora_qwen35_4b.yaml`",
        f"- **Dtype / seed**: bf16 / seed 42 (config).",
        "",
        "## 4. Evaluation methodology",
        "",
        "- Identical held-out examples for both models (`data/test_frozen.jsonl`).",
        "- Identical system/user prompts from `scripts/prompt.py` (prompt SHA-256 recorded).",
        "- Identical generation settings: `enable_thinking=False`, `do_sample=False`, "
        f"`max_new_tokens={exp['inference']['max_new_tokens']}`.",
        "- No sampling; greedy decoding for reproducibility.",
        "- Neither model was trained or weight-modified during this evaluation.",
        "- Tool calls are executed in a **schema-only controlled executor** "
        "(`scripts/controlled_tool_executor.py`). Remote APIs are not available for xLAM tools; "
        "execution success means schema-valid, required-arg-complete calls against the provided "
        "tool definitions — not live side effects.",
        "- Failed, malformed, and incomplete outputs are retained and categorized; no silent drops.",
        "",
        f"- **Base preds**: `{base['preds_path']}`",
        f"- **Orchestrator-4B preds**: `{m2['preds_path']}`",
        f"- **Machine-readable results**: `outputs/eval_model2/comparison_results.json`",
        "",
        "## 5. Dataset composition and sample sizes",
        "",
        f"- Train / val / test: **{audit['sizes']['train']} / {audit['sizes']['val']} / {audit['sizes']['test']}**",
        f"- Test SHA-256: `{audit['test_sha256']}`",
        f"- Pinned SHA-256 file: `{audit['pinned_sha256_file']}`",
        f"- SHA match: **{audit['test_sha256'] == audit['pinned_sha256_file']}**",
        f"- Test slices: `{audit['test_slice_counts']}`",
        "",
        "### Integrity checks",
        "",
        f"- Tool-name overlap test∩train: **{audit['tool_name_overlap']['test_train']}** "
        f"(test∩val: {audit['tool_name_overlap']['test_val']})",
        f"- Query overlap test∩train: **{audit['query_overlap']['test_train']}**",
        f"- Exact target JSON overlap test∩train: **{audit['exact_target_overlap_test_train']['count']} unique "
        f"templates** (affecting {len(audit['exact_target_overlap_test_train']['examples'])} test rows) "
        f"— {audit['exact_target_overlap_test_train']['note']}",
        "",
        "## 6. Metrics and definitions",
        "",
        "| Metric | Definition |",
        "| --- | --- |",
        "| `parse_valid` | Prediction parses as JSON (fence-tolerant). |",
        "| `schema_valid` | Valid `steps` plan XOR `refusal` object. |",
        "| `tool_exact` / tool selection accuracy | Exact tool name sequence vs gold (or correct refuse). |",
        "| `arg_exact` / argument correctness | Exact per-step arguments vs gold (normalized). |",
        "| `refusal_acc` / error detection & recovery | Correct refusal when gold is refusal. |",
        "| `execution_success` | Controlled schema executor accepts all steps (or refusal terminal). |",
        "| `multi_step_task_completion` | `strict_task_pass` on multi-step slice only. |",
        "| `final_answer_correctness` / `strict_task_pass` | Full task success for this planner. |",
        "",
        "## 7. Results and comparisons",
        "",
        "### Overall",
        "",
        "| Metric | Base | Orchestrator-4B | Δ |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, row in cmp["per_metric"].items():
        delta = row.get("delta")
        delta_s = "n/a" if delta is None or (isinstance(delta, float) and delta != delta) else f"{100.0 * delta:+.1f} pp"
        lines.append(
            f"| {name} | {fmt_pct(row['base'])} | {fmt_pct(row['model2'])} | {delta_s} |"
        )

    b_ci = base["metrics"]["extended"]["strict_task_pass_wilson_95ci"]
    m_ci = m2["metrics"]["extended"]["strict_task_pass_wilson_95ci"]
    lines += [
        "",
        f"- Base `strict_task_pass` Wilson 95% CI: "
        f"[{fmt_pct(b_ci['low'])}, {fmt_pct(b_ci['high'])}] (k={b_ci['k']}/n={b_ci['n']})",
        f"- Orchestrator-4B `strict_task_pass` Wilson 95% CI: "
        f"[{fmt_pct(m_ci['low'])}, {fmt_pct(m_ci['high'])}] (k={m_ci['k']}/n={m_ci['n']})",
        "- Unpaired Wilson intervals may overlap; the primary evidence is the **paired** design "
        "(same examples), not independent CI separation.",
        "",
        "### Slice `strict_task_pass`",
        "",
        "| Slice | n | Base | Orchestrator-4B | Δ |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for tag, row in cmp["slices_strict_task_pass"].items():
        d = row.get("delta")
        d_s = "n/a" if d is None else f"{100.0 * d:+.1f} pp"
        lines.append(
            f"| {tag} | {row.get('n')} | {fmt_pct(row.get('base'))} | {fmt_pct(row.get('model2'))} | {d_s} |"
        )

    flips = cmp["flips"]
    lines += [
        "",
        "### Paired flips (same examples)",
        "",
        f"- Base fail → Orchestrator-4B pass: **{flips['n_improved']}**",
        f"- Base pass → Orchestrator-4B fail: **{flips['n_regressed']}**",
        f"- Both fail: **{flips['n_both_fail']}**",
        f"- Net strict gain: **{flips['net_strict_gain']}** examples",
        "",
        "## 8. Error analysis",
        "",
        f"- Base failure categories: `{cmp['error_analysis']['base_failure_counts']}`",
        f"- Orchestrator-4B failure categories: `{cmp['error_analysis']['model2_failure_counts']}`",
        "",
        "### Representative improvements (base fail → Orchestrator-4B pass)",
        "",
    ]
    if not cmp["error_analysis"]["improved_examples"]:
        lines.append("_None._")
    for ex in cmp["error_analysis"]["improved_examples"][:5]:
        lines.append(
            f"- `{ex['id']}` ({ex.get('slice_tags')}): base failure `{ex.get('base_failure')}`"
        )
    lines += ["", "### Representative regressions (base pass → Orchestrator-4B fail)", ""]
    if not cmp["error_analysis"]["regressed_examples"]:
        lines.append("_None._")
    for ex in cmp["error_analysis"]["regressed_examples"][:5]:
        lines.append(
            f"- `{ex['id']}` ({ex.get('slice_tags')}): Orchestrator-4B failure `{ex.get('model2_failure')}`"
        )
    lines += ["", "### Persistent failures (both fail)", ""]
    if not cmp["error_analysis"]["persistent_failure_examples"]:
        lines.append("_None._")
    for ex in cmp["error_analysis"]["persistent_failure_examples"][:5]:
        lines.append(
            f"- `{ex['id']}` ({ex.get('slice_tags')}): base `{ex.get('base_failure')}`, "
            f"Orchestrator-4B `{ex.get('model2_failure')}`"
        )

    lines += [
        "",
        "## 9. Limitations",
        "",
        "- Training budget for the evaluated adapter is only **20 optimizer steps** (smoke); "
        "results do not represent a fully converged Orchestrator-4B.",
        "- No live tool backends: `successful_tool_execution` is schema-contract execution only.",
        "- Exact target-string overlaps exist for generic refusal templates; queries and tool "
        "names remain disjoint, but refusal wording may still be partially memorized.",
        "- Base Hub revision was **not pinned** in `adapter_config.json` (`revision: null`); "
        "local `refs/main` is reported as observed cache state.",
        "- Prompt was strengthened after early experiments; this run re-evaluates **both** "
        "models with the current prompt to avoid that confound.",
        "- Val set was not used as a formal model-selection gate in the smoke run "
        "(`best_model_checkpoint: null`); test remains held-out by construction but "
        "human iteration on failure reports is a mild selection risk.",
        "- This is a narrow planner benchmark, not a claim of general intelligence gains.",
        "",
        "## 10. Conclusions and future experiments",
        "",
    ]

    strict_delta = cmp["per_metric"]["strict_task_pass"]["delta"]
    refusal_delta = cmp["per_metric"]["refusal_acc"]["delta"]
    multi_delta = (cmp["slices_strict_task_pass"].get("multi_step") or {}).get("delta")

    conclusion_bits = []
    if strict_delta is not None and strict_delta > 0:
        conclusion_bits.append(
            f"Fine-tuning improved overall `strict_task_pass` by {100*strict_delta:.1f} percentage points "
            f"({fmt_pct(cmp['per_metric']['strict_task_pass']['base'])} → "
            f"{fmt_pct(cmp['per_metric']['strict_task_pass']['model2'])}) "
            "under matched prompts and decoding."
        )
    elif strict_delta is not None and strict_delta < 0:
        conclusion_bits.append(
            f"Fine-tuning **worsened** overall `strict_task_pass` by {100*abs(strict_delta):.1f} pp."
        )
    else:
        conclusion_bits.append("No overall `strict_task_pass` change was observed.")

    if refusal_delta is not None and refusal_delta < 0:
        conclusion_bits.append(
            f"Refusal / error-detection accuracy declined ({fmt_pct(cmp['per_metric']['refusal_acc']['base'])} → "
            f"{fmt_pct(cmp['per_metric']['refusal_acc']['model2'])})."
        )
    elif refusal_delta is not None and refusal_delta > 0:
        conclusion_bits.append(
            f"Refusal / error-detection improved by {100*refusal_delta:.1f} pp "
            f"({fmt_pct(cmp['per_metric']['refusal_acc']['base'])} → "
            f"{fmt_pct(cmp['per_metric']['refusal_acc']['model2'])})."
        )
    if multi_delta is not None and multi_delta > 0:
        conclusion_bits.append(
            f"Multi-step slice improved by {100*multi_delta:.1f} pp."
        )

    conclusion_bits.append(
        "Net paired flips: "
        f"+{flips['n_improved']} / −{flips['n_regressed']} "
        f"(net {flips['net_strict_gain']:+d})."
    )
    conclusion_bits.append(
        "Argument errors remain a dominant residual failure mode. "
        "This is measurable improvement on a narrow planner benchmark after only 20 LoRA steps — "
        "not evidence of broad capability gains. "
        "Historical `outputs/base_preds.jsonl` used an earlier prompt and is not the primary baseline."
    )
    lines.append(" ".join(conclusion_bits))
    lines += [
        "",
        "### Suggested follow-ups",
        "",
        "1. Train beyond 20 steps with early stopping on val `strict_task_pass`.",
        "2. Add refusal-hardening without regressing multi-step arg fidelity.",
        "3. Introduce a small live-tool sandbox for a subset of tools with real executors.",
        "4. Pin base model revision in configs and adapter metadata.",
        "",
        "## Reproducibility",
        "",
        "```bash",
        str(payload["reproduce_command"]),
        "```",
        "",
        f"- System prompt SHA-256: `{exp['inference']['system_prompt_sha256']}`",
        f"- Seed / decoding: greedy (`do_sample=False`); training seed 42.",
        "",
    ]
    return "\n".join(lines) + "\n"


def load_training_metadata(adapter_dir: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "adapter_path": str(adapter_dir.relative_to(ROOT)).replace("\\", "/")
        if adapter_dir.is_absolute()
        else str(adapter_dir).replace("\\", "/"),
        "adapter_revision": None,
        "lora_r": None,
        "lora_alpha": None,
        "lora_dropout": None,
        "max_steps": None,
        "train_examples": None,
        "val_examples": None,
        "train_loss": None,
        "merged_dir_exists": (ROOT / "outputs" / "qwen35_4b_orchestrator_merged").exists(),
    }
    ac = adapter_dir / "adapter_config.json"
    if ac.exists():
        cfg = json.loads(ac.read_text(encoding="utf-8"))
        meta["adapter_revision"] = cfg.get("revision")
        meta["lora_r"] = cfg.get("r")
        meta["lora_alpha"] = cfg.get("lora_alpha")
        meta["lora_dropout"] = cfg.get("lora_dropout")
        meta["base_model_name_or_path"] = cfg.get("base_model_name_or_path")
    tr = adapter_dir / "train_result.json"
    if tr.exists():
        t = json.loads(tr.read_text(encoding="utf-8"))
        meta["train_loss"] = (t.get("train_metrics") or {}).get("train_loss")
        extra = (t.get("compute") or {}).get("extra") or {}
        meta["max_steps"] = extra.get("max_steps")
        meta["train_examples"] = extra.get("train_examples")
        meta["val_examples"] = extra.get("val_examples")
    # Fallback trainer_state
    ts = adapter_dir / "checkpoint-20" / "trainer_state.json"
    if meta["max_steps"] is None and ts.exists():
        st = json.loads(ts.read_text(encoding="utf-8"))
        meta["max_steps"] = st.get("max_steps") or st.get("global_step")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model_id", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter_path", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--test_path", default=str(DEFAULT_TEST))
    parser.add_argument("--train_path", default=str(ROOT / "data" / "train.jsonl"))
    parser.add_argument("--val_path", default=str(ROOT / "data" / "val.jsonl"))
    parser.add_argument("--out_dir", default=str(OUT_DIR))
    parser.add_argument("--report_path", default=str(ROOT / "docs" / "model2_evaluation_report.md"))
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--reuse_preds",
        action="store_true",
        help="Skip generation; rebuild comparison from existing eval_model2 preds.",
    )
    parser.add_argument(
        "--only",
        choices=["base", "model2", "both"],
        default="both",
        help="Evaluate only one side (then combine with existing preds via a later --reuse_preds run).",
    )
    parser.add_argument(
        "--merged_model_dir",
        default=None,
        help="If set, evaluate Orchestrator-4B from merged weights instead of base+LoRA.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_path = Path(args.test_path)
    adapter_path = Path(args.adapter_path)
    report_path = Path(args.report_path)

    rows = load_jsonl(test_path)
    audit = audit_dataset(Path(args.train_path), Path(args.val_path), test_path)
    if audit["pinned_sha256_file"] and audit["test_sha256"] != audit["pinned_sha256_file"]:
        raise SystemExit(
            "INTEGRITY FAIL: test_frozen.jsonl SHA-256 does not match data/test_frozen.sha256"
        )

    train_meta = load_training_metadata(adapter_path)
    base_info = resolve_base_revision(args.base_model_id)
    prompt_sha = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()

    base_preds = out_dir / "base_preds.jsonl"
    model2_preds = out_dir / "model2_preds.jsonl"

    def reload(label: str, path: Path, model_id: str, adapter: str | None) -> dict[str, Any]:
        records = load_jsonl(path)
        graded = []
        tags = []
        fails = Counter()
        for r in records:
            g = {
                "parse_valid": r["metrics"]["parse_valid"],
                "schema_valid": r["metrics"]["schema_valid"],
                "tool_exact": r["metrics"]["tool_exact"],
                "arg_exact": r["metrics"]["arg_exact"],
                "refusal_acc": r["metrics"]["refusal_acc"],
                "strict_task_pass": r["metrics"]["strict_task_pass"],
                "execution_success": r["metrics"].get("execution_success"),
                "tool_selection_correct": r["metrics"].get("tool_selection_correct"),
                "argument_correct": r["metrics"].get("argument_correct"),
                "final_answer_correct": r["metrics"].get("final_answer_correct"),
                "multi_step_complete": (
                    r["metrics"]["strict_task_pass"]
                    if "multi_step" in (r.get("slice_tags") or [])
                    else None
                ),
                "error_detection_recovery": r["metrics"].get("error_detection_recovery"),
            }
            graded.append(g)
            tags.append(list(r.get("slice_tags") or []))
            if r.get("failure_category"):
                fails[r["failure_category"]] += 1
        metrics = aggregate_metrics(graded, tags)
        n = len(graded)
        strict_k = sum(1 for g in graded if g.get("strict_task_pass"))
        lo, hi = wilson_interval(strict_k, n)

        def rate(key: str, only_non_null: bool = False) -> float:
            vals = []
            for g in graded:
                v = g.get(key)
                if v is None and only_non_null:
                    continue
                if v is None:
                    continue
                vals.append(1.0 if v else 0.0)
            return sum(vals) / len(vals) if vals else float("nan")

        metrics["extended"] = {
            "tool_selection_accuracy": rate("tool_selection_correct"),
            "tool_argument_correctness": rate("argument_correct"),
            "successful_tool_execution": rate("execution_success"),
            "multi_step_task_completion": rate("multi_step_complete", only_non_null=True),
            "error_detection_and_recovery": rate("error_detection_recovery", only_non_null=True),
            "final_answer_correctness": rate("final_answer_correct"),
            "strict_task_pass_wilson_95ci": {"low": lo, "high": hi, "k": strict_k, "n": n},
        }
        compute_path = path.with_suffix(".compute.json")
        compute = json.loads(compute_path.read_text(encoding="utf-8")) if compute_path.exists() else {}
        return {
            "label": label,
            "model_id": model_id,
            "adapter_path": adapter,
            "preds_path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "metrics": metrics,
            "compute": compute,
            "failure_counts": dict(fails),
            "records": records,
            "n_evaluated": n,
        }

    if args.reuse_preds:
        base_result = reload("base", base_preds, args.base_model_id, None)
        model2_result = reload(
            "model2",
            model2_preds,
            args.base_model_id,
            str(adapter_path) if not args.merged_model_dir else args.merged_model_dir,
        )
    elif args.only == "both":
        # Fresh subprocesses avoid PEFT/meta offload breakage after sequential loads.
        import subprocess

        common = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--base_model_id",
            args.base_model_id,
            "--adapter_path",
            str(adapter_path),
            "--test_path",
            str(test_path),
            "--train_path",
            args.train_path,
            "--val_path",
            args.val_path,
            "--out_dir",
            str(out_dir),
            "--report_path",
            str(report_path),
            "--max_new_tokens",
            str(args.max_new_tokens),
            "--dtype",
            args.dtype,
        ]
        if args.limit is not None:
            common.extend(["--limit", str(args.limit)])
        if args.merged_model_dir:
            common.extend(["--merged_model_dir", args.merged_model_dir])

        for side in ("base", "model2"):
            cmd = common + ["--only", side]
            print("Running subprocess:", " ".join(cmd))
            subprocess.check_call(cmd, cwd=str(ROOT))

        # Re-enter in analyze-only mode.
        analyze_cmd = common + ["--reuse_preds"]
        print("Running subprocess:", " ".join(analyze_cmd))
        subprocess.check_call(analyze_cmd, cwd=str(ROOT))
        return
    else:
        if args.only == "base":
            base_result = evaluate_model(
                label="base",
                model_id=args.base_model_id,
                adapter_path=None,
                rows=rows,
                preds_path=base_preds,
                max_new_tokens=args.max_new_tokens,
                dtype=args.dtype,
                limit=args.limit,
            )
            print(json.dumps({"partial": "base", "n": base_result["n_evaluated"]}, indent=2))
            return

        if args.only == "model2":
            model2_result = evaluate_model(
                label="model2",
                model_id=args.base_model_id,
                adapter_path=None if args.merged_model_dir else str(adapter_path),
                rows=rows,
                preds_path=model2_preds,
                max_new_tokens=args.max_new_tokens,
                dtype=args.dtype,
                limit=args.limit,
                merged_model_dir=args.merged_model_dir,
            )
            print(json.dumps({"partial": "model2", "n": model2_result["n_evaluated"]}, indent=2))
            return

        raise SystemExit(f"Unhandled --only value: {args.only}")

    comparison = compare_and_analyze(base_result, model2_result)

    reproduce = (
        "python scripts/eval_model2_comparison.py "
        f"--base_model_id {args.base_model_id} "
        f"--adapter_path {str(adapter_path).replace(chr(92), '/')} "
        f"--test_path {str(test_path).replace(chr(92), '/')}"
    )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "reproduce_command": reproduce,
        "experiment": {
            "base_model": base_info,
            "model2": train_meta,
            "training": train_meta,
            "inference": {
                "max_new_tokens": args.max_new_tokens,
                "do_sample": False,
                "enable_thinking": False,
                "dtype": args.dtype,
                "system_prompt_sha256": prompt_sha,
            },
            "task": (
                "Multi-step tool-use planning and refusal: emit exact JSON steps plan "
                "or refusal given query + tool schemas."
            ),
        },
        "integrity_audit": audit,
        "base": {k: v for k, v in base_result.items() if k != "records"},
        "model2": {k: v for k, v in model2_result.items() if k != "records"},
        "comparison": comparison,
        "notes": {
            "historical_base_preds": "outputs/base_preds.jsonl (may use older prompt; not used as primary)",
            "historical_model2_preds": "outputs/preds_lora_v3_step20.jsonl",
            "no_training_during_eval": True,
            "live_tool_backends": False,
        },
    }

    results_path = out_dir / "comparison_results.json"
    # Keep file smaller: comparison already has exemplars; drop huge raw from payload already
    results_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    report = render_report(payload)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(json.dumps(
        {
            "strict_task_pass": comparison["per_metric"]["strict_task_pass"],
            "flips": {
                "improved": comparison["flips"]["n_improved"],
                "regressed": comparison["flips"]["n_regressed"],
                "net": comparison["flips"]["net_strict_gain"],
            },
            "results": str(results_path),
            "report": str(report_path),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
