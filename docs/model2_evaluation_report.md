# Orchestrator-4B — Controlled Evaluation Report

_Generated: 2026-11-27 20:55:30 UTC_

## 1. Abstract and research objective

This report evaluates whether LoRA fine-tuning for **Orchestrator-4B** (multi-step tool-use / refusal planning on Qwen3.5-4B) produced measurable improvements over the untouched base model on a held-out, tool-name-disjoint frozen test set. The specialist JSON-extraction experiment is out of scope; its scores are not compared here.

Primary endpoint: `strict_task_pass` (parse + schema + exact tool sequence + exact arguments, or correct refusal). Secondary endpoints cover tool selection, argument correctness, controlled schema execution, multi-step completion, and refusal/error detection.

## 2. Model and base-model details

- **Base model id**: `Qwen/Qwen3.5-4B`
- **Local Hub `refs/main` snapshot** (observed, not pinned in training config): `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
- **Configured revision in adapter_config**: `None`
- **Fine-tuned artifact evaluated**: LoRA adapter `outputs/lora_qwen35_4b_v3_smoke`
- **Merged deployment directory present**: `True` at `outputs/qwen35_4b_orchestrator_merged` (no in-repo merge provenance log; this evaluation uses the LoRA adapter for a controlled base+adapter comparison).
- **Architecture**: Qwen3.5-4B causal LM (`Qwen3_5ForCausalLM` via transformers AutoModelForCausalLM).

## 3. Training methodology

- **Method**: PEFT LoRA (`r=16`, `alpha=32`, dropout=0.05, target_modules=`all-linear` / expanded linear projections).
- **Objective**: prompt-masked supervised fine-tuning on tool-plan / refusal JSON.
- **Max steps for evaluated checkpoint**: `20` (smoke / short run; not a full multi-epoch train).
- **Train / val sizes at that run**: 1600 / 200 (includes 100 synthetic train rows).
- **Reported train_loss**: `0.058372092247009275`
- **Config file**: `configs/lora_qwen35_4b.yaml`
- **Dtype / seed**: bf16 / seed 42 (config).

## 4. Evaluation methodology

- Identical held-out examples for both models (`data/test_frozen.jsonl`).
- Identical system/user prompts from `scripts/prompt.py` (prompt SHA-256 recorded).
- Identical generation settings: `enable_thinking=False`, `do_sample=False`, `max_new_tokens=512`.
- No sampling; greedy decoding for reproducibility.
- Neither model was trained or weight-modified during this evaluation.
- Tool calls are executed in a **schema-only controlled executor** (`scripts/controlled_tool_executor.py`). Remote APIs are not available for xLAM tools; execution success means schema-valid, required-arg-complete calls against the provided tool definitions — not live side effects.
- Failed, malformed, and incomplete outputs are retained and categorized; no silent drops.

- **Base preds**: `outputs/eval_model2/base_preds.jsonl`
- **Orchestrator-4B preds**: `outputs/eval_model2/model2_preds.jsonl`
- **Machine-readable results**: `outputs/eval_model2/comparison_results.json`

## 5. Dataset composition and sample sizes

- Train / val / test: **1600 / 200 / 180**
- Test SHA-256: `628acf07f8053cc9f8e545209f82a7e960bafb4247c49282c8eb8221127a0772`
- Pinned SHA-256 file: `628acf07f8053cc9f8e545209f82a7e960bafb4247c49282c8eb8221127a0772`
- SHA match: **True**
- Test slices: `{'single_step': 70, 'unseen_domain': 180, 'multi_step': 70, 'refusal_or_missing_arg': 40}`

### Integrity checks

- Tool-name overlap test∩train: **0** (test∩val: 0)
- Query overlap test∩train: **0**
- Exact target JSON overlap test∩train: **3 unique templates** (affecting 8 test rows) — Overlaps observed so far are generic refusal JSON templates (same reason string), not shared tool-name / query content.

## 6. Metrics and definitions

| Metric | Definition |
| --- | --- |
| `parse_valid` | Prediction parses as JSON (fence-tolerant). |
| `schema_valid` | Valid `steps` plan XOR `refusal` object. |
| `tool_exact` / tool selection accuracy | Exact tool name sequence vs gold (or correct refuse). |
| `arg_exact` / argument correctness | Exact per-step arguments vs gold (normalized). |
| `refusal_acc` / error detection & recovery | Correct refusal when gold is refusal. |
| `execution_success` | Controlled schema executor accepts all steps (or refusal terminal). |
| `multi_step_task_completion` | `strict_task_pass` on multi-step slice only. |
| `final_answer_correctness` / `strict_task_pass` | Full task success for this planner. |

## 7. Results and comparisons

### Overall

| Metric | Base | Orchestrator-4B | Δ |
| --- | ---: | ---: | ---: |
| parse_valid | 97.8% | 100.0% | +2.2 pp |
| schema_valid | 97.8% | 100.0% | +2.2 pp |
| tool_exact | 88.9% | 96.7% | +7.8 pp |
| arg_exact | 82.2% | 89.4% | +7.2 pp |
| refusal_acc | 77.5% | 87.5% | +10.0 pp |
| strict_task_pass | 82.2% | 89.4% | +7.2 pp |
| tool_selection_accuracy | 88.9% | 96.7% | +7.8 pp |
| tool_argument_correctness | 82.2% | 89.4% | +7.2 pp |
| successful_tool_execution | 97.2% | 100.0% | +2.8 pp |
| multi_step_task_completion | 75.7% | 87.1% | +11.4 pp |
| error_detection_and_recovery | 77.5% | 87.5% | +10.0 pp |
| final_answer_correctness | 82.2% | 89.4% | +7.2 pp |

- Base `strict_task_pass` Wilson 95% CI: [76.0%, 87.1%] (k=148/n=180)
- Orchestrator-4B `strict_task_pass` Wilson 95% CI: [84.1%, 93.1%] (k=161/n=180)
- Unpaired Wilson intervals may overlap; the primary evidence is the **paired** design (same examples), not independent CI separation.

### Slice `strict_task_pass`

| Slice | n | Base | Orchestrator-4B | Δ |
| --- | ---: | ---: | ---: | ---: |
| single_step | 70 | 91.4% | 92.9% | +1.4 pp |
| multi_step | 70 | 75.7% | 87.1% | +11.4 pp |
| unseen_domain | 180 | 82.2% | 89.4% | +7.2 pp |
| refusal_or_missing_arg | 40 | 77.5% | 87.5% | +10.0 pp |

### Paired flips (same examples)

- Base fail → Orchestrator-4B pass: **18**
- Base pass → Orchestrator-4B fail: **5**
- Both fail: **14**
- Net strict gain: **13** examples

## 8. Error analysis

- Base failure categories: `{'wrong_arguments': 12, 'wrong_tool_or_order': 7, 'parse_failure': 4, 'false_tool_call_on_refusal': 9}`
- Orchestrator-4B failure categories: `{'wrong_arguments': 13, 'wrong_tool_or_order': 1, 'false_tool_call_on_refusal': 5}`

### Representative improvements (base fail → Orchestrator-4B pass)

- `test_0037` (['single_step', 'unseen_domain']): base failure `wrong_arguments`
- `test_0050` (['multi_step', 'unseen_domain']): base failure `wrong_arguments`
- `test_0055` (['multi_step', 'unseen_domain']): base failure `wrong_tool_or_order`
- `test_0068` (['multi_step', 'unseen_domain']): base failure `parse_failure`
- `test_0069` (['multi_step', 'unseen_domain']): base failure `parse_failure`

### Representative regressions (base pass → Orchestrator-4B fail)

- `test_0065` (['multi_step', 'unseen_domain']): Orchestrator-4B failure `wrong_tool_or_order`
- `test_0135` (['single_step', 'unseen_domain']): Orchestrator-4B failure `wrong_arguments`
- `test_0170` (['refusal_or_missing_arg', 'unseen_domain']): Orchestrator-4B failure `false_tool_call_on_refusal`
- `test_0174` (['refusal_or_missing_arg', 'unseen_domain']): Orchestrator-4B failure `false_tool_call_on_refusal`
- `test_0176` (['refusal_or_missing_arg', 'unseen_domain']): Orchestrator-4B failure `false_tool_call_on_refusal`

### Persistent failures (both fail)

- `test_0017` (['single_step', 'unseen_domain']): base `wrong_arguments`, Orchestrator-4B `wrong_arguments`
- `test_0019` (['single_step', 'unseen_domain']): base `wrong_arguments`, Orchestrator-4B `wrong_arguments`
- `test_0021` (['single_step', 'unseen_domain']): base `wrong_arguments`, Orchestrator-4B `wrong_arguments`
- `test_0029` (['single_step', 'unseen_domain']): base `wrong_arguments`, Orchestrator-4B `wrong_arguments`
- `test_0054` (['multi_step', 'unseen_domain']): base `wrong_arguments`, Orchestrator-4B `wrong_arguments`

## 9. Limitations

- Training budget for the evaluated adapter is only **20 optimizer steps** (smoke); results do not represent a fully converged Orchestrator-4B.
- No live tool backends: `successful_tool_execution` is schema-contract execution only.
- Exact target-string overlaps exist for generic refusal templates; queries and tool names remain disjoint, but refusal wording may still be partially memorized.
- Base Hub revision was **not pinned** in `adapter_config.json` (`revision: null`); local `refs/main` is reported as observed cache state.
- Prompt was strengthened after early experiments; this run re-evaluates **both** models with the current prompt to avoid that confound.
- Val set was not used as a formal model-selection gate in the smoke run (`best_model_checkpoint: null`); test remains held-out by construction but human iteration on failure reports is a mild selection risk.
- This is a narrow planner benchmark, not a claim of general intelligence gains.

## 10. Conclusions and future experiments

Fine-tuning improved overall `strict_task_pass` by 7.2 percentage points (82.2% → 89.4%) under matched prompts and decoding. Refusal / error-detection improved by 10.0 pp (77.5% → 87.5%). Multi-step slice improved by 11.4 pp. Net paired flips: +18 / −5 (net +13). Argument errors remain a dominant residual failure mode. This is measurable improvement on a narrow planner benchmark after only 20 LoRA steps — not evidence of broad capability gains. Historical `outputs/base_preds.jsonl` used an earlier prompt and is not the primary baseline.

### Suggested follow-ups

1. Train beyond 20 steps with early stopping on val `strict_task_pass`.
2. Add refusal-hardening without regressing multi-step arg fidelity.
3. Introduce a small live-tool sandbox for a subset of tools with real executors.
4. Pin base model revision in configs and adapter metadata.

## Reproducibility

```bash
python scripts/eval_model2_comparison.py --base_model_id Qwen/Qwen3.5-4B --adapter_path outputs/lora_qwen35_4b_v3_smoke --test_path data/test_frozen.jsonl
```

- System prompt SHA-256: `7081d6c5c03470edfb2586e577e9198d254e59898d19a641ba6d9cfd33b42d61`
- Seed / decoding: greedy (`do_sample=False`); training seed 42.

