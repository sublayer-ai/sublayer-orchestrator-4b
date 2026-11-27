# sublayer-orchestrator-4b

Multi-Step Tool-Use & Reasoning orchestrator fine-tune target on [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B).

The model receives JSON tool definitions and must emit **only** one JSON object:

- plan: `{"steps":[{"tool":"...","arguments":{...}}, ...]}`
- or refuse: `{"refusal":true,"reason":"..."}`

## Layout

| Path | Purpose |
| --- | --- |
| `configs/lora_qwen35_4b.yaml` | ROCm `bf16` LoRA defaults (`r=16`, `alpha=32`, …) |
| `scripts/prompt.py` | Strict system/user prompt |
| `scripts/verifier.py` | Deterministic metrics + slice tags |
| `scripts/compute_logger.py` | Wall-clock / VRAM / latency / tokens/sec |
| `data/prepare_data.py` | xLAM-60k → domain-disjoint splits |
| `scripts/eval_benchmark.py` | Frozen-test eval + `docs/benchmark_report.md` |
| `data/test_frozen.jsonl` | Frozen eval set (SHA-256 pinned) |

## Data prep

```bash
python data/prepare_data.py
# regenerate frozen test only with:
python data/prepare_data.py --force
```

Splits use **connected tool-name clusters** (tools co-occurring in an example are linked). The frozen test set has **zero tool-name overlap** with train/val.

## Baseline eval (untouched base model)

```bash
python scripts/eval_benchmark.py --model_id Qwen/Qwen3.5-4B
```

Writes `outputs/base_preds.jsonl` and updates `docs/benchmark_report.md`.
