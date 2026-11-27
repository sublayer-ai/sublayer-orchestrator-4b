# Benchmark Report — sublayer-orchestrator-4b

_Last updated: 2026-11-26 18:30:06 UTC_

## Run configuration

- **model_id**: `Qwen/Qwen3.5-4B`
- **adapter_path**: `(none — base model)`
- **test_set**: `data/test_frozen.jsonl`
- **test_frozen.sha256**: `628acf07f8053cc9f8e545209f82a7e960bafb4247c49282c8eb8221127a0772`
- **predictions**: `outputs/base_preds.jsonl`
- **generation**: `enable_thinking=False`, `max_new_tokens=512`, `do_sample=False`

## Overall metrics

| metric | value |
| --- | --- |
| n | 180 |
| parse_valid | 99.4% |
| schema_valid | 99.4% |
| tool_exact | 91.1% |
| arg_exact | 85.0% |
| refusal_acc | 92.5% |
| strict_task_pass | 85.0% |

## Slice breakdowns

### `single_step` (n=70)

| metric | value |
| --- | --- |
| parse_valid | 100.0% |
| schema_valid | 100.0% |
| tool_exact | 97.1% |
| arg_exact | 91.4% |
| strict_task_pass | 91.4% |

### `multi_step` (n=70)

| metric | value |
| --- | --- |
| parse_valid | 98.6% |
| schema_valid | 98.6% |
| tool_exact | 84.3% |
| arg_exact | 74.3% |
| strict_task_pass | 74.3% |

### `unseen_domain` (n=180)

| metric | value |
| --- | --- |
| parse_valid | 99.4% |
| schema_valid | 99.4% |
| tool_exact | 91.1% |
| arg_exact | 85.0% |
| strict_task_pass | 85.0% |

### `refusal_or_missing_arg` (n=40)

| metric | value |
| --- | --- |
| parse_valid | 100.0% |
| schema_valid | 100.0% |
| tool_exact | 92.5% |
| arg_exact | 92.5% |
| refusal_acc | 92.5% |
| strict_task_pass | 92.5% |

## Inference compute telemetry

- **phase**: `eval`
- **wall_clock_sec**: 525.9399
- **peak_gpu_vram_gb**: 8.2801
- **avg_latency_ms**: 2921.7872
- **throughput_tokens_per_sec**: 15.1177
- **n_samples**: 180
- **total_output_tokens**: 7951

