#!/usr/bin/env python3
"""Offline guardrail eval over frozen-test predictions (read-only on data/outputs)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from guardrail import apply_guardrail_to_prediction  # noqa: E402
from prompt import build_user_prompt  # noqa: E402
from verifier import aggregate_metrics, grade_sample, parse_prediction  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def fmt_pct(x: float) -> str:
    if x != x:
        return "n/a"
    return f"{100.0 * x:.2f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preds",
        default=str(ROOT / "outputs" / "preds_lora_v3_step20.jsonl"),
        help="Predictions JSONL from eval_benchmark.py",
    )
    parser.add_argument(
        "--test",
        default=str(ROOT / "data" / "test_frozen.jsonl"),
        help="Frozen test JSONL (read-only)",
    )
    parser.add_argument(
        "--baseline_strict",
        type=float,
        default=None,
        help="Optional baseline strict_task_pass to compare against (fraction or percent).",
    )
    args = parser.parse_args()

    preds_path = Path(args.preds)
    test_path = Path(args.test)
    preds = load_jsonl(preds_path)
    test_rows = {r["id"]: r for r in load_jsonl(test_path)}

    raw_graded: list[dict[str, Any]] = []
    guarded_graded: list[dict[str, Any]] = []
    tags_list: list[list[str]] = []
    n_repaired = 0
    n_refused = 0
    n_accepted = 0
    flipped_to_pass = 0
    flipped_to_fail = 0

    for pred_row in preds:
        sample_id = pred_row.get("id")
        test = test_rows.get(sample_id)
        if test is None:
            raise SystemExit(f"Missing test row for prediction id={sample_id}")

        tags = list(pred_row.get("slice_tags") or test.get("slice_tags") or [])
        tags_list.append(tags)
        target = pred_row.get("target") or test["target"]

        # Prefer metrics already on the prediction file for raw baseline.
        raw_metrics = pred_row.get("metrics")
        if isinstance(raw_metrics, dict) and "strict_task_pass" in raw_metrics:
            raw_g = {
                "parse_valid": bool(raw_metrics.get("parse_valid")),
                "schema_valid": bool(raw_metrics.get("schema_valid")),
                "tool_exact": bool(raw_metrics.get("tool_exact")),
                "arg_exact": bool(raw_metrics.get("arg_exact")),
                "refusal_acc": raw_metrics.get("refusal_acc"),
                "strict_task_pass": bool(raw_metrics.get("strict_task_pass")),
            }
        else:
            raw_g = grade_sample(pred_row.get("prediction_raw") or pred_row.get("prediction"), target)
        raw_graded.append(raw_g)

        parse_ok, parsed = parse_prediction(pred_row.get("prediction_raw") or pred_row.get("prediction"))
        if not parse_ok:
            guarded_pred = parsed
            reports: list[dict[str, Any]] = []
        else:
            prompt_text = build_user_prompt(test["query"], test["tools"])
            guarded_pred, reports = apply_guardrail_to_prediction(
                prompt_text,
                parsed if isinstance(parsed, dict) else None,
                test["tools"],
            )
            actions = {r.get("action") for r in reports}
            if "refuse" in actions or (
                isinstance(guarded_pred, dict) and guarded_pred.get("refusal") is True and "steps" in (parsed or {})
            ):
                n_refused += 1
            elif "repair" in actions:
                n_repaired += 1
            else:
                n_accepted += 1

        guarded_g = grade_sample(guarded_pred, target)
        guarded_graded.append(guarded_g)

        if (not raw_g["strict_task_pass"]) and guarded_g["strict_task_pass"]:
            flipped_to_pass += 1
        if raw_g["strict_task_pass"] and (not guarded_g["strict_task_pass"]):
            flipped_to_fail += 1

    raw_agg = aggregate_metrics(raw_graded, tags_list)
    guarded_agg = aggregate_metrics(guarded_graded, tags_list)

    raw_strict = raw_agg["overall"]["strict_task_pass"]
    guarded_strict = guarded_agg["overall"]["strict_task_pass"]

    baseline = args.baseline_strict
    if baseline is None:
        baseline = raw_strict
    elif baseline > 1.0:
        baseline = baseline / 100.0

    def print_overall(title: str, agg: dict[str, Any]) -> None:
        o = agg["overall"]
        print(f"\n## {title}")
        print(f"n                 : {o['n']}")
        print(f"parse_valid       : {fmt_pct(o['parse_valid'])}")
        print(f"schema_valid      : {fmt_pct(o['schema_valid'])}")
        print(f"tool_exact        : {fmt_pct(o['tool_exact'])}")
        print(f"arg_exact         : {fmt_pct(o['arg_exact'])}")
        print(f"refusal_acc       : {fmt_pct(o['refusal_acc'])}")
        print(f"strict_task_pass  : {fmt_pct(o['strict_task_pass'])}")

    print(f"Predictions : {preds_path}")
    print(f"Test set    : {test_path}")
    print(f"Samples     : {len(preds)}")
    print(
        f"Guardrail actions — accept={n_accepted}, repair={n_repaired}, refuse={n_refused}"
    )
    print(
        f"Strict flips — to_pass={flipped_to_pass}, to_fail={flipped_to_fail}"
    )

    print_overall("Raw predictions", raw_agg)
    print_overall("After guardrail", guarded_agg)

    print("\n## Strict task pass comparison")
    print(f"baseline (raw / provided) : {fmt_pct(baseline)}")
    print(f"raw                       : {fmt_pct(raw_strict)}")
    print(f"guardrailed               : {fmt_pct(guarded_strict)}")
    delta = guarded_strict - baseline
    print(f"delta vs baseline         : {delta * 100.0:+.2f} pp")

    print("\n## Slice breakdowns (strict_task_pass)")
    print(f"{'slice':<24} {'n':>4} {'raw':>10} {'guard':>10} {'delta':>10}")
    for tag in ("single_step", "multi_step", "unseen_domain", "refusal_or_missing_arg"):
        rs = raw_agg.get("slices", {}).get(tag, {"n": 0})
        gs = guarded_agg.get("slices", {}).get(tag, {"n": 0})
        if rs.get("n", 0) == 0 and gs.get("n", 0) == 0:
            continue
        r_strict = rs.get("strict_task_pass", float("nan"))
        g_strict = gs.get("strict_task_pass", float("nan"))
        d = g_strict - r_strict if r_strict == r_strict and g_strict == g_strict else float("nan")
        d_s = f"{d * 100.0:+.2f}pp" if d == d else "n/a"
        print(
            f"{tag:<24} {rs.get('n', 0):>4} {fmt_pct(r_strict):>10} {fmt_pct(g_strict):>10} {d_s:>10}"
        )

    # Full guarded slice table
    print("\n## Guardrailed slice metrics")
    for tag, sm in guarded_agg.get("slices", {}).items():
        print(f"\n### {tag} (n={sm.get('n', 0)})")
        if sm.get("n", 0) == 0:
            continue
        for key in (
            "parse_valid",
            "schema_valid",
            "tool_exact",
            "arg_exact",
            "refusal_acc",
            "strict_task_pass",
        ):
            if key in sm:
                print(f"  {key:<18}: {fmt_pct(sm[key])}")


if __name__ == "__main__":
    main()
