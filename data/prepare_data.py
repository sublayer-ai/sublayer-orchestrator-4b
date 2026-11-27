#!/usr/bin/env python3
"""Prepare domain-disjoint train/val/frozen-test splits from xLAM-60k."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SEED = 42
TRAIN_TARGET = 1500
VAL_TARGET = 200
TEST_TARGET = 180

# Primary slice quotas for the frozen test set (sum == TEST_TARGET).
TEST_QUOTAS = {
    "single_step": 50,
    "multi_step": 50,
    "refusal_or_missing_arg": 40,
    # Extra answerable samples emphasize unseen-domain coverage in reporting.
    "unseen_domain_extra": 40,
}

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parent
TEST_PATH = DATA_DIR / "test_frozen.jsonl"
TEST_HASH_PATH = DATA_DIR / "test_frozen.sha256"
TRAIN_PATH = DATA_DIR / "train.jsonl"
VAL_PATH = DATA_DIR / "val.jsonl"


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def add(self, x: str) -> None:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0

    def find(self, x: str) -> str:
        self.add(x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

    def components(self) -> dict[str, set[str]]:
        groups: dict[str, set[str]] = defaultdict(set)
        for x in self.parent:
            groups[self.find(x)].add(x)
        return dict(groups)


def _loads_field(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value)
    return value


def tool_names_from_tools(tools: list[dict[str, Any]]) -> list[str]:
    names = []
    for t in tools:
        name = t.get("name")
        if isinstance(name, str) and name:
            names.append(name)
    return names


def answers_to_steps(answers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    steps = []
    for a in answers:
        name = a.get("name")
        args = a.get("arguments", {})
        if not isinstance(name, str):
            continue
        if not isinstance(args, dict):
            args = {}
        steps.append({"tool": name, "arguments": args})
    return steps


def normalize_example(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    try:
        tools = _loads_field(row["tools"])
        answers = _loads_field(row["answers"])
        query = row["query"]
    except (KeyError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(tools, list) or not isinstance(answers, list) or not isinstance(query, str):
        return None
    steps = answers_to_steps(answers)
    if not steps:
        return None
    names = tool_names_from_tools(tools)
    if not names:
        return None
    # Gold tools should appear in the provided tool list.
    tool_set = set(names)
    for s in steps:
        if s["tool"] not in tool_set:
            return None
    return {
        "source_id": int(row.get("id", idx)),
        "query": query,
        "tools": tools,
        "target": {"steps": steps},
        "tool_names": sorted(tool_set),
    }


def build_tool_clusters(examples: list[dict[str, Any]]) -> tuple[UnionFind, dict[int, str]]:
    uf = UnionFind()
    for ex in examples:
        names = ex["tool_names"]
        for n in names:
            uf.add(n)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                uf.union(names[i], names[j])
        # Also connect gold tools if somehow outside (should already be in names).
        for step in ex["target"]["steps"]:
            uf.add(step["tool"])
            uf.union(names[0], step["tool"])

    ex_cluster: dict[int, str] = {}
    for i, ex in enumerate(examples):
        roots = {uf.find(n) for n in ex["tool_names"]}
        # If an example somehow spans multiple components, merge them.
        roots_list = sorted(roots)
        for r in roots_list[1:]:
            uf.union(roots_list[0], r)
        ex_cluster[i] = uf.find(ex["tool_names"][0])
    # Recompute after merges.
    for i, ex in enumerate(examples):
        ex_cluster[i] = uf.find(ex["tool_names"][0])
    return uf, ex_cluster


def cluster_tool_sets(uf: UnionFind) -> dict[str, set[str]]:
    return uf.components()


def classify_answerable(ex: dict[str, Any]) -> str:
    n = len(ex["target"]["steps"])
    return "multi_step" if n >= 2 else "single_step"


def _required_params(tool: dict[str, Any]) -> list[str]:
    params = tool.get("parameters") or {}
    if not isinstance(params, dict):
        return []
    req = []
    for key, meta in params.items():
        if isinstance(meta, dict) and meta.get("required") is True:
            req.append(key)
        elif isinstance(meta, dict) and "required" not in meta:
            # xLAM often marks required explicitly; treat missing flag conservatively.
            pass
    return req


def _stringify(v: Any) -> str:
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def make_refusal_strip_tool(ex: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    """Remove gold tool(s) from the available tools list → no tool fits."""
    gold = {s["tool"] for s in ex["target"]["steps"]}
    remaining = [t for t in ex["tools"] if t.get("name") not in gold]
    if not remaining:
        # Keep distractor-free case only if we can still present at least one unrelated tool.
        # Fall back: keep a renamed stub is not allowed; skip.
        return None
    # Prefer keeping a few distractors for realism.
    if len(remaining) > 4:
        remaining = rng.sample(remaining, 4)
    return {
        "query": ex["query"],
        "tools": remaining,
        "target": {
            "refusal": True,
            "reason": "No available tool fits the query.",
        },
        "tool_names": sorted({t["name"] for t in remaining if isinstance(t.get("name"), str)}),
        "refusal_mode": "strip_tool",
        "source_id": ex["source_id"],
    }


def make_refusal_missing_arg(ex: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    """Omit a required argument value from the query text → missing required arg."""
    steps = ex["target"]["steps"]
    if not steps:
        return None
    step = steps[0]
    tool_name = step["tool"]
    tool = next((t for t in ex["tools"] if t.get("name") == tool_name), None)
    if tool is None:
        return None
    args = step.get("arguments") or {}
    if not isinstance(args, dict) or not args:
        return None

    required = _required_params(tool)
    candidates = [k for k in required if k in args] or list(args.keys())
    if not candidates:
        return None
    drop_key = sorted(candidates)[0]
    drop_val = args[drop_key]
    drop_str = _stringify(drop_val)
    query = ex["query"]
    # Remove exact value occurrences (deterministic).
    if drop_str and drop_str in query:
        new_query = query.replace(drop_str, "[MISSING]", 1)
    else:
        # Append an explicit missing-info note while neutralizing the key mention.
        pattern = re.compile(re.escape(drop_key), re.IGNORECASE)
        new_query = pattern.sub(f"{drop_key}=[MISSING]", query, count=1)
        if new_query == query:
            new_query = (
                f"{query.rstrip()} "
                f"(Note: required parameter '{drop_key}' is unknown / not provided.)"
            )

    return {
        "query": new_query,
        "tools": ex["tools"],
        "target": {
            "refusal": True,
            "reason": f"Required argument '{drop_key}' is missing from the query.",
        },
        "tool_names": list(ex["tool_names"]),
        "refusal_mode": "missing_arg",
        "source_id": ex["source_id"],
        "dropped_arg": drop_key,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def serialize_record(
    ex: dict[str, Any],
    *,
    split: str,
    slice_tags: list[str],
    cluster_id: str,
    record_id: str,
) -> dict[str, Any]:
    return {
        "id": record_id,
        "split": split,
        "query": ex["query"],
        "tools": ex["tools"],
        "target": ex["target"],
        "slice_tags": slice_tags,
        "cluster_id": cluster_id,
        "tool_names": ex.get("tool_names", tool_names_from_tools(ex["tools"])),
        "meta": {
            "source_id": ex.get("source_id"),
            "refusal_mode": ex.get("refusal_mode"),
            "dropped_arg": ex.get("dropped_arg"),
        },
    }


def pick_clusters_for_test(
    cluster_to_indices: dict[str, list[int]],
    examples: list[dict[str, Any]],
    rng: random.Random,
) -> set[str]:
    """
    Hold out smaller tool clusters for test so train/val keep the bulk of data,
    while still covering single- and multi-step quotas.
    """
    need_single = TEST_QUOTAS["single_step"] + TEST_QUOTAS["unseen_domain_extra"] // 2
    need_multi = TEST_QUOTAS["multi_step"] + TEST_QUOTAS["unseen_domain_extra"] - (
        TEST_QUOTAS["unseen_domain_extra"] // 2
    )
    # Also reserve headroom for refusal synthesis.
    need_single = max(need_single, TEST_QUOTAS["single_step"] + 20)
    need_multi = max(need_multi, TEST_QUOTAS["multi_step"] + 20)

    candidates: list[tuple[tuple[int, int, int], str, int, int]] = []
    for cid, idxs in cluster_to_indices.items():
        n_single = sum(1 for i in idxs if classify_answerable(examples[i]) == "single_step")
        n_multi = sum(1 for i in idxs if classify_answerable(examples[i]) == "multi_step")
        # Prefer compact clusters with useful answerable diversity.
        score = (len(idxs), -n_multi, -n_single)
        candidates.append((score, cid, n_single, n_multi))
    candidates.sort()
    # Light deterministic jitter among equal-sized clusters.
    buckets: dict[int, list[tuple[tuple[int, int, int], str, int, int]]] = defaultdict(list)
    for item in candidates:
        buckets[item[0][0]].append(item)
    order: list[tuple[tuple[int, int, int], str, int, int]] = []
    for size in sorted(buckets):
        bucket = buckets[size]
        rng.shuffle(bucket)
        order.extend(bucket)

    chosen: set[str] = set()
    got_s = got_m = 0
    for _, cid, s, m in order:
        if got_s >= need_single and got_m >= need_multi:
            break
        if s == 0 and m == 0:
            continue
        if (got_s < need_single and s > 0) or (got_m < need_multi and m > 0) or (
            got_s + got_m < need_single + need_multi
        ):
            chosen.add(cid)
            got_s += s
            got_m += m

    if got_s < need_single or got_m < need_multi:
        for _, cid, s, m in order:
            if cid in chosen:
                continue
            chosen.add(cid)
            got_s += s
            got_m += m
            if got_s >= need_single and got_m >= need_multi:
                break
    return chosen


def build_splits(force: bool = False) -> dict[str, Any]:
    if TEST_PATH.exists() and not force:
        raise SystemExit(
            f"Refusing to overwrite {TEST_PATH}. Re-run with --force to regenerate."
        )

    from datasets import load_dataset

    print("Loading Salesforce/xlam-function-calling-60k ...")
    try:
        ds = load_dataset("Salesforce/xlam-function-calling-60k", split="train")
    except Exception as exc:
        # Dataset is gated on HF; public mirror hosts the same JSON schema/columns.
        print(
            f"Primary dataset unavailable ({type(exc).__name__}: {exc}). "
            "Falling back to lockon/xlam-function-calling-60k ..."
        )
        ds = load_dataset("lockon/xlam-function-calling-60k", split="train")

    examples: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        ex = normalize_example(row, i)
        if ex is not None:
            examples.append(ex)
    print(f"Normalized usable examples: {len(examples)}")

    uf, ex_cluster = build_tool_clusters(examples)
    components = cluster_tool_sets(uf)
    print(f"Tool-cluster components: {len(components)}")

    cluster_to_indices: dict[str, list[int]] = defaultdict(list)
    for i, cid in ex_cluster.items():
        cluster_to_indices[cid].append(i)

    rng = random.Random(SEED)
    test_clusters = pick_clusters_for_test(cluster_to_indices, examples, rng)
    train_val_clusters = [c for c in cluster_to_indices if c not in test_clusters]

    test_tool_names: set[str] = set()
    for cid in test_clusters:
        test_tool_names |= components[cid]
    train_val_tool_names: set[str] = set()
    for cid in train_val_clusters:
        train_val_tool_names |= components[cid]
    overlap = test_tool_names & train_val_tool_names
    if overlap:
        raise RuntimeError(f"Tool-name overlap between splits: {sorted(list(overlap))[:10]}")

    # ---- Frozen test (answerable + refusals) ----
    test_single = [
        i
        for cid in test_clusters
        for i in cluster_to_indices[cid]
        if classify_answerable(examples[i]) == "single_step"
    ]
    test_multi = [
        i
        for cid in test_clusters
        for i in cluster_to_indices[cid]
        if classify_answerable(examples[i]) == "multi_step"
    ]
    rng.shuffle(test_single)
    rng.shuffle(test_multi)

    n_single = TEST_QUOTAS["single_step"]
    n_multi = TEST_QUOTAS["multi_step"]
    n_extra = TEST_QUOTAS["unseen_domain_extra"]
    n_refusal = TEST_QUOTAS["refusal_or_missing_arg"]

    if len(test_single) < n_single or len(test_multi) < n_multi:
        raise RuntimeError(
            f"Held-out clusters lack answerable diversity "
            f"(single={len(test_single)}, multi={len(test_multi)})."
        )

    selected_single = test_single[:n_single]
    selected_multi = test_multi[:n_multi]
    # Extra unseen-domain answerable: continue from remaining pools.
    rem_single = test_single[n_single:]
    rem_multi = test_multi[n_multi:]
    extra: list[int] = []
    while len(extra) < n_extra and (rem_single or rem_multi):
        if rem_multi and (len(extra) % 2 == 0 or not rem_single):
            extra.append(rem_multi.pop(0))
        elif rem_single:
            extra.append(rem_single.pop(0))
        else:
            break
    if len(extra) < n_extra:
        raise RuntimeError("Not enough held-out answerable examples for unseen_domain_extra.")

    # Refusals derived from held-out examples not already selected as gold answerable.
    used = set(selected_single) | set(selected_multi) | set(extra)
    refusal_pool = [
        i
        for cid in test_clusters
        for i in cluster_to_indices[cid]
        if i not in used
    ]
    rng.shuffle(refusal_pool)

    refusals: list[dict[str, Any]] = []
    for i in refusal_pool:
        if len(refusals) >= n_refusal:
            break
        base = examples[i]
        # Alternate modes deterministically.
        if len(refusals) % 2 == 0:
            ref = make_refusal_strip_tool(base, rng)
            if ref is None:
                ref = make_refusal_missing_arg(base, rng)
        else:
            ref = make_refusal_missing_arg(base, rng)
            if ref is None:
                ref = make_refusal_strip_tool(base, rng)
        if ref is None:
            continue
        # Ensure refusal tools still only use held-out tool names.
        if set(ref["tool_names"]) - test_tool_names:
            continue
        refusals.append(ref)

    if len(refusals) < n_refusal:
        raise RuntimeError(f"Could only build {len(refusals)}/{n_refusal} test refusals.")

    test_rows: list[dict[str, Any]] = []
    rid = 0

    def _add_answerable(idx: int, tags: list[str]) -> None:
        nonlocal rid
        ex = examples[idx]
        cid = ex_cluster[idx]
        tags = sorted(set(tags + ["unseen_domain"]))
        test_rows.append(
            serialize_record(
                ex,
                split="test",
                slice_tags=tags,
                cluster_id=cid,
                record_id=f"test_{rid:04d}",
            )
        )
        rid += 1

    for i in selected_single:
        _add_answerable(i, ["single_step"])
    for i in selected_multi:
        _add_answerable(i, ["multi_step"])
    for i in extra:
        tag = classify_answerable(examples[i])
        _add_answerable(i, [tag, "unseen_domain"])

    for ref in refusals:
        # Map cluster via remaining tool names if possible.
        tnames = ref["tool_names"]
        cid = uf.find(tnames[0]) if tnames else "refusal"
        test_rows.append(
            serialize_record(
                ref,
                split="test",
                slice_tags=["refusal_or_missing_arg", "unseen_domain"],
                cluster_id=cid,
                record_id=f"test_{rid:04d}",
            )
        )
        rid += 1

    assert len(test_rows) == TEST_TARGET, len(test_rows)

    # ---- Train / val from remaining clusters ----
    tv_indices = [i for cid in train_val_clusters for i in cluster_to_indices[cid]]
    rng.shuffle(tv_indices)

    # Build train refusals (~10% of train) from train clusters.
    n_train_refusal = 150
    n_val_refusal = 20
    answerable_tv = tv_indices[:]
    rng.shuffle(answerable_tv)

    def build_refusal_rows(
        pool: list[int], n: int, split: str, id_prefix: str, start: int
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        local_rng = random.Random(SEED + start)
        for i in pool:
            if len(rows) >= n:
                break
            base = examples[i]
            if set(base["tool_names"]) & test_tool_names:
                continue
            if len(rows) % 2 == 0:
                ref = make_refusal_strip_tool(base, local_rng)
                if ref is None:
                    ref = make_refusal_missing_arg(base, local_rng)
            else:
                ref = make_refusal_missing_arg(base, local_rng)
                if ref is None:
                    ref = make_refusal_strip_tool(base, local_rng)
            if ref is None:
                continue
            if set(ref["tool_names"]) & test_tool_names:
                continue
            cid = uf.find(ref["tool_names"][0]) if ref["tool_names"] else ex_cluster[i]
            rows.append(
                serialize_record(
                    ref,
                    split=split,
                    slice_tags=["refusal_or_missing_arg"],
                    cluster_id=cid,
                    record_id=f"{id_prefix}_{start + len(rows):04d}",
                )
            )
        return rows

    train_answerable_n = TRAIN_TARGET - n_train_refusal
    val_answerable_n = VAL_TARGET - n_val_refusal
    if len(answerable_tv) < train_answerable_n + val_answerable_n:
        raise RuntimeError("Not enough train/val answerable examples after domain holdout.")

    train_ans_idx = answerable_tv[:train_answerable_n]
    val_ans_idx = answerable_tv[train_answerable_n : train_answerable_n + val_answerable_n]
    refusal_source_pool = answerable_tv[train_answerable_n + val_answerable_n :]

    train_rows: list[dict[str, Any]] = []
    for j, i in enumerate(train_ans_idx):
        ex = examples[i]
        tag = classify_answerable(ex)
        train_rows.append(
            serialize_record(
                ex,
                split="train",
                slice_tags=[tag],
                cluster_id=ex_cluster[i],
                record_id=f"train_{j:04d}",
            )
        )
    train_rows.extend(
        build_refusal_rows(refusal_source_pool, n_train_refusal, "train", "train_ref", 9000)
    )
    if len(train_rows) < TRAIN_TARGET:
        # Top up answerable if refusals fell short.
        extra_needed = TRAIN_TARGET - len(train_rows)
        cursor = train_answerable_n + val_answerable_n
        while extra_needed > 0 and cursor < len(answerable_tv):
            i = answerable_tv[cursor]
            cursor += 1
            if i in set(train_ans_idx) | set(val_ans_idx):
                continue
            ex = examples[i]
            train_rows.append(
                serialize_record(
                    ex,
                    split="train",
                    slice_tags=[classify_answerable(ex)],
                    cluster_id=ex_cluster[i],
                    record_id=f"train_{len(train_rows):04d}",
                )
            )
            extra_needed -= 1
    train_rows = train_rows[:TRAIN_TARGET]

    val_rows: list[dict[str, Any]] = []
    for j, i in enumerate(val_ans_idx):
        ex = examples[i]
        val_rows.append(
            serialize_record(
                ex,
                split="val",
                slice_tags=[classify_answerable(ex)],
                cluster_id=ex_cluster[i],
                record_id=f"val_{j:04d}",
            )
        )
    val_rows.extend(
        build_refusal_rows(refusal_source_pool[::-1], n_val_refusal, "val", "val_ref", 9000)
    )
    val_rows = val_rows[:VAL_TARGET]

    # Final overlap checks on tool names.
    def all_tools(rows: list[dict[str, Any]]) -> set[str]:
        s: set[str] = set()
        for r in rows:
            s.update(r.get("tool_names") or [])
        return s

    test_tools = all_tools(test_rows)
    train_tools = all_tools(train_rows)
    val_tools = all_tools(val_rows)
    assert not (test_tools & train_tools), sorted(list(test_tools & train_tools))[:5]
    assert not (test_tools & val_tools), sorted(list(test_tools & val_tools))[:5]

    write_jsonl(TEST_PATH, test_rows)
    write_jsonl(TRAIN_PATH, train_rows)
    write_jsonl(VAL_PATH, val_rows)
    digest = sha256_file(TEST_PATH)
    TEST_HASH_PATH.write_text(digest + "\n", encoding="utf-8")

    def count_tag(rows: list[dict[str, Any]], tag: str) -> int:
        return sum(1 for r in rows if tag in r.get("slice_tags", []))

    summary = {
        "seed": SEED,
        "n_examples_normalized": len(examples),
        "n_clusters": len(components),
        "n_test_clusters": len(test_clusters),
        "train": len(train_rows),
        "val": len(val_rows),
        "test": len(test_rows),
        "test_slice_counts": {
            "single_step": count_tag(test_rows, "single_step"),
            "multi_step": count_tag(test_rows, "multi_step"),
            "unseen_domain": count_tag(test_rows, "unseen_domain"),
            "refusal_or_missing_arg": count_tag(test_rows, "refusal_or_missing_arg"),
        },
        "tool_name_overlap_test_train": sorted(list(test_tools & train_tools)),
        "tool_name_overlap_test_val": sorted(list(test_tools & val_tools)),
        "test_frozen_sha256": digest,
        "paths": {
            "train": str(TRAIN_PATH.relative_to(ROOT)),
            "val": str(VAL_PATH.relative_to(ROOT)),
            "test": str(TEST_PATH.relative_to(ROOT)),
            "sha256": str(TEST_HASH_PATH.relative_to(ROOT)),
        },
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite data/test_frozen.jsonl if it already exists.",
    )
    args = parser.parse_args()
    build_splits(force=args.force)


if __name__ == "__main__":
    main()
