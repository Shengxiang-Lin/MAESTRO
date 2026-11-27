"""Held-out Stage1 free-generation diagnostics using the real O1 vLLM client.

No tool execution, reference answer injection, retries, or forced completion.
Action agreement is only a diagnostic against one reviewed decision.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import random

from .actions import CATEGORIES, validate_action_row

MODEL_NAME = "qwen3-8b-maestro-stage1-lora"


def load_rows(data_dir, split, max_per_category, seed):
    if split not in {"val", "test"} or max_per_category < 0:
        raise ValueError("only held-out val/test and nonnegative limits are supported")
    data_dir = Path(data_dir)
    mapping = json.loads((data_dir / "splits.json").read_text())["scene_to_split"]
    groups = {key: [] for key in CATEGORIES}
    seen = set()
    with (data_dir / f"action_{split}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = validate_action_row(json.loads(line), split=split)
            if mapping.get(row["scene_id"]) != split or row["decision_id"] in seen:
                raise ValueError("duplicate or cross-split action row")
            seen.add(row["decision_id"])
            groups[row["category"]].append(row)
    rng = random.Random(seed)
    chosen = []
    for category in CATEGORIES:
        pool = sorted(groups[category], key=lambda r: r["decision_id"])
        if not pool:
            raise ValueError("empty held-out action category: " + category)
        chosen.extend(rng.sample(pool, min(len(pool), max_per_category))
                      if max_per_category else pool)
    return chosen


def summarize(results):
    def metrics(rows):
        n = len(rows)
        valid = sum(bool(row["valid_o1_action"]) for row in rows)
        matches = sum(bool(row["valid_o1_action"] and
                           row["predicted_action"] == row["reference_action"])
                      for row in rows)
        counts = Counter(row["predicted_action"] if row["valid_o1_action"]
                         else "invalid" for row in rows)
        complete = [row for row in rows if row["reference_action"] == "complete"]
        delegate = [row for row in rows if row["reference_action"] == "delegate_task"]
        def complete_rate(group):
            return (sum(bool(row["valid_o1_action"] and row["predicted_action"] == "complete")
                        for row in group) / len(group)) if group else None
        return {
            "samples": n, "valid_action_rate": valid/n if n else None,
            "json_rate": sum(bool(row["parseable_json"]) for row in rows)/n if n else None,
            "action_type_agreement": matches/n if n else None,
            "predicted_action_counts": dict(counts),
            "complete_reference_count": len(complete),
            "complete_recall": complete_rate(complete),
            "delegate_reference_count": len(delegate),
            "premature_completion_proxy": complete_rate(delegate),
        }
    return {**metrics(results),
            "by_category": {key: metrics([row for row in results if row["category"] == key])
                            for key in CATEGORIES},
            "note": "One-step reference action-type agreement; completion is not answer correctness, and delegate-to-complete is only a proxy for premature completion."}


async def run(args, rows):
    from base.engine.async_llm import LLMsConfig, create_llm_instance
    from baseline.evaluate_lora import valid_o1_action
    from orchestra.common.utils import parse_json_response
    from tqdm.auto import tqdm

    registry = LLMsConfig.default()
    cfg = dict(registry.configs[MODEL_NAME])
    cfg.update(model_path=str(args.base_model.resolve()),
               lora_adapter_path=str(args.adapter.resolve()),
               gpus=[args.gpu], port=args.port)
    cfg.pop("base_url", None)
    if (cfg.get("reasoning_parser") != "qwen3" or
            (cfg.get("extra_body") or {}).get("chat_template_kwargs", {}).get("enable_thinking") is not True):
        raise ValueError("Stage1 evaluation requires Qwen3 thinking enabled")
    registry.add_config(MODEL_NAME, cfg)
    llm = create_llm_instance(registry.get(MODEL_NAME))
    results = []
    for row in tqdm(rows, desc=f"Stage1 action {args.split}", unit="decision"):
        response, prediction, error = None, None, None
        try:
            response = await llm(row["prompt"][0]["content"],
                                 max_tokens=args.max_tokens, temperature=args.temperature,
                                 seed=args.seed)
            prediction = parse_json_response(response)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        valid = valid_o1_action(prediction)
        results.append({
            "decision_id": row["decision_id"], "scene_id": row["scene_id"],
            "category": row["category"], "source": row["source"],
            "reference_action": row["reference_action"]["action"],
            "predicted_action": prediction.get("action") if valid else None,
            "parseable_json": isinstance(prediction, dict), "valid_o1_action": valid,
            "response": response, "prediction": prediction, "error": error,
        })
    summary = {**summarize(results), "split": args.split,
               "adapter": str(args.adapter.resolve()), "enable_thinking": True,
               "max_per_category": args.max_per_category, "seed": args.seed,
               "max_tokens": args.max_tokens, "temperature": args.temperature}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "results": results},
                                      ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--base-model", type=Path, default=Path("base_models/Qwen3-8B"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-per-category", type=int, default=10, help="0 evaluates all reviewed rows")
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--port", type=int, default=8814)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=.6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.gpu < 0 or not 1 <= args.port <= 65535 or args.max_tokens <= 0 or args.temperature < 0:
        p.error("invalid inference configuration")
    rows = load_rows(args.data_dir, args.split, args.max_per_category, args.seed)
    if args.dry_run:
        print(json.dumps({"split": args.split, "counts": dict(Counter(row["category"] for row in rows)),
                          "adapter": str(args.adapter.resolve())}, indent=2))
        return
    asyncio.run(run(args, rows))


if __name__ == "__main__":
    main()
