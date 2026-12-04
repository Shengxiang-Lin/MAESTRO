"""Check production O1 configuration and, optionally, actual tokenized SFT data.

The synthetic observation content is deliberately different from real resources.
This audit verifies the configured policy interface, not model accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[2]


def configuration_contract(root=ROOT):
    root = Path(root)
    def load(path):
        return yaml.safe_load((root / path).read_text(encoding="utf-8"))
    configs = [load("environment/configs/" + name + ".yaml")["generation"]
               for name in ("trajectory_synthesis", "goal_preserving", "goal_disrupting")]
    eval_root = "baseline/orchestra-o1/config/omnigaia/final/"
    names = ("orchestra_o1_omnigaia_qwen3_8b_qwen37_flash",
             "orchestra_o1_omnigaia_maestro_stage1_qwen37_flash",
             "orchestra_o1_omnigaia_maestro_grpo_qwen37_flash")
    evaluations = [load(eval_root + name + ".yaml") for name in names]
    budget = configs[0]["max_attempts"]
    evaluation_budget = evaluations[0]["max_attempts"]
    sub_models = evaluations[0]["sub_models"]
    if (len(sub_models) != 1 or any(
            e["max_attempts"] != evaluation_budget or e["sub_models"] != sub_models for e in evaluations)
            or any(c.get("max_attempts", c.get("max_rounds")) != budget
                   or c["sub_model"] != configs[0]["sub_model"] or c["model_alias"] != "model_1"
                   for c in configs)):
        raise ValueError("o1_environment_evaluation_contract_mismatch")
    # Training horizon is intentionally independent of the fixed evaluation horizon.
    # A single masked specialist has no model-selection pricing signal.
    registry = load("config/model_config.yaml")["models"]
    models = [registry[e["main_model"]] for e in evaluations]
    keys = ("max_model_len", "max_completion_tokens", "temperature", "top_p", "reasoning_parser")
    expected = {k: models[0][k] for k in keys}
    for m in models:
        if ({k: m[k] for k in keys} != expected or m["reasoning_parser"] != "qwen3"
                or m.get("extra_body", {}).get("chat_template_kwargs", {}).get("enable_thinking") is not True):
            raise ValueError("o1_inference_contract_mismatch")
    if not 0 < expected["max_completion_tokens"] < expected["max_model_len"]:
        raise ValueError("invalid_o1_token_budget")
    training = load("train_maestro/evidence/aligned_pilot_20.yaml")["training"]
    if training["max_length"] > expected["max_model_len"] or training["skip_overlong"] is not True:
        raise ValueError("invalid_pilot_training_length_contract")
    return {"max_attempts": budget, "evaluation_max_attempts": evaluation_budget,
            "round_budget_equal": budget == evaluation_budget,
            "sub_model": configs[0]["sub_model"], "evaluation_sub_model": sub_models[0],
            "single_specialist_pricing_visible": False, "model_alias": "model_1",
            "context_tokens": expected["max_model_len"], "completion_tokens": expected["max_completion_tokens"],
            "prompt_reserve_tokens": expected["max_model_len"] - expected["max_completion_tokens"],
            "training_max_length": training["max_length"], "thinking_enabled": True,
            "reasoning_parser": expected["reasoning_parser"], "temperature": expected["temperature"],
            "top_p": expected["top_p"]}


def check_prompt(row, contract):
    prompt = row["prompt"]
    if (not isinstance(prompt, list) or len(prompt) != 1 or set(prompt[0]) != {"role", "content"}
            or prompt[0]["role"] != "user" or not isinstance(prompt[0]["content"], str)):
        raise ValueError("invalid_o1_user_message:" + row["decision_id"])
    # Check template pricing only, never legitimate prices in question/evidence.
    prefix = prompt[0]["content"].split("==== Progress ====", 1)[0]
    if "| Model | Input $/1K | Output $/1K |" in prefix:
        raise ValueError("legacy_o1_pricing_table:" + row["decision_id"])
    # Check the actual progress section, not an occurrence embedded in evidence.
    matches = re.findall(r"^==== Progress ====\s*\n\[Attempt (\d+)/(\d+)\] Remaining (\d+) attempts", prompt[0]["content"], re.M)
    if len(matches) != 1:
        raise ValueError("invalid_o1_progress:" + row["decision_id"])
    rnd, budget, remaining = map(int, matches[0])
    if not 1 <= rnd <= budget == contract["max_attempts"] or remaining != budget - rnd:
        raise ValueError("o1_progress_budget_mismatch:" + row["decision_id"])
    if "decision_round" in row and row["decision_round"] != rnd:
        raise ValueError("o1_progress_round_mismatch:" + row["decision_id"])
    return rnd


def token_audit(rows, tokenizer, contract):
    from train_maestro.evidence.continuation import tokenize_response
    from math import ceil
    lengths = {k: [] for k in ("prompt", "thinking", "action", "total")}
    before, kept, reserve, completion = Counter(), Counter(), Counter(), Counter()
    for row in rows:
        check_prompt(row, contract)
        t = tokenize_response(tokenizer, row)
        key = "/".join((row["source"], row["state_type"], row["action"]["action"], row.get("scenario") or "none"))
        n, start, boundary = len(t["ids"]), t["start"], t["boundary"]
        before[key] += 1
        if n <= contract["training_max_length"]:
            kept[key] += 1
        if start > contract["prompt_reserve_tokens"]:
            reserve[key] += 1
        if n - start > contract["completion_tokens"]:
            completion[key] += 1
        for name, length in zip(lengths, (start, boundary-start, n-boundary, n)):
            lengths[name].append(length)
    def stats(values):
        values = sorted(values)
        return {name: values[ceil(q*len(values))-1] for name,q in (("p50",.5),("p95",.95),("max",1))} if values else {}
    return {"count": len(rows), "before": dict(before), "after_training_length_filter": dict(kept),
            "excluded_by_training_length": dict(before-kept), "lost_strata": sorted(set(before)-set(kept)),
            "exceeds_full_completion_reserve": dict(reserve), "exceeds_completion_budget": dict(completion),
            "token_lengths": {k: stats(v) for k,v in lengths.items()}}


def live_token_parity(rows, tokenizer, contract, *, base_url, model, limit=6):
    """Compare the server's chat-template token IDs to native SFT prefix IDs."""
    from urllib.request import Request, urlopen
    import os
    from train_maestro.evidence.continuation import tokenize_response
    if limit < 1:
        raise ValueError("invalid_live_sample_limit")
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    headers = {"Content-Type": "application/json"}
    if os.environ.get("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
    def request(path, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        with urlopen(Request(base + path, data=data, headers=headers), timeout=30) as response:
            return json.load(response)
    cards = [c for c in request("/v1/models")["data"] if c["id"] == model]
    if len(cards) != 1:
        raise ValueError("live_served_model_not_found:" + model)
    limit_reported = cards[0].get("max_model_len")
    if limit_reported is not None and limit_reported != contract["context_tokens"]:
        raise ValueError("live_context_budget_mismatch")
    seen, checked = set(), []
    for row in rows:
        key = (row["source"], row["state_type"], row["action"]["action"], row.get("scenario"))
        if key in seen:
            continue
        seen.add(key)
        check_prompt(row, contract)
        t = tokenize_response(tokenizer, row)
        actual = request("/tokenize", {"model": model, "messages": row["prompt"],
                         "add_generation_prompt": True, "chat_template_kwargs": {"enable_thinking": True}})
        expected = t["ids"][:t["start"]]
        if actual.get("tokens") != expected:
            raise ValueError("live_chat_template_token_mismatch:" + row["decision_id"])
        checked.append({"decision_id": row["decision_id"], "stratum": list(key), "tokens": len(expected)})
        if len(checked) >= limit:
            break
    if not checked:
        raise ValueError("live_token_parity_no_samples")
    return {"model": model, "context_tokens_reported": limit_reported,
            "exact_token_parity": True, "samples": checked,
            "limits": "Sampled chat input IDs only; does not measure generated action accuracy or validate the live reasoning parser."}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sft-dir", type=Path)
    p.add_argument("--tokenizer", help="Local base-model tokenizer path (no network download)")
    p.add_argument("--vllm-url", help="Optional running vLLM server URL, e.g. http://127.0.0.1:8803")
    p.add_argument("--served-model")
    p.add_argument("--live-samples", type=int, default=6)
    p.add_argument("--output", type=Path, help="Save full JSON and print compact summary")
    args = p.parse_args(argv)
    if bool(args.vllm_url) != bool(args.served_model) or (args.vllm_url and not args.sft_dir):
        p.error("live parity requires --vllm-url, --served-model, --sft-dir and --tokenizer")
    result = configuration_contract()
    if bool(args.sft_dir) != bool(args.tokenizer):
        p.error("--sft-dir and --tokenizer must be supplied together")
    if args.sft_dir:
        from transformers import AutoTokenizer
        from train_maestro.evidence.data import verify_dataset
        from environment.persistence import read_jsonl
        verify_dataset(args.sft_dir)
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        result["sft"] = {s: token_audit(read_jsonl(args.sft_dir / (s+".jsonl")), tokenizer, result)
                         for s in ("train","val","test")}
        if args.vllm_url:
            result["live"] = live_token_parity(read_jsonl(args.sft_dir / "train.jsonl"), tokenizer, result,
                                                base_url=args.vllm_url, model=args.served_model,
                                                limit=args.live_samples)
    result["limits"] = "Configured policy contract, optional local tokenizer and sampled live input parity. Actual generation quality and real observation distribution remain empirical."
    from environment.console import emit_report
    emit_report("Input Contract", result, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
