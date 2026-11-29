"""Exact native Qwen continuation tokenization and response boundaries."""
from __future__ import annotations
import json
from dataset.tokenization import extract_token_ids
from .grounding import valid_implication

def common_prefix(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))

def continuation_tokens(tokenizer, prepared, current, evidence_tokens):
    """Score transition and closure/action separately, never mask a prompt token.
    The boundary-straddling BPE token belongs to the later segment. The existing
    CER evidence score is computed separately, unchanged, on its exact prefix.
    """
    rendered, prefix, opening = prepared
    parts = [current["task_impact"], current["decision_readiness"]]
    if not all(valid_implication(t) for t in parts):
        raise ValueError("invalid public transition supervision")
    text = rendered + opening + current["implication"].strip() + "\n\n" + " ".join(t.strip() for t in parts)
    def encode(s):
        return extract_token_ids(tokenizer(s, add_special_tokens=False))
    transition = encode(text)
    start = common_prefix(evidence_tokens, transition)
    if transition[:len(prefix)] != prefix or not len(prefix) < start < len(transition):
        raise ValueError("invalid evidence/transition token boundary")
    if tokenizer.eos_token_id in transition[len(prefix):]:
        raise ValueError("EOS inside partial transition")
    action = current["continuation_action"]
    if action is None:
        return {"ids": transition, "start": start, "generation_start": len(transition), "closure": None}
    if not isinstance(action, dict) or set(action) != {"action", "reasoning", "params"}:
        raise ValueError("invalid continuation action")
    payload = json.dumps(action, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if any(tag in payload for tag in ("<think>", "</think>", "<|")):
        raise ValueError("control token in continuation JSON")
    close = encode("</think>")
    end = encode("<|im_end|>")
    if len(close) != 1 or len(end) != 1 or close == end or tokenizer.convert_tokens_to_ids("</think>") != close[0] or tokenizer.convert_tokens_to_ids("<|im_end|>") != end[0]:
        raise ValueError("unsupported native Qwen response delimiters")
    full = encode(text + "\n</think>\n\n" + payload + "<|im_end|>")
    boundary = common_prefix(transition, full)
    start = common_prefix(evidence_tokens, full)
    if full[:len(prefix)] != prefix or not len(prefix) < start < boundary < len(full):
        raise ValueError("invalid generation token boundary")
    if full[-1] != end[0] or full[boundary:].count(close[0]) != 1 or full[boundary:].count(end[0]) != 1:
        raise ValueError("missing native Thinking closure or assistant terminator")
    return {"ids": full, "start": start, "generation_start": boundary, "closure": full.index(close[0], boundary)}

def validate_cached_continuation(item):
    c = item.get("continuation")
    if c is None:
        return
    if not isinstance(c, dict) or set(c) != {"ids", "start", "generation_start", "closure"}:
        raise ValueError("invalid cached continuation")
    ids, start, boundary = c["ids"], c["start"], c["generation_start"]
    supported, prefix = item["candidates"]["supported"]
    if (not isinstance(ids, list) or type(start) is not int or type(boundary) is not int
            or not prefix < start < boundary <= len(ids)
            or common_prefix(ids, supported) != start
            or (boundary == len(ids) and c["closure"] is not None)
            or (boundary < len(ids) and (type(c["closure"]) is not int or not boundary <= c["closure"] < len(ids)-1))):
        raise ValueError("invalid cached continuation spans")
