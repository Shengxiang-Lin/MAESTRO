"""Native Qwen response tokenization: one prompt, two supervised spans."""
from dataset.tokenization import extract_token_ids
from .data import original_prompt, safe_target, action_text


def tokenize_response(tokenizer, row):
    prompt = original_prompt(row)
    thinking = row["thinking"]
    action = action_text(row["action"])
    if not safe_target(thinking) or not safe_target(action):
        raise ValueError("unsafe_sft_target")
    kwargs = dict(add_generation_prompt=True, enable_thinking=True)
    rendered = tokenizer.apply_chat_template(prompt, tokenize=False, **kwargs)
    prefix = extract_token_ids(tokenizer.apply_chat_template(prompt, tokenize=True, **kwargs))
    tail = rendered.rstrip()
    if tail.endswith("<think>"):
        opening = "" if rendered.endswith("\n") else "\n"
    elif tail.endswith("<|im_start|>assistant"):
        opening = "<think>\n"
    else:
        raise ValueError("unsupported_native_thinking_prefix")
    def encode(text):
        return extract_token_ids(tokenizer(text, add_special_tokens=False))
    close, end = encode("</think>"), encode("<|im_end|>")
    if (len(close) != 1 or len(end) != 1 or close == end
            or tokenizer.convert_tokens_to_ids("</think>") != close[0]
            or tokenizer.convert_tokens_to_ids("<|im_end|>") != end[0]):
        raise ValueError("unsupported_native_response_delimiters")
    ids = encode(rendered + opening + thinking.strip() + "\n</think>\n\n" + action + "<|im_end|>")
    start = len(prefix)
    if ids[:start] != prefix or ids[start:].count(close[0]) != 1 or ids[start:].count(end[0]) != 1 or ids[-1:] != end:
        raise ValueError("nonexact_sft_response_boundary")
    # Closing Thinking belongs to Reasoning; assistant termination to Action.
    boundary = ids.index(close[0], start) + 1
    if not 0 < start < boundary < len(ids)-1:
        raise ValueError("empty_sft_span")
    return {"ids": ids, "start": start, "boundary": boundary,
            "decision_id": row["decision_id"], "source": row["source"],
            "scenario": row["scenario"] or row["state_type"],
            "state_type": row["state_type"], "action_type": row["action"]["action"]}


def validate_cached_response(item):
    if (not isinstance(item, dict)
            or set(item) != {"ids", "start", "boundary", "decision_id", "source",
                             "scenario", "state_type", "action_type"}
            or not isinstance(item["ids"], list)
            or not all(type(v) is int and v >= 0 for v in item["ids"])
            or type(item["start"]) is not int or type(item["boundary"]) is not int
            or not 0 < item["start"] < item["boundary"] < len(item["ids"])-1):
        raise ValueError("invalid_cached_sft_response")
    return item
