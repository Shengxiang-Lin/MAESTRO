"""Judge-only projection of the exact frozen O1 prompt.

The actual policy prompt remains unchanged. Match static text against the
recognized renderer's AST, without importing the baseline or trusting a
loose delimiter split. Unknown renderers/prompts retain the original text.
"""
from __future__ import annotations

import ast
from functools import lru_cache
from hashlib import sha1
import json
from pathlib import Path
import re

_RENDERER = Path(__file__).resolve().parents[2] / "orchestra/prompts/omnigaia.py"
_RENDERER_BLOB = "bb18e8dbec0e4f5180403ef9b101f521d1627eba"
_NAMES = ("task_type", "category", "modal_inputs", "models", "attempt",
          "max_attempts", "remaining", "question", "history", "tools",
          "sub_models", "sub_models", "sub_models", "retry_model_guidance")
_MARKERS = ("==== MODEL SELECTION GUIDE ====", "==== Progress ====",
            "==== QUESTION ====", "==== SUBTASK HISTORY ====",
            "==== AVAILABLE TOOLS (for SubAgents) ====", "==== OUTPUT FORMAT ====")
_CONSTRAINTS = (
    "Main constraints: one delegation batch is one attempt; tasks in a batch "
    "execute independently and simultaneously. Use earlier results for "
    "dependent work, retry failed/incomplete tasks as needed, and maximize "
    "safe parallel progress within the remaining budget. Process provided "
    "multimodal inputs first. Select available models/tools appropriate to "
    "the task. Complete only when evidence is sufficient; the answer field "
    "must be precise and concise (no explanation)."
)


@lru_cache(maxsize=1)
def _template_parts():
    try:
        raw = _RENDERER.read_bytes()
        if sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() != _RENDERER_BLOB:
            return None
        tree = ast.parse(raw)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == "OmniGAIAMainAgentPrompt")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == "build_prompt")
        ret = next(n for n in fn.body if isinstance(n, ast.Return))
        parts = ret.value.func.value.values
        if sum(isinstance(p, ast.FormattedValue) for p in parts) != len(_NAMES):
            return None
        return parts
    except (OSError, SyntaxError, StopIteration, AttributeError):
        return None


@lru_cache(maxsize=1)
def _pattern():
    parts = _template_parts()
    if parts is None:
        return None
    names = iter(_NAMES)
    seen, chunks = set(), []
    for i, part in enumerate(parts):
        if isinstance(part, ast.Constant) and isinstance(part.value, str):
            value = part.value
            if i == 0:
                value = value.lstrip()
            if i == len(parts) - 1:
                value = value.rstrip()
            chunks.append(re.escape(value))
        elif isinstance(part, ast.FormattedValue):
            name = next(names)
            if name in seen:
                chunks.append(f"(?P={name})")
            else:
                value = (r"\d+" if name in ("attempt", "max_attempts", "remaining")
                         else r"[^\n]*" if name in ("task_type", "category", "sub_models", "retry_model_guidance")
                         else r".*?")
                chunks.append(f"(?P<{name}>{value})")
                seen.add(name)
        else:
            return None
    return re.compile("".join(chunks), re.DOTALL)


def _compact_tools(text: str) -> str:
    """Preserve exact names, descriptions and all schema constraints."""
    if text == "No tools available.":
        return text
    blocks = re.split(r"\n\n(?=Tool Name: )", text)
    result = []
    for block in blocks:
        if not block.startswith("Tool Name: ") or "\nDescription: " not in block:
            return text
        if "\nParameters: " in block:
            head, raw = block.rsplit("\nParameters: ", 1)
            try:
                schema = json.loads(raw)
            except ValueError:
                return text
            if not isinstance(schema, dict):
                return text
            block = head + "\nParameters: " + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        result.append(block)
    packed = "\n\n".join(result)
    return packed if len(packed) < len(text) else text


def compact_visible_prompt(prompt: str) -> tuple[str, str]:
    """Return exact user/history blocks plus concise static capabilities."""
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("Judge visible prompt must be a nonempty string")
    if any(prompt.count(marker) != 1 for marker in _MARKERS):
        return prompt, "full_unknown_or_ambiguous_template"
    pattern = _pattern()
    match = pattern.fullmatch(prompt) if pattern else None
    if match is None:
        return prompt, "full_unknown_or_ambiguous_template"
    fields = match.groupdict()
    attempt, maximum, remaining = (int(fields[k]) for k in ("attempt", "max_attempts", "remaining"))
    if not 1 <= attempt <= maximum or remaining != maximum - attempt:
        return prompt, "full_unknown_or_ambiguous_template"
    if not fields["question"].strip() or not fields["history"].strip():
        return prompt, "full_unknown_or_ambiguous_template"
    try:
        aliases = ast.literal_eval(fields["sub_models"])
    except (ValueError, SyntaxError):
        return prompt, "full_unknown_or_ambiguous_template"
    if not isinstance(aliases, list) or not all(isinstance(x, str) for x in aliases):
        return prompt, "full_unknown_or_ambiguous_template"
    # The current renderer moves the model-selection guide and retry advice
    # into dynamic fields. Validate the fixed single-specialist text rather
    # than treating arbitrary content as a recognized static constraint.
    if len(aliases) == 1:
        expected = f"Available SubAgent model: {aliases[0]}\nUse this model for every delegated subtask."
        if fields["models"] != expected or fields["retry_model_guidance"] != "":
            return prompt, "full_unknown_or_ambiguous_template"
    else:
        if fields["retry_model_guidance"] != ", or switching to a more capable model":
            return prompt, "full_unknown_or_ambiguous_template"
        # Preserve the complete multi-model selection guide verbatim; its
        # price rows are dynamic and are not summarized by the projection.
    compact = "\n\n".join(x for x in (
        _CONSTRAINTS,
        fields["task_type"], fields["category"], fields["modal_inputs"],
        "Available models: " + fields["sub_models"] + "\n" + fields["models"],
        f"Attempt {attempt}/{maximum}; remaining {remaining} attempts.",
        "==== QUESTION ====\n" + fields["question"],
        "==== SUBTASK HISTORY ====\n" + fields["history"],
        "==== AVAILABLE TOOLS (for SubAgents) ====\n" + _compact_tools(fields["tools"]),
    ) if x)
    if len(compact) >= len(prompt):
        return prompt, "full_no_size_benefit"
    return compact, "compact_o1_v1"
