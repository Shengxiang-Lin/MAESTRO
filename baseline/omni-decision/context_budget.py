"""Local-model transport budget; never truncate evidence or change a verdict."""
from functools import lru_cache
from pathlib import Path
from collections.abc import Mapping
from numbers import Integral
import os


class ContextBudgetError(ValueError):
    pass


def count_token_ids(encoded):
    """Count one prompt, not BatchEncoding fields or a tensor's batch axis."""
    if isinstance(encoded, Mapping):
        if "input_ids" not in encoded:
            raise ContextBudgetError("tokenizer result has no input_ids")
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if not isinstance(encoded, (list, tuple)):
        raise ContextBudgetError("unsupported tokenizer token-ID representation")
    if encoded and isinstance(encoded[0], (list, tuple)):
        if len(encoded) != 1:
            raise ContextBudgetError("expected one prompt, received multiple token sequences")
        encoded = encoded[0]
    if not all(isinstance(token, Integral) for token in encoded):
        raise ContextBudgetError("tokenizer input_ids must contain integer token IDs")
    return len(encoded)


@lru_cache(maxsize=4)
def load_tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


class BudgetedLLM:
    def __init__(self, llm, *, tokenizer=None, context_tokens=None):
        self.inner = llm
        cfg = getattr(llm, "config", None)
        self.enabled = tokenizer is not None or getattr(cfg, "backend", None) == "vllm"
        self.tokenizer = tokenizer
        self.context_tokens = context_tokens
        self.output_reserve = min(getattr(llm, "max_completion_tokens", None) or 4096, 4096)
        if self.enabled and tokenizer is None:
            from base.engine.async_llm import LLMsConfig
            raw = LLMsConfig.default().configs.get(cfg.model, {})
            root = Path(__file__).resolve().parents[2]
            path = os.path.expandvars(str(raw.get("model_path", "")))
            if not path or "$" in path or not Path(path).exists():
                if cfg.model == "qwen3-8b-local":
                    path = os.environ.get("QWEN3_8B_MODEL_PATH", str(root / "base_models/Qwen3-8B"))
            self.tokenizer = load_tokenizer(path)
            self.context_tokens = context_tokens or int(raw.get("max_model_len", 16384))

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def count(self, prompt):
        if not self.enabled:
            return 0
        messages = []
        system = getattr(self.inner, "sys_msg", None)
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        cfg = getattr(self.inner, "config", None)
        kwargs = (getattr(cfg, "extra_body", None) or {}).get("chat_template_kwargs", {})
        return count_token_ids(self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, **kwargs))

    def fits(self, prompt, *, retry_margin=512):
        return (not self.enabled or self.count(prompt) + self.output_reserve
                + retry_margin + 32 <= self.context_tokens)

    async def __call__(self, prompt, **kwargs):
        if not self.enabled:
            return await self.inner(prompt, **kwargs)
        count = self.count(prompt)
        remaining = self.context_tokens - count - 32
        if remaining < self.output_reserve:
            raise ContextBudgetError(f"prompt={count}, context={self.context_tokens}, "
                                     f"required output reserve={self.output_reserve}")
        requested = kwargs.get("max_tokens") or getattr(self.inner, "max_completion_tokens", None)
        kwargs["max_tokens"] = min(requested or remaining, remaining)
        return await self.inner(prompt, **kwargs)


def ensure_fits(llm, prompt):
    if hasattr(llm, "fits") and not llm.fits(prompt):
        raise ContextBudgetError("full critic request plus retry/output reserve exceeds context")
