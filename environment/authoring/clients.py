"""Shared LLM transport for independently reviewed generation contexts.

This intentionally does NOT merge report/Main/tasks prompts, Guards or
review verdicts. An Author and an independent Critic are always separate
requests, and the domain stage determines the acceptance contract.
"""
from __future__ import annotations

import os

def review_clients(*, api_base: str, author_model: str,
                   critic_model: str | None = None,
                   api_key_env: str | None = None,
                   critic_api_base: str | None = None,
                   critic_api_key_env: str | None = None,
                   temperature: float = 0.1,
                   author_max_tokens: int = 2800,
                   critic_max_tokens: int = 1200,
                   timeout: int = 180,
                   critic_temperature: float = 0.0,
                   author_top_p: float | None = None,
                   critic_top_p: float | None = None,
                   author_enable_thinking: bool | None = None,
                   critic_enable_thinking: bool | None = None) -> tuple:
    from environment.task_construction.authoring.backend import OpenAICompatibleBackend
    if not api_base or not author_model:
        raise ValueError("review_clients_missing_api_base_or_model")
    key = os.getenv(api_key_env) if api_key_env else None
    critic_key = (
        os.getenv(critic_api_key_env)
        if critic_api_key_env else key
    )
    author = OpenAICompatibleBackend(
        base_url=api_base, model=author_model, api_key=key,
        temperature=temperature, top_p=author_top_p,
        max_tokens=author_max_tokens, timeout=timeout, transport_retries=1,
        enable_thinking=author_enable_thinking,
    )
    critic = OpenAICompatibleBackend(
        base_url=critic_api_base or api_base,
        model=critic_model or author_model, api_key=critic_key,
        temperature=critic_temperature, top_p=critic_top_p,
        max_tokens=critic_max_tokens, timeout=timeout, transport_retries=1,
        enable_thinking=critic_enable_thinking,
    )
    return author, critic


def generation_settings(client):
    """Serializable generation policy; never include credentials or raw responses."""
    if client is None:
        return None
    values = {key: getattr(client, key, None) for key in (
        "model", "max_tokens", "enable_thinking", "temperature", "top_p",
        "timeout", "transport_retries", "json_mode",
    )}
    return {key: value for key, value in values.items()
            if value is None or type(value) in (str, int, float, bool)}


def validate_generation_options(data, *, prefix=""):
    for role in ("author", "critic"):
        key = prefix + role + "_enable_thinking"
        if key in data and data[key] is not None and type(data[key]) is not bool:
            raise ValueError("invalid_" + key)
        key = prefix + role + "_max_tokens"
        if key in data and (type(data[key]) is not int or data[key] < 1):
            raise ValueError("invalid_" + key)
