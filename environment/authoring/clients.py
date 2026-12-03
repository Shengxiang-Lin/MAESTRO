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
                   critic_top_p: float | None = None) -> tuple:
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
    )
    critic = OpenAICompatibleBackend(
        base_url=critic_api_base or api_base,
        model=critic_model or author_model, api_key=critic_key,
        temperature=critic_temperature, top_p=critic_top_p,
        max_tokens=critic_max_tokens, timeout=timeout, transport_retries=1,
    )
    return author, critic
