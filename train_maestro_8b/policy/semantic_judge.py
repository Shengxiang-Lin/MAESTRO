"""Concurrent HTTP transport for the environment-grounded Global Judge."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import threading
import time

import requests


class JudgeRequestError(RuntimeError):
    """Exhausted external Judge retries; not an error in candidate alignment."""


class SemanticJudge:
    """Concurrent OpenAI-compatible HTTP judge with optional persistent cache."""

    def __init__(self, *, model: str, base_url: str, api_key_env: str,
                 workers: int = 4, timeout: float = 90.0, retries: int = 2,
                 cache_path: str | None = None, enable_thinking: bool = False,
                 rubric_version: str, system_rubric: str,
                 response_parser, user_payload):
        if not model or not base_url.startswith(("https://", "http://")):
            raise ValueError("Judge model and HTTP(S) endpoint are required")
        if type(workers) is not int or workers < 1 or timeout <= 0 or retries < 0:
            raise ValueError("Invalid Judge concurrency/timeout/retry configuration")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.workers = workers
        self.timeout = timeout
        self.retries = retries
        self.enable_thinking = bool(enable_thinking)
        self.rubric_version = rubric_version
        self.system_rubric = system_rubric
        self.response_parser = response_parser
        self.user_payload = user_payload
        self.api_key = os.environ.get(api_key_env)
        if not self.api_key:
            raise ValueError(f"Judge requires API key environment variable: {api_key_env}")
        self.cache_path = Path(cache_path) if cache_path else None
        self.usage_path = self.cache_path.with_suffix(".usage.jsonl") if self.cache_path else None
        self._lock = threading.Lock()
        self._cache = {}
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            if self.cache_path.exists():
                with self.cache_path.open(encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        entry = json.loads(line)
                        if entry.get("schema") != self.rubric_version:
                            raise ValueError("Incompatible judge cache schema; use a fresh version-specific cache path")
                        self._cache[entry["key"]] = entry["result"]

    @classmethod
    def from_registry(cls, *, registry_path: str, model: str,
                      api_key_env: str, **kwargs):
        import yaml
        with Path(registry_path).open(encoding="utf-8") as file:
            registry = yaml.safe_load(file)
        entry = registry.get("models", {}).get(model)
        if not isinstance(entry, dict) or entry.get("backend") != "api" or entry.get("api_type") != "openai":
            raise ValueError(f"Judge model {model!r} is not an OpenAI-compatible API model")
        return cls(model=model, base_url=entry["base_url"],
                   api_key_env=api_key_env, **kwargs)

    def _key(self, prompt: str, candidate: str) -> str:
        payload = json.dumps(
            [self.rubric_version, self.model, self.base_url, prompt, candidate],
            ensure_ascii=False, separators=(",", ":"),
        )
        return sha256(payload.encode("utf-8")).hexdigest()

    def _record_usage(self, *, body, key, attempt, started, status, usage):
        if self.usage_path is None:
            return
        usage = usage if isinstance(usage, dict) else {}
        details = usage.get("prompt_tokens_details")
        details = details if isinstance(details, dict) else {}
        def count(value):
            return value if type(value) is int and value >= 0 else None
        record = {
            "rubric_version": self.rubric_version,
            "model": self.model, "request_key": key,
            "attempt": attempt + 1, "status": status,
            "latency_seconds": round(time.monotonic() - started, 3),
            "system_chars": len(body["messages"][0]["content"]),
            "user_chars": len(body["messages"][1]["content"]),
            "prompt_tokens": count(usage.get("prompt_tokens")),
            "completion_tokens": count(usage.get("completion_tokens")),
            "total_tokens": count(usage.get("total_tokens")),
            "cached_prompt_tokens": count(details.get("cached_tokens")),
        }
        with self._lock, self.usage_path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    def _request(self, prompt: str, candidate: str) -> dict:
        # Do not interpolate private row fields into the Judge input.
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_rubric},
                {"role": "user", "content": json.dumps(
                    self.user_payload(prompt, candidate), ensure_ascii=False, separators=(",", ":"),
                )},
            ],
            "temperature": 0.0,
            "max_tokens": 1536,
            "enable_thinking": self.enable_thinking,
        }
        last_error = None
        key = self._key(prompt, candidate)
        for attempt in range(self.retries + 1):
            started = time.monotonic()
            status, usage = "error", None
            try:
                response = requests.post(
                    self.base_url + "/chat/completions",
                    headers={
                        "Authorization": "Bearer " + self.api_key,
                        "Content-Type": "application/json",
                    },
                    json=body, timeout=self.timeout,
                )
                response.raise_for_status()
                payload = response.json()
                usage = payload.get("usage") if isinstance(payload, dict) else None
                content = payload["choices"][0]["message"]["content"]
                result = self.response_parser(content)
                status = "success"
                return result
            except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
                last_error = exc
                status = type(exc).__name__
            finally:
                self._record_usage(body=body, key=key, attempt=attempt,
                                   started=started, status=status, usage=usage)
            if attempt < self.retries:
                time.sleep(min(2 ** attempt, 4))
        raise JudgeRequestError(
            f"Semantic Judge failed after {self.retries + 1} attempts "
            f"({type(last_error).__name__}); refusing to invent a reward"
        ) from last_error

    def score_many(self, prompt: str, candidates: list[str]) -> list[dict]:
        """Score unique uncached candidates concurrently; preserve original order."""
        if not isinstance(prompt, str) or any(not isinstance(c, str) for c in candidates):
            raise ValueError("Judge input must contain strings")
        if not candidates:
            return []
        keys = [self._key(prompt, c) for c in candidates]
        unique = {}
        for key, candidate in zip(keys, candidates):
            if key not in self._cache:
                unique.setdefault(key, candidate)
        if unique:
            tasks = list(unique.items())
            def score(item):
                key, candidate = item
                return key, self._request(prompt, candidate)
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                completed = list(pool.map(score, tasks))
            # Persist only after every request has succeeded.
            with self._lock:
                if self.cache_path:
                    with self.cache_path.open("a", encoding="utf-8") as out:
                        for key, result in completed:
                            out.write(json.dumps({
                                "schema": self.rubric_version, "key": key, "result": result,
                            }, ensure_ascii=False) + "\n")
                self._cache.update(completed)
        return [{**self._cache[key], "cached": key not in unique} for key in keys]
