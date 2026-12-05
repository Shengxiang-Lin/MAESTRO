"""Read-only readiness check for a fresh configuration-driven batch."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
import sys
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from environment.task_construction.config import (
    load_config as load_tasks, args_from_config,
)
from environment.task_construction.grounding.yago import _files
from environment.trajectory_synthesis.config import load_config as load_canonical
from environment.evidence_intervention.config import (
    load_config as load_intervention, PRESERVING_CONFIG, DEFAULT_CONFIG,
)


def model_requirements(tasks, canonical, interventions):
    """Resolve roles exactly as the shared Author/Critic transport does."""
    requirements = defaultdict(set)

    def add(role, base, model, key_env):
        if not base or not model:
            raise ValueError("missing_model_configuration:" + role)
        requirements[(base, key_env)].add((role, model))

    def pair(role, base, model, key_env, critic_base=None,
             critic_model=None, critic_key_env=None):
        add(role + "/author", base, model, key_env)
        add(role + "/critic", critic_base or base, critic_model or model,
            critic_key_env or key_env)

    for role in ("scenario", "question"):
        model = getattr(tasks, role + "_model")
        if role == "scenario" and not model:
            continue
        pair("tasks/" + role, getattr(tasks, role + "_api_base"), model,
             getattr(tasks, role + "_api_key_env"),
             getattr(tasks, role + "_critic_api_base"),
             getattr(tasks, role + "_critic_model"),
             getattr(tasks, role + "_critic_api_key_env"))

    pair("canonical", canonical["api_base"], canonical["author_model"],
         canonical["api_key_env"], critic_model=canonical["critic_model"])
    for cfg in interventions:
        for prefix, role in (("", "main"), ("report_", "subagent")):
            pair(cfg["impact_partition"] + "/" + role,
                 cfg[prefix + "author_api_base"], cfg[prefix + "author_model"],
                 cfg[prefix + "api_key_env"], cfg[prefix + "critic_api_base"],
                 cfg[prefix + "critic_model"])
    return requirements


def listed_models(base, key_env, *, timeout=10):
    """Check advertised model identifiers without a generation request."""
    base = base.rstrip("/")
    if base.endswith("/chat/completions"):
        base = base.removesuffix("/chat/completions")
    parsed = urlsplit(base)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("invalid_model_endpoint")
    headers = {"Accept": "application/json"}
    if key_env:
        key = os.getenv(key_env)
        if not key:
            raise ValueError("configured_api_key_missing")
        headers["Authorization"] = "Bearer " + key
    request = Request(base + "/models", headers=headers)
    with urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("invalid_model_inventory")
    return {row["id"] for row in rows if isinstance(row, dict)
            and isinstance(row.get("id"), str)}


def check_services(requirements, *, probe=listed_models):
    errors = []
    for (base, key_env), roles in sorted(requirements.items(), key=lambda x: str(x[0])):
        labels = ", ".join(sorted(role for role, _ in roles))
        try:
            available = probe(base, key_env)
        except Exception as exc:
            # Do not echo raw endpoints, tokens, or response bodies.
            errors.append(f"model_service_unavailable: {labels} ({type(exc).__name__})")
            continue
        for role, model in sorted(roles):
            if model not in available:
                errors.append(f"model_not_advertised: {role}: {model}")
    return errors


def check_yago(path):
    sources = _files(path)
    if not sources:
        raise FileNotFoundError("no_yago_source_files")
    for source in sources:
        with source.open("rb") as stream:
            if not stream.read(1):
                raise ValueError("empty_yago_source")
    return len(sources)


def run(*, questions, capacity_only=False):
    tasks = args_from_config(load_tasks(), target=questions)
    canonical = load_canonical()
    banks = []
    for expected, path in (("goal_preserving", PRESERVING_CONFIG),
                           ("goal_disrupting", DEFAULT_CONFIG)):
        cfg = load_intervention(path)
        if cfg["impact_partition"] != expected:
            raise ValueError("intervention_config_partition_mismatch:" + expected)
        if not capacity_only:
            if cfg["mode"] != "llm" or cfg["capacity_only"]:
                raise ValueError("production_requires_llm_interventions:" + expected)
            banks.append(cfg)
    source_count = check_yago(tasks.knowledge_yago)
    requirements = model_requirements(tasks, canonical, banks)
    errors = check_services(requirements)
    return {"status": "fail" if errors else "pass",
            "yago_source_files": source_count, "model_services": len(requirements),
            "capacity_only": capacity_only, "errors": errors}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", required=True, type=int)
    parser.add_argument("--capacity-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = run(questions=args.questions, capacity_only=args.capacity_only)
    except (OSError, ValueError, KeyError) as exc:
        print(f"[MAESTRO | Preflight] FAIL: {exc}", file=sys.stderr)
        return 1
    print("[MAESTRO | Preflight] " + report["status"].upper()
          + f" | YAGO files={report['yago_source_files']}"
          + f" | model services={report['model_services']}")
    for error in report["errors"]:
        print("  ERROR " + error, file=sys.stderr)
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
