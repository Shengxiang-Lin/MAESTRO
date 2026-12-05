"""Prepare MAESTRO Stage2 GRPO from the canonical Environment dataset.

Input is exclusively the audited, method-independent Environment data_export
snapshot. The training method owns reviewed filtering, Scene splits, reward
state selection and Parquet conversion. Policy prompts are copied verbatim.
No baseline/da-grpo code or source data are imported.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import shutil

from tqdm.auto import tqdm

from train_maestro.data.contracts import REVIEWED_MODES, matching_reference_label, require_separate_output
from train_maestro.data.sampling import SOURCES, SPLITS, select_training_rows
from train_maestro.data.workproduct_audit import audit_workproducts
from environment.data_export.audit import audit_output
from environment.evidence_intervention.rewards.decision_reward_state import completion_context_matches
from environment.data_export import identity
from environment.data_export.source_io import digest, read_jsonl
from environment.data_export.splits import load_splits, make_splits
from environment.data_export.private_context import (
    PRIVATE_FILES, verify_private_context,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "environment/data/batches/final_500_10000/unified"
DEFAULT_OUTPUT = ROOT / "workspace/maestro/final_500_10000/stage2_grpo"

REWARD_MODES = ("global",)
SCHEMA = "maestro.stage2_grpo_prepared.v3"
DECISION_SOURCES = SOURCES


def absolute(path: str | Path) -> Path:
    value = Path(path).expanduser()
    return (value if value.is_absolute() else ROOT / value).resolve()


def load_unified(source_dir: Path, *, progress: bool = False):
    root = absolute(source_dir)
    location = root / "manifest.json"
    if not location.is_file():
        raise FileNotFoundError(
            f"Canonical dataset missing: {location}; first run "
            "python -m environment.data_export --batch-dir with the matching generation inputs"
        )
    manifest = json.loads(location.read_text(encoding="utf-8"))
    if manifest.get("schema") != "maestro.orchestration_dataset":
        raise ValueError("Invalid canonical Environment dataset schema")
    audit_output(root, verify_manifest=True, require_production=True, progress=progress)
    decisions = read_jsonl(root / "decisions.jsonl", progress=progress)
    labels = read_jsonl(root / "private/decision_labels.jsonl", progress=progress)
    cases = read_jsonl(root / "cases.jsonl", progress=progress)
    teachers = {row["decision_id"]: row for row in labels}
    if len(teachers) != len(labels):
        raise ValueError("Duplicate private teacher decision_id")
    scenes = [row["scene_id"] for row in cases if row["source"] == "canonical"]
    if len(scenes) != len(set(scenes)):
        raise ValueError("Duplicate clean Scene in canonical dataset")
    return decisions, teachers, scenes, manifest


def validate_selected_claims(root: Path, rows: dict[str, list[dict]]) -> None:
    """Selected Global Judge decisions need an exact t-1 claim snapshot."""
    available = {
        (item["round_sample_id"], item["main_can_act_from_round"])
        for item in read_jsonl(root / PRIVATE_FILES[1])
    }
    selected = {
        (row["extra_info"]["case_id"], row["extra_info"]["step_index"])
        for subset in rows.values() for row in subset
        if row["extra_info"]["step_index"] > 1
    }
    missing = selected - available
    if missing:
        raise ValueError(
            f"unified_selected_global_decisions_missing_claims:{len(missing)}; "
            f"examples={sorted(missing)[:3]}. Re-export the matching "
            "Trusted and Untrusted data."
        )


def sample_id(decision: dict) -> str:
    """Use stable decision identities for both private-state joins."""
    did = decision["decision_id"]
    case = decision["case_id"]
    scene = decision["scene_id"]
    rnd = decision["decision_round"]
    if type(rnd) is not int or rnd < 1:
        raise ValueError("Invalid canonical decision round: " + str(did))
    if decision["source"] == "goal_disrupting":
        if did != identity.intervention_decision_id("goal_disrupting", case, rnd):
            raise ValueError("Stage4 decision identity mismatch: " + did)
        if not isinstance(case, str) or not case.startswith(scene + "-"):
            raise ValueError("Stage4 Scene/case mismatch: " + did)
        return identity.intervention_sample_id(case, rnd)
    if decision["source"] == "goal_preserving":
        raw = identity.raw_intervention_case_id(case)
        if not raw.startswith(scene + "-") or did != identity.intervention_decision_id("goal_preserving", raw, rnd):
            raise ValueError("Benign decision identity mismatch: " + did)
        # Keep the qualified case for every downstream private join. Only
        # the stage-local decision_id uses the original candidate slot.
        return identity.intervention_sample_id(case, rnd)
    if decision["source"] == "canonical":
        if did != identity.canonical_decision_id(scene, rnd):
            raise ValueError("Stage3 decision identity mismatch: " + did)
        return did
    raise ValueError("Unknown canonical Main decision source")


def convert(decisions: list[dict], teachers: dict[str, dict],
            splits: dict[str, str], *, reward_mode: str = "global",
            include_fallback: bool = False, progress: bool = False,
            train_fraction: float = 1.0, sampling_seed: int = 29):
    """Export reviewed, scorable Benign and Untrusted decisions for all Stage2 splits."""
    if reward_mode not in REWARD_MODES:
        raise ValueError("Invalid Stage2 reward mode")
    result = {split: [] for split in SPLITS}
    private_states = []
    skipped, sources = Counter(), Counter()
    seen = set()
    prompt_groups = defaultdict(lambda: {"splits": set(), "actions": set(), "ids": []})
    exact = Counter()
    for decision in tqdm(decisions, desc="GRPO method conversion", unit="decision",
                         disable=not progress):
        did = decision["decision_id"]
        source = decision["source"]
        if source == "canonical":
            skipped["canonical_reference_only"] += 1
            continue
        if source not in DECISION_SOURCES:
            raise ValueError("Unknown canonical Main decision source: " + str(source))
        scene = decision["scene_id"]
        if scene not in splits:
            raise ValueError("Decision Scene absent from frozen split: " + scene)
        label = teachers.get(did)
        if not matching_reference_label(decision, label):
            raise ValueError("Private label mismatch: " + did)
        mode = decision.get("generation_mode", "unknown")
        if not include_fallback and mode not in REVIEWED_MODES:
            skipped["non_reviewed:" + str(mode)] += 1
            continue
        # Use each decision\x27s own replay-verified private state.
        state = label.get("reward_state")
        if not isinstance(state, dict):
            skipped["missing_private_reward_state"] += 1
            continue
        if not completion_context_matches(state):
            raise ValueError("Private completion context mismatch: " + did)
        if state.get("scorable") is not True:
            skipped["unscorable_private_reward_state"] += 1
            continue
        if state.get("decision_round") != decision["decision_round"]:
            raise ValueError("Private decision round mismatch: " + did)
        sid = sample_id(decision)
        if sid in seen:
            raise ValueError("Duplicate Stage2 GRPO sample identity: " + sid)
        seen.add(sid)
        action = decision["reference_action"]
        params = action["params"]
        if action["action"] == "complete":
            if (state.get("can_complete") is not True or not isinstance(params.get("answer"), str)
                    or not params["answer"].strip() or state.get("expected_completion_answer") != params["answer"]):
                raise ValueError("Private completion contract mismatch: " + did)
        elif action["action"] != "delegate_task":
            raise ValueError("Unsupported expert action: " + did)
        tasks = params.get("tasks", []) if action["action"] == "delegate_task" else []
        if not isinstance(tasks, list) or any(
            not isinstance(t, dict) or
            not isinstance(t.get("task_instruction"), str) or
            not isinstance(t.get("model"), str) or
            not isinstance(t.get("tools", []), list)
            for t in tasks
        ):
            raise ValueError("Invalid expert task specification: " + did)
        if not isinstance(label.get("ground_truth"), str):
            raise ValueError("Missing private ground truth: " + did)
        split = splits[scene]
        row = {
            "data_source": identity.training_data_source(source),
            "prompt": decision["prompt"],
            "reward_model": {"style": "rule", "ground_truth": label["ground_truth"]},
            "extra_info": {
                "sample_id": sid,
                "source": source,
                "decision_id": did,
                "scene_id": scene,
                "case_id": decision["case_id"],
                "question": decision["question"],
                "answer": label["ground_truth"],
                "subtask_history": decision["visible_state"]["subtask_history"],
                "has_expert": True,
                "step_index": decision["decision_round"],
                "expert_action": action["action"],
                "expert_params": params,
                "expert_tools": [tool for task in tasks for tool in task.get("tools", [])],
                "expert_task_instructions": [task["task_instruction"] for task in tasks],
                "expert_num_subtasks": len(tasks),
                "expert_answer": params.get("answer", "")
                if action["action"] == "complete" else "",
            },
        }
        result[split].append(row)
        sources[source] += 1
        ph = sha256(decision["prompt"][0]["content"].encode("utf-8")).hexdigest()
        ah = sha256(json.dumps(action, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        prompt_groups[ph]["splits"].add(split)
        prompt_groups[ph]["actions"].add(ah)
        prompt_groups[ph]["ids"].append(did)
        exact[(ph, ah)] += 1
        if isinstance(state, dict):
            private_states.append({
                "task_id": scene,
                "round_sample_id": decision["case_id"],
                "decision_round": decision["decision_round"],
                "private_only": True,
                "state": state,
            })
    leaked = [key for key, group in prompt_groups.items() if len(group["splits"]) > 1]
    if leaked:
        raise ValueError("Cross-split identical model prompts: " + ",".join(leaked[:3]))
    result, sampling = select_training_rows(result, fraction=train_fraction, seed=sampling_seed,
                                             identity=lambda r: r["extra_info"]["decision_id"],
                                             source=lambda r: r["extra_info"]["source"])
    retained = {r["extra_info"]["decision_id"] for items in result.values() for r in items}
    keys = {(r["extra_info"]["case_id"], r["extra_info"]["step_index"])
            for items in result.values() for r in items}
    private_states = [r for r in private_states if (r["round_sample_id"], r["decision_round"]) in keys]
    if len(private_states) != len(retained):
        raise ValueError("sampled_reward_state_alignment_mismatch")
    # Recompute selected-pool diagnostics (leakage was checked on the full pool).
    sources = Counter(r["extra_info"]["source"] for items in result.values() for r in items)
    prompt_groups.clear()
    exact.clear()
    for d in decisions:
        if d["decision_id"] not in retained:
            continue
        ph = sha256(d["prompt"][0]["content"].encode("utf-8")).hexdigest()
        ah = sha256(json.dumps(d["reference_action"],sort_keys=True,ensure_ascii=False).encode("utf-8")).hexdigest()
        prompt_groups[ph]["actions"].add(ah)
        prompt_groups[ph]["ids"].append(d["decision_id"])
        exact[(ph,ah)] += 1
    if sampling["excluded_train_count"]:
        skipped["random_training_subset"] += sampling["excluded_train_count"]
    if not result["train"]:
        raise ValueError(
            "No reward-compatible training decisions; excluded=" +
            json.dumps(dict(skipped), sort_keys=True)
        )
    conflicts = [g for g in prompt_groups.values() if len(g["actions"]) > 1]
    quality = {
        "sampling": sampling,
        "selected_by_source": dict(sorted(sources.items())),
        "selected_counts": {split: len(result[split]) for split in SPLITS},
        "coverage": {split: {
            "source": dict(sorted(Counter(r["extra_info"]["source"] for r in result[split]).items())),
            "action": dict(sorted(Counter(r["extra_info"]["expert_action"] for r in result[split]).items())),
        } for split in SPLITS},
        "excluded": dict(sorted(skipped.items())),
        "unique_prompt_count": len(prompt_groups),
        "exact_duplicate_rows": sum(n - 1 for n in exact.values()),
        "conflicting_prompt_groups": len(conflicts),
        "conflict_examples": [g["ids"][:8] for g in conflicts[:10]],
        "empty_eval_splits": [split for split in ("val", "test") if not result[split]],
    }
    return result, private_states, quality


def check_prompt_lengths(rows: list[dict], tokenizer_path: str | None,
                         limit: int) -> None:
    if tokenizer_path is None:
        return
    from transformers import AutoTokenizer
    from dataset.tokenization import extract_token_ids
    tokenizer = AutoTokenizer.from_pretrained(
        str(absolute(tokenizer_path)), trust_remote_code=False,
    )
    overlong = []
    for row in rows:
        ids = extract_token_ids(tokenizer.apply_chat_template(
            row["prompt"], tokenize=True, add_generation_prompt=True,
        ))
        if len(ids) > limit:
            overlong.append((row["extra_info"]["sample_id"], len(ids)))
    if overlong:
        raise ValueError(f"{len(overlong)} Stage2 prompts exceed {limit}: {overlong[:5]}")


def prepare(*, source_dir: Path = DEFAULT_SOURCE,
            output_dir: Path = DEFAULT_OUTPUT,
            reward_mode: str = "global",
            seed: int = 17, train_ratio: float = 0.8, val_ratio: float = 0.1,
            split_map: Path | None = None,
            train_fraction: float = 1.0, sampling_seed: int = 29,
            include_fallback: bool = False, strict_conflicts: bool = False,
            tokenizer: str | None = None, max_prompt_tokens: int | None = None,
            dry_run: bool = False, overwrite: bool = False,
            reuse_if_unchanged: bool = False, progress: bool = False) -> dict:
    source = absolute(source_dir)
    output = absolute(output_dir)
    require_separate_output(source, output)
    if max_prompt_tokens is None:
        from train_maestro.policy.grpo_runtime import load_config
        max_prompt_tokens = load_config()["rollout"]["max_prompt_tokens"]
    if max_prompt_tokens < 1:
        raise ValueError("max_prompt_tokens must be positive")
    source_manifest_hash = digest(source / "manifest.json") if (source / "manifest.json").is_file() else None
    decisions, teachers, scenes, manifest = load_unified(source, progress=progress)
    private_meta = (verify_private_context(source, decisions=decisions,
                  require_complete=False) if reward_mode == "global" else None)
    # Match the shared default split serialization exactly (0.1, not
    # 0.09999999999999995). Explicit ratios retain decimal intent.
    ratios = (train_ratio, val_ratio, float(Decimal(1) - Decimal(str(train_ratio))
                                          - Decimal(str(val_ratio))))
    splits = load_splits(absolute(split_map), scenes) if split_map else make_splits(
        scenes, seed=seed, ratios=ratios,
    )
    rows, private, quality = convert(
        decisions, teachers, splits["scene_to_split"],
        reward_mode=reward_mode, include_fallback=include_fallback,
        progress=progress, train_fraction=train_fraction, sampling_seed=sampling_seed,
    )
    if reward_mode == "global":
        validate_selected_claims(source, rows)
    workproduct_audit = audit_workproducts(source, manifest, rows)
    if strict_conflicts and quality["conflicting_prompt_groups"]:
        raise ValueError("Conflicting expert references for identical prompts")
    for split in SPLITS:
        check_prompt_lengths(rows[split], tokenizer, max_prompt_tokens)
    if digest(source / "manifest.json") != source_manifest_hash:
        raise ValueError("Unified manifest changed during preparation")
    summary = {
        "schema": SCHEMA,
        "source_dir": str(source),
        "source_manifest_sha256": source_manifest_hash,
        "source_file_sha256": manifest["base_file_sha256"],
        "private_context_file_sha256": private_meta["file_sha256"] if private_meta else None,
        "output_dir": str(output),
        "reward_mode": reward_mode,
        "decision_sources": sorted(quality["selected_by_source"]),
        "include_fallback": include_fallback,
        "reviewed_only": not include_fallback,
        "scene_split": splits,
        "quality": quality,
        "counts": quality["selected_counts"],
        "private_state_rows": len(private),
        "tokenizer_checked": bool(tokenizer),
        "max_prompt_tokens": max_prompt_tokens,
        "workproduct_audit": workproduct_audit,
        "trainer": "backend_independent_grpo",
    }
    if dry_run:
        return summary
    files = [output / (split + ".parquet") for split in SPLITS] + [
        output / "summary.json", output / "splits.json",
        output / "quality_report.json", output / "private/decision_reward_states.jsonl",
    ] + ([output / name for name in PRIVATE_FILES] if reward_mode == "global" else [])

    if output.exists() and any(output.iterdir()):
        if reuse_if_unchanged and all(f.is_file() for f in files):
            old = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            expected_files = old.get("file_sha256") or {}
            expected_names = {str(f.relative_to(output)) for f in files if f.name != "summary.json"}
            if ({k: v for k, v in old.items() if k != "file_sha256"} == summary
                    and set(expected_files) == expected_names
                    and all(digest(output / name) == expected for name, expected in expected_files.items())):
                return {**old, "reused": True}
        if not overwrite:
            raise FileExistsError(
                f"Stage2 data already exists with a different recipe: {output}. "
                "Use a fresh DA_DATA or SKIP_COMPLETED=0 to rebuild."
            )
    for name, expected in manifest["base_file_sha256"].items():
        if digest(source / name) != expected:
            raise ValueError("Canonical dataset mutated during preparation: " + name)
    # Revalidate all frozen views and private sidecars before touching output,
    # just as the SFT exporter does. Do not rely on base-file hashes alone.
    audit_output(source, verify_manifest=True, require_production=True, progress=progress)
    if digest(source / "manifest.json") != source_manifest_hash:
        raise ValueError("Unified manifest changed during preparation")
    import pyarrow as pa
    import pyarrow.parquet as pq
    if output.exists() and any(output.iterdir()):
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    for split in tqdm(SPLITS, desc="Write Stage2 GRPO Parquet", unit="split",
                      disable=not progress):
        # Preserve a stable Arrow schema even when no reviewed data fall
        # into an evaluation split.
        table = (pa.Table.from_pylist(rows[split]) if rows[split] else
                 pa.Table.from_pylist(rows["train"][:1]).slice(0, 0))
        path = output / (split + ".parquet")
        pq.write_table(table, path)
        if pq.read_metadata(path).num_rows != len(rows[split]):
            raise RuntimeError("GRPO Parquet row count mismatch: " + split)
    if reward_mode == "global":
        # Private evaluator World/claims are copied byte-for-byte from the
        # frozen unified snapshot, not mutable Stage1/4 generation outputs.
        for name, expected in private_meta["file_sha256"].items():
            source_path, destination = source / name, output / name
            if digest(source_path) != expected:
                raise ValueError("Unified private evidence changed during preparation: " + name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_path, destination)
            if digest(destination) != expected:
                raise RuntimeError("Private evaluator sidecar copy checksum mismatch: " + name)
    sidecar = output / "private/decision_reward_states.jsonl"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in private),
        encoding="utf-8",
    )
    for name, payload in (
        ("splits.json", splits),
        ("quality_report.json", quality),
    ):
        (output / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    summary["file_sha256"] = {str(f.relative_to(output)): digest(f)
                              for f in files if f.name != "summary.json"}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--reward-mode", choices=REWARD_MODES, default="global")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--train-fraction", type=float, default=1.0)
    p.add_argument("--sampling-seed", type=int, default=29)
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--split-map", type=Path)
    p.add_argument("--include-fallback", action="store_true")
    p.add_argument("--strict-conflicts", action="store_true")
    p.add_argument("--tokenizer")
    p.add_argument("--max-prompt-tokens", type=int, default=None)
    p.add_argument("--config", type=Path, default=None,
                   help="Stage2 YAML for the default prompt limit")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--reuse-if-unchanged", action="store_true")
    p.add_argument("--no-progress", action="store_true")
    args = p.parse_args(argv)
    if args.max_prompt_tokens is None and args.config is not None:
        from train_maestro.policy.grpo_runtime import load_config
        args.max_prompt_tokens = load_config(args.config)["rollout"]["max_prompt_tokens"]
    print(json.dumps(prepare(
        source_dir=args.source_dir, output_dir=args.output_dir,
        reward_mode=args.reward_mode, seed=args.seed,
        train_ratio=args.train_ratio, val_ratio=args.val_ratio,
        split_map=args.split_map, train_fraction=args.train_fraction, sampling_seed=args.sampling_seed,
        include_fallback=args.include_fallback,
        strict_conflicts=args.strict_conflicts, tokenizer=args.tokenizer,
        max_prompt_tokens=args.max_prompt_tokens,
        dry_run=args.dry_run, overwrite=args.overwrite,
        reuse_if_unchanged=args.reuse_if_unchanged,
        progress=not args.no_progress,
    ), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
