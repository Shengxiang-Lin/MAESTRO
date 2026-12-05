"""Base MAESTRO dataset integrity audit (no baseline split or Parquet policy).

Audits only the method-independent Case, Main decision and private label
contract. Repeated prompt/label observations are descriptive; baselines may
choose different deduplication or weighting policies.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from tqdm.auto import tqdm

from environment.supervision.action_contract import reference_action_issue
from environment.evidence_intervention.rewards.decision_reward_state import is_private_reward_snapshot
from .source_io import digest, read_jsonl, SOURCE_NAMES, JOURNAL_PARTITIONS
from .pairing import PAIR_SCHEMA, PAIR_VIEW, verify_paired_views
from .cases import CASE_LAYOUT, validate_case_references
from .identity import canonical_case_id

SCHEMA = "maestro.base_quality.v1"


def _check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError("base_data_quality:" + reason)


def _hash(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _action_hash(value: dict) -> str:
    return _hash(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _validate_action(action: dict, identity: str) -> None:
    issue = reference_action_issue(action)
    if issue is not None:
        _check(False, issue + ":" + identity)


def audit_dataset(cases: list[dict], decisions: list[dict],
                  labels: list[dict], *, progress: bool = False) -> dict:
    """Raise for integrity/privacy boundary violations; report distributions."""
    _check(len(decisions) == len(labels), "decision_teacher_count_mismatch")
    case_by_id = {}
    scenes = set()
    published = set()
    cases_by_source, fault_by_kind = Counter(), Counter()
    for case in tqdm(cases, desc="Audit base Cases", unit="case",
                     disable=not progress, leave=False):
        identity, scene = case.get("case_id"), case.get("scene_id")
        _check(isinstance(identity, str) and identity and
               identity not in case_by_id, "duplicate_case_identity")
        _check(isinstance(scene, str) and scene, "case_missing_scene")
        case_source = case.get("source")
        _check(case_source in {"canonical", "goal_preserving", "goal_disrupting"}, "case_source:" + identity)
        _check("split" not in case, "method_specific_split_in_base_case")
        if case_source == "canonical":
            _check(identity == canonical_case_id(scene) and scene not in scenes,
                   "clean_scene_identity")
            scenes.add(scene)
        else:
            recovery = case.get("recovery") or {}
            if recovery.get("decision_accepted") is True:
                published.add(identity)
            atoms = (case.get("fault") or {}).get("atoms") or []
            if case_source == "goal_preserving":
                _check(recovery.get("decision_accepted") is True and len(atoms) == 1
                       and bool(case.get("intervention", {}).get("observable_scenario", {}).get("scenario_id")),
                       "invalid_goal_preserving_case")
            elif atoms and isinstance(atoms[0], dict):
                fault_by_kind[str(atoms[0].get("kind", "unknown"))] += 1
            else:
                fault_by_kind["unknown"] += 1
        cases_by_source[case_source] += 1
        case_by_id[identity] = case
    _check(bool(scenes), "no_clean_scenes")
    _check(all(c["scene_id"] in scenes for c in cases),
           "fault_scene_missing_clean_pair")
    validate_case_references(cases)

    teacher_by_id = {}
    for item in tqdm(labels, desc="Audit base labels", unit="label",
                     disable=not progress, leave=False):
        did = item.get("decision_id")
        _check(isinstance(did, str) and did and
               did not in teacher_by_id, "duplicate_private_teacher_id")
        _check("split" not in item, "method_specific_split_in_teacher")
        _check(isinstance(item.get("ground_truth"), str),
               "missing_private_ground_truth")
        teacher_by_id[did] = item

    seen_ids, seen_rounds = set(), set()
    prompts = defaultdict(lambda: {"actions": set(), "action_contracts": set(), "ids": []})
    identical = Counter()
    sources, source_mode, modes, actions = Counter(), Counter(), Counter(), Counter()
    fault_decisions, scene_decisions = Counter(), Counter()
    source_actions = defaultdict(Counter)
    valid_rewards = Counter()
    reward_coverage = dict(missing=0, invalid=0, unscorable=0)
    for row in tqdm(decisions, desc="Audit base decisions", unit="decision",
                    disable=not progress, leave=False):
        did, cid, scene = (
            row.get("decision_id"), row.get("case_id"), row.get("scene_id")
        )
        _check(isinstance(did, str) and did and did not in seen_ids,
               "duplicate_decision_id")
        seen_ids.add(did)
        _check(cid in case_by_id and
               case_by_id[cid]["scene_id"] == scene,
               "decision_case_mismatch:" + did)
        _check("split" not in row, "method_specific_split_in_decision")
        case_source = case_by_id[cid]["source"]
        source = row.get("source")
        _check(source == case_source and (source == "canonical" or cid in published),
               "decision_is_not_published_positive:" + did)
        number = row.get("decision_round")
        _check(type(number) is int and number >= 1,
               "invalid_decision_round:" + did)
        _check((cid, number) not in seen_rounds,
               "duplicate_case_round:" + did)
        seen_rounds.add((cid, number))
        prompt = row.get("prompt")
        _check(isinstance(prompt, list) and len(prompt) == 1 and
               isinstance(prompt[0], dict) and
               prompt[0].get("role") == "user" and
               isinstance(prompt[0].get("content"), str) and
               bool(prompt[0]["content"]),
               "invalid_o1_prompt:" + did)
        state = row.get("visible_state")
        _check(isinstance(state, dict) and
               set(state) == {"subtask_history"} and
               isinstance(state["subtask_history"], str),
               "visible_history:" + did)
        _check(isinstance(row.get("question"), str),
               "missing_scene_question:" + did)
        _validate_action(row.get("reference_action"), did)
        teacher = teacher_by_id.get(did)
        _check(teacher is not None and
               teacher.get("case_id") == cid and
               teacher.get("scene_id") == scene and
               teacher.get("reference_action") == row["reference_action"],
               "teacher_decision_alignment:" + did)
        reward = teacher.get("reward_state")
        if reward is None:
            reward_coverage["missing"] += 1
        elif (not is_private_reward_snapshot(reward, number)
              or "decision_context" not in reward
              or "eligible_task_count" in reward or "decision_semantics_version" in reward):
            reward_coverage["invalid"] += 1
        elif reward.get("scorable") is not True:
            reward_coverage["unscorable"] += 1
        else:
            valid_rewards[source] += 1
        h = _hash(prompt[0]["content"])
        ah = _action_hash(row["reference_action"])
        prompts[h]["actions"].add(ah)
        # Reasoning is supervised text, not part of the executable action
        # contract. Keep the original full-reference hash for diagnostics.
        action = row["reference_action"]
        prompts[h]["action_contracts"].add(_action_hash({
            "action": action["action"], "params": action["params"],
        }))
        prompts[h]["ids"].append(did)
        identical[(h, ah)] += 1
        sources[source] += 1
        mode = str(row.get("generation_mode", "unknown"))
        modes[mode] += 1
        source_mode[(source, mode)] += 1
        actions[action["action"]] += 1
        source_actions[source][action["action"]] += 1
        scene_decisions[scene] += 1
        if source == "goal_disrupting":
            atoms = (case_by_id[cid].get("fault") or {}).get("atoms") or []
            if atoms and isinstance(atoms[0], dict):
                fault_decisions[str(atoms[0].get("kind", "unknown"))] += 1
            else:
                fault_decisions["unknown"] += 1
    _check(seen_ids == set(teacher_by_id), "unmatched_private_teacher")
    per_scene = sorted(scene_decisions.values())
    conflicts = [(key, value) for key, value in prompts.items()
                 if len(value["actions"]) > 1]
    contract_conflicts = [(key, value) for key, value in conflicts
                          if len(value["action_contracts"]) > 1]
    reasoning_variants = [(key, value) for key, value in conflicts
                          if len(value["action_contracts"]) == 1]
    warnings = []
    extra = sum(n - 1 for n in identical.values())
    if extra:
        warnings.append("identical_prompt_and_reference_action_repeated")
    if conflicts:
        warnings.append("identical_prompt_has_conflicting_references")
    if reasoning_variants:
        warnings.append("identical_prompt_has_reasoning_variants")
    if contract_conflicts:
        warnings.append("identical_prompt_has_different_action_contracts")
    if sources["goal_disrupting"] > 9 * max(1, sources["canonical"]):
        warnings.append("untrusted_decisions_outnumber_clean_by_over_9_to_1")
    return {
        "schema": SCHEMA,
        "scene_count": len(scenes),
        "case_count": len(cases),
        "cases_by_source": dict(sorted(cases_by_source.items())),
        "decision_count": len(decisions),
        "source_counts": dict(sorted(sources.items())),
        "reward_state_coverage": {**reward_coverage, "valid_by_source": dict(sorted(valid_rewards.items()))},
        "source_generation_modes": {
            source: {mode: n for (s, mode), n in sorted(source_mode.items())
                    if s == source}
            for source in ("canonical", "goal_disrupting", * (("goal_preserving",) if sources["goal_preserving"] else ()))
        },
        "generation_modes": dict(sorted(modes.items())),
        "action_counts": dict(sorted(actions.items())),
        "source_action_counts": {source: dict(sorted(counts.items()))
                                 for source, counts in sorted(source_actions.items())},
        "fault_cases_by_kind": dict(sorted(fault_by_kind.items())),
        "fault_decisions_by_kind": dict(sorted(fault_decisions.items())),
        "unique_prompt_count": len(prompts),
        "repeated_prompt_groups": sum(
            len(v["ids"]) > 1 for v in prompts.values()
        ),
        "exact_duplicate_decision_rows": extra,
        # Preserve historical full-reference statistics for old exports.
        "conflicting_prompt_groups": len(conflicts),
        "reasoning_only_variant_groups": len(reasoning_variants),
        "action_contract_conflict_groups": len(contract_conflicts),
        "action_contract_conflict_examples": [{
            "prompt_sha256": key,
            "decision_ids": value["ids"][:8],
            "distinct_action_contract_count": len(value["action_contracts"]),
        } for key, value in sorted(contract_conflicts)[:10]],
        "conflict_examples": [{
            "prompt_sha256": key,
            "decision_ids": value["ids"][:8],
            "distinct_completion_count": len(value["actions"]),
            "distinct_action_contract_count": len(value["action_contracts"]),
            "reasoning_only_difference": len(value["action_contracts"]) == 1,
        } for key, value in sorted(conflicts)[:10]],
        "per_scene_decisions": {
            "min": per_scene[0] if per_scene else 0,
            "median": median(per_scene) if per_scene else 0,
            "max": per_scene[-1] if per_scene else 0,
            "top_scenes": [{
                "scene_id": scene, "decisions": count
            } for scene, count in sorted(
                scene_decisions.items(), key=lambda item: (-item[1], item[0])
            )[:10]],
        },
        "warnings": warnings,
    }


def production_files():
    """Single inventory of the files owned by Unified production."""
    from .private_context import PRIVATE_FILES
    from .evidence_context import FILES
    from .decision_supervision import VIEW, REPORT
    from environment.supervision.publication import VIEW as THINKING_VIEW

    return frozenset(("manifest.json", "quality_report.json", "cases.jsonl",
                      "decisions.jsonl", "private/decision_labels.jsonl",
                      PAIR_VIEW, VIEW, REPORT, THINKING_VIEW, *PRIVATE_FILES, *FILES))


def verify_output_layout(root, *, before_manifest=False, exact=False):
    """Publication is exact; readers allow unrelated top-level reports only."""
    root = Path(root)
    required = production_files() - ({"manifest.json"} if before_manifest else set())
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    missing = required - actual
    extra = actual - required
    if not exact:
        extra = {name for name in extra if name.startswith(("private/", "views/"))}
    _check(not missing, "production_missing_files:" + ",".join(sorted(missing)))
    _check(not extra, "production_unexpected_files:" + ",".join(sorted(extra)))


def _require_production_manifest(manifest, base_files):
    """Require the complete current export contract, not minimal test inputs."""
    _check(isinstance(manifest, dict), "invalid_manifest")
    _check(manifest.get("schema") == "maestro.orchestration_dataset", "current_dataset_schema")
    _check(manifest.get("case_layout") == CASE_LAYOUT, "current_case_layout")
    _check(manifest.get("pair_schema") == PAIR_SCHEMA, "current_pair_schema")
    for name in ("base_file_sha256", "derived_file_sha256", "private_context",
                 "evidence_context", "decision_supervision", "thinking_supervision"):
        _check(isinstance(manifest.get(name), dict) and bool(manifest[name]),
               "missing_manifest_section:" + name)
    hashes = manifest.get("source_sha256")
    _check(isinstance(hashes, dict) and set(hashes) == SOURCE_NAMES
           and all(isinstance(value, str) and len(value) == 64
                   and all(c in "0123456789abcdef" for c in value) for value in hashes.values()),
           "production_source_fingerprint_set")
    journals = manifest.get("final_journal_fingerprints")
    _check(isinstance(journals, dict) and set(journals) == set(JOURNAL_PARTITIONS),
           "production_final_journal_fingerprint_set")
    for partition, record in journals.items():
        _check(isinstance(record, dict) and set(record) == {"sha256", "indexed", "present", "missing"}
               and isinstance(record["sha256"], str) and len(record["sha256"]) == 64
               and all(c in "0123456789abcdef" for c in record["sha256"])
               and all(type(record[key]) is int and record[key] >= 0
                       for key in ("indexed", "present", "missing"))
               and record["indexed"] == record["present"] + record["missing"],
               "production_final_journal_fingerprint:" + partition)
    _check(set(manifest["base_file_sha256"]) == set(base_files), "base_file_set")
    _check(set(manifest["derived_file_sha256"]) == {PAIR_VIEW}, "current_pair_view_layout")
    _check("sample_types" not in manifest, "retired_sample_type_summary")
    _check(not {"missing_decision_reward_states", "decision_reward_states_by_source"} & manifest.keys(),
           "retired_reward_coverage_summary")
    sources = manifest.get("decision_sources") or {}
    _check(set(sources) == {"canonical", "goal_disrupting", "goal_preserving"} and
           all(type(n) is int and n > 0 for n in sources.values()),
           "production_requires_three_nonempty_sources")


def require_reward_coverage(quality: dict) -> None:
    """A production Decision has exactly one valid, scorable captured private reward."""
    coverage = quality["reward_state_coverage"]
    _check(all(coverage[key] == 0 for key in ("missing", "invalid", "unscorable"))
           and coverage["valid_by_source"] == quality["source_counts"],
           "production_reward_coverage_mismatch")


def audit_output(output_dir: Path, *, verify_manifest: bool = False,
                 require_production: bool = False, progress: bool = False) -> dict:
    """Audit generic records; production additionally requires all current sidecars."""
    if require_production and not verify_manifest:
        raise ValueError("base_data_quality:production_requires_manifest_verification")
    root = Path(output_dir)
    files = {
        "cases.jsonl": root / "cases.jsonl",
        "decisions.jsonl": root / "decisions.jsonl",
        "private/decision_labels.jsonl": root / "private/decision_labels.jsonl",
    }
    manifest = None
    if verify_manifest:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if require_production:
            _require_production_manifest(manifest, files)
            verify_output_layout(root)
        for name, path in files.items():
            _check(digest(path) == manifest["base_file_sha256"].get(name),
                   "base_source_checksum_changed:" + name)
        if "private_context" in manifest:
            from .private_context import verify_private_context
            verify_private_context(root, require_complete=False)
        if "evidence_context" in manifest:
            from .evidence_context import verify
            verify(root, manifest)
        if "decision_supervision" in manifest:
            from .decision_supervision import verify as verify_supervision
            verify_supervision(root, manifest)
    cases = read_jsonl(files["cases.jsonl"], progress=progress,
                       desc="Read base Cases")
    decisions = read_jsonl(files["decisions.jsonl"], progress=progress,
                           desc="Read base decisions")
    labels = read_jsonl(files["private/decision_labels.jsonl"],
                        progress=progress, desc="Read base labels")
    quality = audit_dataset(cases, decisions, labels, progress=progress)
    if require_production:
        require_reward_coverage(quality)
        _check(json.loads((root / "quality_report.json").read_text(encoding="utf-8")) == quality,
               "production_quality_report_drift")
        _check(quality["source_counts"] == manifest["decision_sources"],
               "production_source_count_mismatch")
        _check(manifest.get("decision_count") == quality["decision_count"],
               "production_decision_count_mismatch")
        _check(manifest.get("case_count") == quality["case_count"] and
               quality["cases_by_source"].get("canonical") == quality["scene_count"] and
               all(quality["cases_by_source"].get(source) == quality["source_counts"][source]
                   for source in ("goal_preserving", "goal_disrupting")),
               "production_published_case_count_mismatch")
        intervention_cases = {c["case_id"] for c in cases if c["source"] != "canonical"}
        intervention_decisions = [d["case_id"] for d in decisions if d["source"] != "canonical"]
        _check(len(intervention_decisions) == len(intervention_cases) and
               set(intervention_decisions) == intervention_cases and
               all(c["recovery"]["decision_accepted"] is True for c in cases if c["source"] != "canonical"),
               "production_published_case_decision_bijection")
        for partition in JOURNAL_PARTITIONS:
            outcomes = manifest.get(f"{partition}_journal_outcomes") or {}
            record = manifest["final_journal_fingerprints"][partition]
            _check(all(type(n) is int and n >= 0 for n in outcomes.values())
                   and sum(outcomes.values()) == record["indexed"]
                   and outcomes.get("missing_final_journal", 0) == record["missing"]
                   and outcomes.get("accepted") == quality["source_counts"][partition],
                   "production_final_journal_outcome_mismatch:" + partition)
        _check(manifest.get("accepted_goal_preserving_cases") == quality["source_counts"]["goal_preserving"]
               and manifest.get("accepted_goal_disrupting_cases") == quality["source_counts"]["goal_disrupting"],
               "production_intervention_count_mismatch")
    if manifest and "case_layout" in manifest:
        validate_case_references(cases, layout=manifest["case_layout"])
    if manifest and "thinking_supervision" in manifest:
        from environment.supervision.publication import verify_unified
        verify_unified(root, manifest, decisions, require_constructor=require_production)
    if (root / PAIR_VIEW).is_file() or (manifest and "derived_file_sha256" in manifest):
        verify_paired_views(root, cases, decisions, manifest=manifest,
                            verify_hashes=verify_manifest)
    return quality


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-manifest", action="store_true")
    parser.add_argument("--require-production", action="store_true",
                        help="Require the complete current production export contract")
    parser.add_argument("--no-progress", action="store_true")
    from environment.console import add_report_output, emit_report
    add_report_output(parser)
    args = parser.parse_args(argv)
    result = audit_output(
        args.output_dir, verify_manifest=args.verify_manifest or args.require_production,
        require_production=args.require_production,
        progress=not args.no_progress,
    )
    emit_report("Dataset Audit", result, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
