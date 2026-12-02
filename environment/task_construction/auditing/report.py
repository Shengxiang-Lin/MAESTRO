"""Read-only aggregate metrics over frozen Question Scenes.

Detailed current Task Plan statistics remain available for diagnostics.
Production reports expose a compact projection of those metrics.
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from collections import Counter

from environment.schema import normalize_label
from environment.task_construction.auditing.quality import validate_replay
from environment.task_construction.auditing.macro_contract import macro_graph_profile, macro_question_contract
from environment.task_construction.authoring.surface_quality import question_language_warnings


def _abstract_question(question: str, spec: dict) -> str:
    """Conservative surface-family proxy, not a semantic equivalence check."""
    abstract = normalize_label(question)
    for value in (
        spec["scenario"]["topic"],
        spec["scenario"]["user_role"],
        spec["scenario"]["entity_kind"],
        spec["scenario"]["purpose"],
        spec["scenario"]["motivation"],
    ):
        label = normalize_label(value)
        if label:
            abstract = abstract.replace(label, "<slot>")
    # Entity/topic digit suffixes are paraphrase-insensitive placeholders.
    return re.sub(r"\b\d+\b", "#", abstract)


def quality_report(scenes: list[dict], *, no_progress: bool = False) -> dict:
    """Deterministic quality metrics for the maintained Task Plan generator."""
    if any(s.get("problem_spec", {}).get("reasoning_pattern") != "task_plan" for s in scenes):
        raise ValueError("quality_requires_task_plan_scenes")
    from tqdm.auto import tqdm

    results, exact_questions, shapes, programs = [], Counter(), Counter(), Counter()
    difficulties, families, patterns = Counter(), Counter(), Counter()
    openers, reference_repetition = Counter(), Counter()
    operational_media_fields = Counter()
    graph_counts, graph_by_pattern, graph_profiles = Counter(), {}, []
    graph_contract_failures = Counter()
    semantic_language_warnings = Counter()
    semantic_warning_examples = []
    modalities, scenario_reviews, question_reviews = Counter(), Counter(), Counter()
    one_source = Counter()
    cf_sensitive = Counter()
    acquisition_scenes = 0
    macro_audited_scenes = 0
    macro_first_handoffs = 0
    macro_first_handoff_passes = 0
    macro_first_local_ops = []
    keyed_lookup_total = 0
    # Task Plan stores counterfactuals in macro_first_audit, not in the
    # older evidence_acquisition block. Count its actual Gold operations
    # directly, including the source access contract for each lookup.
    task_plan_keyed_lookup_total = 0
    task_plan_keyed_lookup_scenes = 0
    task_plan_clue_keyed_lookup_total = 0
    task_plan_clue_keyed_lookup_scenes = 0
    task_plan_keyed_source_mismatches = 0
    acquisition_depths = []
    clue_counterfactual_pass = 0
    full_read_bypass_count = 0
    full_read_attempt_count = 0
    answer_signatures = Counter()
    answer_by_difficulty = {}
    question_failure_stages, question_guard_issues = Counter(), Counter()
    macro_tasks, operator_depth, macro_depth = [], [], []
    issue_counts, examples = Counter(), []
    replay_accepted = replay_rejected = 0
    with tqdm(scenes, desc="Quality & replay", unit="task",
              disable=no_progress) as bar:
        for scene in bar:
            result = validate_replay(scene)
            results.append(result)
            replay_accepted += result.get("status") == "valid"
            replay_rejected += result.get("status") != "valid"
            bar.set_postfix({
                "accepted": replay_accepted,
                "rejected": replay_rejected,
            }, refresh=False)
            spec = scene.get("problem_spec", {})
            text = normalize_label(scene.get("question", ""))
            if text:
                exact_questions[text] += 1
            if spec:
                difficulties[spec["difficulty_target"]] += 1
                families[spec["family"]] += 1
                patterns[spec.get("reasoning_pattern", "approval_legacy")] += 1
                shapes[_abstract_question(scene.get("question", ""), spec)] += 1
                question_text = scene.get("question", "").strip()
                warnings = question_language_warnings(
                    question_text, spec, scene.get("macro_graph")
                )
                semantic_language_warnings.update(warnings)
                if warnings and len(semantic_warning_examples) < 20:
                    semantic_warning_examples.append({
                        "task_id": scene.get("task_id"),
                        "warnings": warnings,
                    })
                head = question_text[:90].casefold()
                openers["starts_as_role"] += int(
                    head.startswith(("as a ", "as an "))
                )
                openers["starts_direct_question"] += int(
                    head.startswith(("which ", "what ", "how ", "could ",
                                     "can ", "please ", "for which "))
                )
                from environment.task_construction.authoring.question import reference_question
                expected = reference_question(spec)
                proximity = SequenceMatcher(
                    None, question_text.casefold(), expected.casefold()
                ).ratio()
                reference_repetition["identical_reference"] += int(
                    question_text.casefold() == expected.casefold()
                )
                reference_repetition["near_reference_95pct"] += int(
                    proximity >= 0.95
                )
                for role in spec["sources"]:
                    modalities[role["modality"]] += 1
                scenario_reviews[spec.get("scenario_authoring", {}).get(
                    "status", "off")] += 1
            review = scene.get("question_authoring", {})
            question_reviews[review.get("status", "off")] += 1
            for failure in review.get("failures", []):
                question_failure_stages[failure.get("stage", "unknown")] += 1
                question_guard_issues.update(failure.get("errors", []))
            answer_key = json.dumps(scene.get("gold_answer", []),
                                    ensure_ascii=False, sort_keys=True)
            answer_signatures[answer_key] += 1
            level = spec.get("difficulty_target", "unknown")
            answer_by_difficulty.setdefault(level, Counter())[answer_key] += 1
            if "gold_program" in scene:
                nodes = scene["gold_program"]["nodes"]
                key = tuple((node["op"], tuple(node["inputs"]))
                            for node in nodes)
                programs[str(key)] += 1
                if spec.get("reasoning_pattern") == "task_plan":
                    keyed = [
                        node for node in nodes
                        if node["op"] == "lookup_by_key"
                    ]
                    task_plan_keyed_lookup_total += len(keyed)
                    task_plan_keyed_lookup_scenes += int(bool(keyed))
                    clue_sources = {
                        sid
                        for task in spec["macro_plan"]["macro_tasks"]
                        if task["operation"] == "match_clues"
                        for sid in task["source_scope"]
                    }
                    clue_keyed = sum(
                        node["source_id"] in clue_sources for node in keyed
                    )
                    task_plan_clue_keyed_lookup_total += clue_keyed
                    task_plan_clue_keyed_lookup_scenes += int(clue_keyed > 0)
                    declared = {
                        source["source_id"]: source
                        for source in spec["sources"]
                    }
                    task_plan_keyed_source_mismatches += sum(
                        declared.get(node["source_id"], {}).get(
                            "access_mode"
                        ) != "keyed_lookup"
                        or declared[node["source_id"]].get("key_field")
                           != node.get("source_key_field")
                        for node in keyed
                    )
                if spec.get("reasoning_pattern") == "task_plan":
                    # Count *executed-source* annotation predicates rather
                    # than only legacy compare_fields primitive names.
                    # This measures synthetic evidence affordances, not
                    # real binary image/audio/video perception.
                    scopes = {
                        sid for macro in spec["macro_plan"]["macro_tasks"]
                        for sid in macro["source_scope"]
                    }
                    for sid, role in declared.items():
                        if sid not in scopes or role["modality"] not in {
                            "image", "audio", "video"
                        }:
                            continue
                        for observation in scene["world"]["sources"][sid]["observations"]:
                            semantic = observation.get("observation_semantics", {})
                            predicate = semantic.get("predicate")
                            if predicate:
                                operational_media_fields[predicate] += 1
            if "macro_graph" in scene:
                profile = macro_graph_profile(scene["macro_graph"])
                graph_counts[profile["signature"]] += 1
                graph_by_pattern.setdefault(
                    spec.get("reasoning_pattern", "approval_legacy"),
                    Counter()
                )[profile["signature"]] += 1
                graph_profiles.append(profile)
                try:
                    macro_question_contract(spec, scene["macro_graph"])
                except ValueError as exc:
                    graph_contract_failures[str(exc)] += 1
            audit = scene.get("difficulty_audit", {})
            if audit:
                one_source[spec["difficulty_target"]] += int(
                    audit["one_source_baseline"]["exact_match"]
                )
                macro_audit = audit.get("macro_first_audit", {})
                if macro_audit:
                    macro_audited_scenes += 1
                    handoffs = macro_audit["handoff_counterfactuals"]
                    macro_first_handoffs += handoffs["edge_count"]
                    macro_first_handoff_passes += handoffs["sensitive_edges"]
                    macro_first_local_ops.extend(
                        macro_audit["primitive_ops_inside_macros"])
                acquisition = audit.get("evidence_acquisition", {})
                if acquisition:
                    acquisition_scenes += 1
                    keyed_lookup_total += acquisition["keyed_lookup_count"]
                    acquisition_depths.append(
                        acquisition["evidence_acquisition_depth"]
                    )
                    clue_counterfactual_pass += int(
                        acquisition["clue_counterfactual_pass"]
                    )
                    denied = acquisition["full_read_blocked"]
                    full_read_attempt_count += len(denied)
                    full_read_bypass_count += sum(
                        not status for status in denied.values()
                    )
                cf_sensitive[spec["difficulty_target"]] += int(
                    all(entry["changing_source_changes_answer"]
                        for entry in audit["counterfactual_source_tests"].values())
                )
                macro_tasks.append(scene["macro_graph"]["macro_task_count"])
                macro_depth.append(scene["macro_graph"]["critical_path_depth"])
                operator_depth.append(
                    audit["reasoning"]["necessary_structural_operator_depth"])
            for issue in result["issues"]:
                issue_counts[issue] += 1
            if result["issues"] and len(examples) < 20:
                examples.append({
                    "task_id": scene.get("task_id"),
                    "issues": result["issues"][:10],
                })
    n = len(scenes)
    valid = sum(x["status"] == "valid" for x in results)
    fallback_count = question_reviews.get("fallback", 0)
    publishable = sum(
        result["status"] == "valid"
        and item.get("question_authoring", {}).get("status", "off")
        in {"off", "accepted"}
        for item, result in zip(scenes, results)
    )
    data = {
        "status": (
            "invalid" if not n or valid != n or graph_contract_failures
            else "partial" if fallback_count else "valid"
        ),
        "question_publishable": publishable,
        "question_failed_fallback": fallback_count,
        "pipeline": "maestro_reasoning_first_quality",
        "checked": n,
        "replay_pass": valid,
        "replay_fail": n - valid,
        "issue_counts": dict(issue_counts),
        "first_failures": examples,
        "difficulty_distribution": dict(difficulties),
        "goal_family_distribution": dict(families),
        "semantic_reasoning_pattern_distribution": dict(patterns),
        "source_modality_distribution": dict(modalities),
        "scenario_authoring": dict(scenario_reviews),
        "question_review": dict(question_reviews),
        "question_rejections": {
            "by_stage": dict(question_failure_stages),
            "guard_reasons": dict(question_guard_issues),
            "audit_note": "Rejected candidate previews are stored only "
                          "in private question_authoring records.",
        },
        "answer_diversity": {
            "distinct_exact_answer_sets": len(answer_signatures),
            "largest_identical_answer_set": max(
                answer_signatures.values(), default=0),
            "by_difficulty": {
                level: {
                    "total": sum(counts.values()),
                    "distinct_answer_sets": len(counts),
                    "largest_repeated_answer_set": max(
                        counts.values(), default=0),
                } for level, counts in answer_by_difficulty.items()
            },
            "scope": "exact synthetic answer values; not a semantic diversity proof",
        },
        "question_surface": {
            "semantic_language_warnings": {
                "counts": dict(semantic_language_warnings),
                "first_examples": semantic_warning_examples,
                "scope": (
                    "Conservative wording checks only. These do not prove "
                    "semantic equality or inequality with the Gold Program."
                ),
            },
            "opening_patterns": dict(openers),
            "reference_copying": dict(reference_repetition),
            "unique_normalized_questions": len(exact_questions),
            "duplicate_normalized_questions": sum(
                count - 1 for count in exact_questions.values()
            ),
            "unique_abstract_shapes": len(shapes),
            "top_repeated_abstract_shapes": [{
                "occurrences": count, "shape": shape[:220]
            } for shape, count in shapes.most_common(5)],
            "scope": "heuristic_surface_signatures_not_paraphrase_equivalence",
        },
        "macro_graph_diversity": {
            "distinct_executable_graph_signatures": len(graph_counts),
            "most_common_graphs": [
                {"signature": signature, "count": count}
                for signature, count in graph_counts.most_common(8)
            ],
            "distinct_by_semantic_pattern": {
                name: len(counts) for name, counts in graph_by_pattern.items()
            },
            "maximum_repeated_graph_count": max(
                graph_counts.values(), default=0),
            "task_count_histogram": dict(sorted(
                Counter(x["macro_task_count"] for x in graph_profiles).items()
            )),
            "mean_macro_task_count": (
                round(sum(x["macro_task_count"] for x in graph_profiles)
                      / len(graph_profiles), 3)
                if graph_profiles else None
            ),
            "mean_dependency_edges": (
                round(sum(x["edge_count"] for x in graph_profiles)
                      / len(graph_profiles), 3)
                if graph_profiles else None
            ),
            "graph_to_question_contract_failures": dict(
                graph_contract_failures
            ),
            "scope": (
                "Naming-invariant fingerprint of executable Macro DAGs, "
                "operator chains and source roles; not a semantic uniqueness proof."
            ),
        },
        "macro_first": {
            "scenes": macro_audited_scenes,
            "pattern_distribution": dict(patterns),
            "cross_macro_handoff_count": macro_first_handoffs,
            "sensitive_cross_macro_handoff_count": macro_first_handoff_passes,
            "handoff_dependency_pass_rate": (
                round(macro_first_handoff_passes / macro_first_handoffs, 4)
                if macro_first_handoffs else None
            ),
            "mean_primitive_ops_per_macro": (
                round(sum(macro_first_local_ops) / len(macro_first_local_ops), 3)
                if macro_first_local_ops else None
            ),
            "scope": "Frozen Macro DAGs with deterministic local Gold Solvers, not autonomous subagent runs.",
        },
        "evidence_acquisition": {
            "scenes_with_keyed_clue_chain": (
                acquisition_scenes + task_plan_clue_keyed_lookup_scenes
            ),
            "scenes_with_keyed_acquisition": (
                acquisition_scenes + task_plan_keyed_lookup_scenes
            ),
            "keyed_lookup_count": (
                keyed_lookup_total + task_plan_keyed_lookup_total
            ),
            "clue_chain_keyed_lookup_count": (
                keyed_lookup_total + task_plan_clue_keyed_lookup_total
            ),
            "task_plan_keyed_lookup_count": task_plan_keyed_lookup_total,
            "task_plan_scenes_with_keyed_lookup": task_plan_keyed_lookup_scenes,
            "task_plan_clue_keyed_lookup_count": (
                task_plan_clue_keyed_lookup_total
            ),
            "task_plan_scenes_with_keyed_clue_chain": (
                task_plan_clue_keyed_lookup_scenes
            ),
            "task_plan_keyed_source_contract_mismatches": (
                task_plan_keyed_source_mismatches
            ),
            "mean_evidence_acquisition_depth": (
                round(sum(acquisition_depths) / len(acquisition_depths), 3)
                if acquisition_depths else None
            ),
            "clue_counterfactual_pass_rate": (
                round(clue_counterfactual_pass / acquisition_scenes, 4)
                if acquisition_scenes else None
            ),
            "unauthorized_full_read_success_rate": (
                round(full_read_bypass_count / full_read_attempt_count, 4)
                if full_read_attempt_count else None
            ),
            "scope": (
                "Verified synthetic key-dependent information access; "
                "not open-web navigation or real-image perception."
            ),
        },
        "reasoning": {
            "media_specific_observation_predicates_used": dict(
                operational_media_fields
            ),
            "semantic_pattern_count": len(patterns),
            "unique_structural_program_signatures": len(programs),
            "top_repeated_structural_programs": [
                {"occurrences": count, "signature": shape[:200]}
                for shape, count in programs.most_common(5)
            ],
            "mean_operator_depth": (
                round(sum(operator_depth) / len(operator_depth), 3)
                if operator_depth else None
            ),
            "mean_macro_task_count": (
                round(sum(macro_tasks) / len(macro_tasks), 3)
                if macro_tasks else None
            ),
            "mean_macro_dependency_depth": (
                round(sum(macro_depth) / len(macro_depth), 3)
                if macro_depth else None
            ),
            "macro_tasks_above_nine": sum(x > 9 for x in macro_tasks),
            "one_source_shortcut_success_by_difficulty": dict(one_source),
            "source_counterfactual_full_pass_by_difficulty": dict(cf_sensitive),
            "one_source_shortcut_policy": (
                "weak register-only baseline, not exhaustive minimal program search"
            ),
        },
        "interpretation_limits": [
            "Replay checks internal synthetic coherence, not real Agent accuracy.",
            "Counterfactuals sample interventions, not every possible shortcut.",
            "One-source baseline is intentionally weak; exact count by difficulty matters.",
            "Question acceptance is independent model judgment, not formal equivalence.",
            "Media roles represent simulated observations, never real perception.",
            "Structural and text signatures diagnose diversity, not sufficient novelty.",
        ],
    }
    knowledge_scenes = [
        scene for scene in scenes
        if scene.get("problem_spec", {}).get("reasoning_pattern")
        == "task_plan"
    ]
    if knowledge_scenes:
        role_counts = Counter(
            task["role"]
            for scene in knowledge_scenes
            for task in scene["problem_spec"]["macro_plan"]["macro_tasks"]
        )
        hop_counts = Counter(
            scene["problem_spec"]["macro_plan"].get(
                "hops", len(scene["problem_spec"]["macro_plan"].get("real_facts", []))
            )
            for scene in knowledge_scenes
        )
        macro_counts = Counter(
            len(scene["problem_spec"]["macro_plan"]["macro_tasks"])
            for scene in knowledge_scenes
        )
        sources_pass = sum(
            all(row["changing_source_changes_answer"]
                for row in scene.get("difficulty_audit", {}).get(
                    "counterfactual_source_tests", {}).values())
            for scene in knowledge_scenes
        )
        current_scenes = knowledge_scenes
        current_audits = [
            scene.get("difficulty_audit", {}).get("macro_first_audit", {}).get(
                "candidate_information_necessity", {}
            ) for scene in current_scenes
        ]
        sizes = [
            len(scene["problem_spec"]["macro_plan"]["macro_tasks"])
            for scene in current_scenes
        ]
        answer_value_counts = {}
        for scene in current_scenes:
            goal_spec = scene["problem_spec"]["macro_plan"].get(
                "goal_spec", {}
            )
            output = goal_spec.get("output_spec", {})
            if not output:
                continue
            answer = scene["gold_answer"][0]["answer"]
            for name, semantic in output["bindings"].items():
                value = answer[name] if isinstance(answer, dict) else answer
                encoded = json.dumps(value, sort_keys=True, ensure_ascii=False)
                answer_value_counts.setdefault(semantic, Counter())[encoded] += 1
        from environment.task_construction.auditing.quality_metrics import summarize_decision_opportunities
        from environment.task_construction.auditing.quality_metrics import summarize_grounded_evidence
        decision_opportunities = summarize_decision_opportunities(current_scenes)
        grounded_evidence = summarize_grounded_evidence(current_scenes)
        answer_diversity = {
            semantic: {
                "count": sum(freq.values()),
                "unique_values": len(freq),
                "most_common_count": freq.most_common(1)[0][1],
                "most_common_share": round(
                    freq.most_common(1)[0][1]/sum(freq.values()), 4
                ),
                "potential_answer_shortcut": (
                    semantic not in {"conclusion", "higher_source"}
                    and sum(freq.values()) >= 5 and (
                        len(freq) < 4 or
                        freq.most_common(1)[0][1]/sum(freq.values()) > 0.45
                    )
                ),
            }
            for semantic, freq in sorted(answer_value_counts.items())
        }
        data["knowledge_world_grounding"] = {
            "single_task_plan": {
                "scenes": len(current_scenes),
                "necessity_passed": sum(
                    row.get("passed", False) for row in current_audits
                ),
                "mode_distribution": dict(Counter(
                    s["problem_spec"]["macro_plan"]["mode"]
                    for s in current_scenes
                )),
                "event_condition_distribution": dict(Counter(
                    (f"{c['field']}:{c['op']}:{c['value']}" if c else "none")
                    for x in current_scenes
                    for c in [x["problem_spec"]["macro_plan"].get("condition")]
                )),
                "goal_profile_distribution": dict(Counter(
                    x["problem_spec"]["macro_plan"].get(
                        "goal_spec", {}).get("source_profile", "unknown")
                    for x in current_scenes
                )),
                "goal_output_distribution": dict(Counter(
                    x["problem_spec"]["macro_plan"]["goal_spec"][
                        "output_spec"]["kind"]
                    for x in current_scenes
                    if "output_spec" in x["problem_spec"]["macro_plan"].get(
                        "goal_spec", {}
                    )
                )),
                "goal_operation_distribution": dict(Counter(
                    node["op"]
                    for x in current_scenes
                    for node in x["problem_spec"]["macro_plan"].get(
                        "goal_spec", {}).get("operations", [])
                )),
                "goal_operation_output_pairs": dict(Counter(
                    ",".join(
                        node["op"]
                        for node in x["problem_spec"]["macro_plan"][
                            "goal_spec"]["operations"]
                        if node["op"] != "lookup"
                    ) + " -> " + x["problem_spec"]["macro_plan"][
                        "goal_spec"]["output_spec"]["kind"]
                    for x in current_scenes
                    if "output_spec" in x["problem_spec"]["macro_plan"].get(
                        "goal_spec", {}
                    )
                )),
                "semantic_output_fields": dict(Counter(
                    semantic
                    for x in current_scenes
                    for semantic in x["problem_spec"]["macro_plan"].get(
                        "goal_spec", {}).get("output_spec", {}).get(
                        "bindings", {}).values()
                )),
                "capability_combinations": dict(Counter(
                    "+".join(x["problem_spec"]["macro_plan"].get(
                        "goal_spec", {}).get("capabilities", [])) or "entity_only"
                    for x in current_scenes
                )),
                "answer_value_diversity": answer_diversity,
                "macro_decision_opportunities": decision_opportunities,
                "grounded_evidence": grounded_evidence,
                "answer_shortcut_warning_fields": sorted(
                    field for field, stats in answer_diversity.items()
                    if stats["potential_answer_shortcut"]
                ),
                "goal_answer_type_distribution": dict(Counter(
                    x["problem_spec"]["macro_plan"]["goal"]["answer_type"]
                    for x in current_scenes
                )),
                "macro_task_count_range": [
                    min(sizes, default=0), max(sizes, default=0)
                ],
                "mean_macro_tasks": (
                    round(sum(sizes)/len(sizes), 3) if sizes else 0
                ),
                "event_fields_causal": sum(
                    row.get("event_field_necessary") is True
                    for row in current_audits
                ),
                "real_fork_causal": sum(
                    row.get("real_fork_necessary") is True
                    for row in current_audits
                ),
                "non_target_field_substitution_passed": sum(
                    row.get("non_target_field_substitution", {}).get(
                        "passed", False
                    ) for row in current_audits
                ),
                "eligibility_cases": sum(
                    s["problem_spec"]["macro_plan"].get("condition")
                    is not None for s in current_scenes
                ),
                "calibrated_difficulty_profiles": {
                    level: {
                        "scenes": len(items),
                        "mean_macro_tasks": round(sum(
                            i["macro_graph"]["macro_task_count"]
                            for i in items
                        ) / len(items), 3) if items else 0,
                        "mean_dependency_depth": round(sum(
                            i["macro_graph"]["critical_path_depth"]
                            for i in items
                        ) / len(items), 3) if items else 0,
                        "mean_real_yago_hops": round(sum(
                            i["problem_spec"]["macro_plan"]["hops"]
                            for i in items
                        ) / len(items), 3) if items else 0,
                    }
                    for level in ("medium", "hard")
                    for items in [[
                        s for s in current_scenes
                        if s["problem_spec"]["difficulty_target"] == level
                    ]]
                },
                "question_topic_distribution": dict(Counter(
                    s["problem_spec"]["scenario"]["topic"]
                    for s in current_scenes
                )),
                "semantic_grounding": {
                    "scenes": sum(
                        s["problem_spec"]["macro_plan"].get(
                            "semantic_grounding_policy"
                        ) == "goal_constrained_yago_grounding_v1"
                        for s in current_scenes
                    ),
                    "goal_profile_distribution": dict(Counter(
                        s["problem_spec"]["macro_plan"]["goal"][
                            "semantic"]["profile"]
                        for s in current_scenes
                        if s["problem_spec"]["macro_plan"].get(
                            "semantic_grounding_policy"
                        ) == "goal_constrained_yago_grounding_v1"
                    )),
                    "domain_distribution": dict(Counter(
                        s["problem_spec"]["macro_plan"]["goal"][
                            "semantic"]["domain"]
                        for s in current_scenes
                        if s["problem_spec"]["macro_plan"].get(
                            "semantic_grounding_policy"
                        ) == "goal_constrained_yago_grounding_v1"
                    )),
                    "fictional_worlds": sum(
                        s["problem_spec"]["macro_plan"]["world_binding"][
                            "candidate_paths"
                        ][s["problem_spec"]["macro_plan"]["world_binding"][
                            "target_case"]][0]["origin"] == "synthetic"
                        for s in current_scenes
                    ),
                    "composed_motif_worlds": sum(
                        s["problem_spec"]["macro_plan"].get(
                            "knowledge_world_mode"
                        ) == "compose" for s in current_scenes
                    ),
                    "shared_context_worlds": sum(
                        "context_version" in s["problem_spec"]["macro_plan"][
                            "world_binding"
                        ].get("world_model", {})
                        for s in current_scenes
                    ),
                    "required_shared_relation_worlds": sum(
                        bool(s["problem_spec"]["macro_plan"][
                            "world_binding"
                        ].get("world_model", {}).get(
                            "required_context_relation"
                        )) for s in current_scenes
                    ),
                    "macro_goal_questions": sum(
                        s["problem_spec"]["macro_plan"].get(
                            "question_surface_policy"
                        ) == "macro_goal_reference_card"
                        for s in current_scenes
                    ),
                    "reference_cards_in_public_view": sum(
                        s["public"].get("task_input") ==
                        s["problem_spec"].get("task_input") and
                        "task_input" in s["public"]
                        for s in current_scenes
                    ),
                    "joint_candidate_profile_scenes": sum(
                        s["problem_spec"]["macro_plan"].get("relation_profile") == "joint_candidates"
                        for s in current_scenes
                    ),
                    "joint_candidate_structural_pass": sum(
                        s["difficulty_audit"].get("evidence_relation_audit", {}).get("passed") is True
                        for s in current_scenes
                    ),
                    "natural_reference_cards": sum(
                        s["public"].get("task_input", {}).get("version")
                        == "macro_goal_reference_card"
                        for s in current_scenes
                    ),
                    "mean_question_characters": (
                        round(sum(len(s["question"]) for s in current_scenes)
                              / len(current_scenes), 1)
                        if current_scenes else None
                    ),
                    "required_shared_relation_necessity_passed": sum(
                        s["difficulty_audit"]["macro_first_audit"][
                            "candidate_information_necessity"
                        ].get("required_shared_relation_necessary") is True
                        for s in current_scenes
                    ),
                    "keyed_event_worlds": sum(
                        bool(s["problem_spec"]["macro_plan"][
                            "world_binding"
                        ].get("world_model", {}).get(
                            "keyed_event_relation_version"
                        )) for s in current_scenes
                    ),
                    "keyed_event_wrong_key_audit_passed": sum(
                        s["difficulty_audit"]["macro_first_audit"][
                            "candidate_information_necessity"
                        ].get("keyed_event_dependency", {}).get(
                            "passed", False
                        ) for s in current_scenes
                    ),
                    "shared_context_entity_groups": sum(
                        s["problem_spec"]["macro_plan"]["world_binding"].get(
                            "world_model", {}
                        ).get("profile", {}).get("shared_context_group_count", 0)
                        for s in current_scenes
                    ),
                    "context_relations": sum(
                        len(s["problem_spec"]["macro_plan"][
                            "world_binding"
                        ].get("world_model", {}).get("context_relations", []))
                        for s in current_scenes
                    ),
                    "source_records_with_context": sum(
                        "document_context" in obs
                        for s in current_scenes
                        for source in s["world"]["sources"].values()
                        for obs in source["observations"]
                    ),
                    "excluded_yago_nonacademic_field_labels": max((
                        s["problem_spec"]["macro_plan"]["world_binding"].get(
                            "world_model", {}
                        ).get("profile", {}).get(
                            "rejected_nonacademic_field_labels", 0
                        )
                        for s in current_scenes
                    ), default=0),
                    "observed_motif_predicate_coverage": dict(Counter(
                        key for scene in current_scenes
                        for key, count in scene["problem_spec"]["macro_plan"][
                            "world_binding"].get("world_model", {}).get(
                                "profile", {}).get(
                                    "observed_predicate_counts", {}
                                ).items()
                        if count
                    )),
                    "loaded_graph_uniqueness_verified": sum(
                        s["problem_spec"]["macro_plan"][
                            "world_binding"].get(
                                "semantic_audit", {}
                            ).get("loaded_yago_singleton_witness", False)
                        for s in current_scenes
                    ),
                    "sampling_attempts": sum(
                        s["problem_spec"]["macro_plan"][
                            "world_binding"].get(
                                "semantic_audit", {}
                            ).get("attempts", 0)
                        for s in current_scenes
                    ),
                    "scope": (
                        "In compose mode, observed YAGO relation types and "
                        "type-filtered vocabulary are recombined into novel "
                        "Worlds. New scenes use one existing discovery source "
                        "to expose a required shared relation; event-mode scenes "
                        "add a canonical project-event-subject relation and "
                        "upstream-keyed event lookup, without full-ledger scans. "
                        "Other context edges remain non-required. "
                        "In witnessed mode, YAGO uniqueness is checked only "
                        "against the bounded loaded fact sample."
                    ),
                },
                "nested_legacy_specs": sum(
                    any("backbone" in k for k in s["problem_spec"])
                    for s in current_scenes
                ),
                "note": (
                    "One Task Plan grounds either a witnessed YAGO path or a "
                    "new typed World composed from YAGO relation motifs. "
                    "No historical generator Specs are nested."
                ),
            },
            "version": "task_plan",
            "pattern_distribution": dict(Counter(
                scene["problem_spec"]["reasoning_pattern"]
                for scene in knowledge_scenes
            )),
            "scenes": len(knowledge_scenes),
            "yago_relation_hops_histogram": dict(sorted(hop_counts.items())),
            "macro_count_histogram": dict(sorted(macro_counts.items())),
            "macro_roles": dict(sorted(role_counts.items())),
            "all_source_counterfactuals_passed": sources_pass,
            "all_handoffs_necessary": sum(
                scene.get("difficulty_audit", {}).get(
                    "macro_first_audit", {}).get(
                    "handoff_counterfactuals", {}).get(
                    "all_handoffs_necessary", False)
                for scene in knowledge_scenes
            ),
            "provenance_note": (
                "YAGO triples are sampled from a local RDF file and frozen "
                "as provenance-bearing witnesses; synthetic dossier "
                "observations are fictional information carriers. Strict "
                "Replay is self-contained, not independent online YAGO verification."
            ),
            "scope": "Maintained output-first Task Plan; synthetic evidence, not verified media.",
        }
    relation_audits = [s.get("difficulty_audit", {}).get("realized_evidence_relations")
                       for s in scenes]
    relation_audits = [a for a in relation_audits if a is not None]
    if relation_audits:
        joint_audits = [s["difficulty_audit"]["evidence_relation_audit"]
                        for s in scenes if s.get("difficulty_audit", {}).get("realized_evidence_relations", {}).get("joint_candidate_constraint")]
        data["realized_evidence_relations"] = {
            "audited_scenes": len(relation_audits),
            "passed": sum(a["passed"] for a in relation_audits),
            "claim_overlap_scenes": sum(a["independent_shared_claims"] > 0 for a in relation_audits),
            "independent_shared_claims": sum(a["independent_shared_claims"] for a in relation_audits),
            "joint_constraint_scenes": sum(a["joint_candidate_constraint"] for a in relation_audits),
            "joint_and_overlap_scenes": sum(a["joint_candidate_constraint"] and a["independent_shared_claims"] > 0 for a in relation_audits),
            "cross_wave_overlap_pairs": sum(a["cross_wave_overlap_pairs"] for a in relation_audits),
            "joint_constraint_set_shapes": dict(Counter(
                str(a["candidate_set_sizes"]) for a in joint_audits)),
            "joint_constraint_pair_shapes": dict(Counter(
                str(a["pairwise_intersection_sizes"]) for a in joint_audits)),
            "necessary_handoffs": sum(s["difficulty_audit"]["macro_first_audit"]["handoff_counterfactuals"]["sensitive_edges"] for s in scenes),
            "scope": "private_executed_clean_relations_not_public_witness",
        }
        compact_audits = [a for a in relation_audits if "direct_claim_counts" in a]
        if compact_audits:
            counts = [n for a in compact_audits for n in a["direct_claim_counts"].values()]
            data["realized_evidence_relations"].update({
                "compact_claim_scenes": len(compact_audits),
                "direct_claim_count_histogram": dict(sorted(Counter(counts).items())),
                "mean_direct_claims_per_macro": round(sum(counts) / len(counts), 3),
                "cross_wave_overlap_scenes": sum(a["cross_wave_overlap_pairs"] > 0 for a in compact_audits),
                "overlap_attributes": dict(Counter(
                    p["claim_attribute"] for a in compact_audits
                    for p in a["claim_overlap_pairs"] if p["independent_agreements"])),
            })
        chains = [a["relation_chain_delivery"] for a in relation_audits
                  if "relation_chain_delivery" in a]
        if chains:
            data["realized_evidence_relations"]["relation_chain_delivery"] = {
                "audited_scenes": len(chains),
                "passed": sum(a["passed"] for a in chains),
                "scenes_with_retained_chains": sum(a["retained_relation_macros"] > 0 for a in chains),
                "retained_relation_macros": sum(a["retained_relation_macros"] for a in chains),
                "checked_rows": sum(a["checked_rows"] for a in chains),
                "verified_dependency_links": sum(a["verified_dependency_links"] for a in chains),
            }
        from .evidence_relations import audit_scoped_observation_delivery
        scoped = [audit for scene in scenes
                  if (audit := audit_scoped_observation_delivery(scene)) is not None]
        if scoped:
            data["realized_evidence_relations"]["scoped_observation_delivery"] = {
                "audited_scenes": len(scoped),
                "passed": sum(a["passed"] for a in scoped),
                **{key: sum(a[key] for a in scoped) for key in (
                    "checked_observation_rows", "distinct_observation_scopes",
                    "entities_with_multiple_observations", "entities_with_multiple_years",
                    "distinct_cited_origins")},
                "issue_counts": dict(Counter(issue for a in scoped for issue in a["issues"])),
                "scope": "private_executed_observation_records_not_public_report_witness",
            }
        if len(relation_audits) == len(scenes):
            data.pop("difficulty_distribution", None)
            data.get("answer_value_diversity", {}).pop("by_difficulty", None)
            data.get("knowledge_world_grounding", {}).get("single_task_plan", {}).pop(
                "calibrated_difficulty_profiles", None)
    context_audits = [s.get("difficulty_audit", {}).get("contextual_evidence_audit") for s in scenes]
    context_audits = [a for a in context_audits if a is not None]
    if context_audits:
        data["contextual_evidence"] = {
            "audited_scenes": len(context_audits),
            "passed": sum(a["passed"] for a in context_audits),
            "goal_execution_invariant_scenes": sum(a["goal_execution_invariant"] for a in context_audits),
            "scenes_with_selected_context": sum(a["selected_context_records"] > 0 for a in context_audits),
            "scenes_with_selected_cross_report_relations": sum(a["selected_cross_report_relation_anchors"] > 0 for a in context_audits),
            **{k: sum(a[k] for a in context_audits) for k in (
                "records", "acquired_context_records", "selected_context_records",
                "selected_cross_report_relation_anchors", "macros_with_selected_context")},
            "profile_counts": dict(Counter(p for a in context_audits for p,n in a.get("profile_counts",{}).items() for _ in range(n))),
            "selected_attribute_counts": dict(Counter(f for a in context_audits for f,n in a.get("selected_attribute_counts",{}).items() for _ in range(n))),
            "scope": "private_acquired_relational_context_not_public_witness_or_benign_capacity",
        }
    return data

def production_report(report: dict) -> dict:
    """Project the audited report without changing acceptance or replay gates."""
    fields = (
        "status", "question_publishable", "question_failed_fallback",
        "pipeline", "checked", "replay_pass", "replay_fail", "issue_counts",
        "first_failures", "goal_family_distribution",
        "semantic_reasoning_pattern_distribution", "source_modality_distribution",
        "scenario_authoring", "question_review", "question_rejections",
        "macro_first", "realized_evidence_relations", "contextual_evidence", "interpretation_limits",
    )
    result = {k: report[k] for k in fields if k in report}
    sections = {
        "answer_diversity": (
            "distinct_exact_answer_sets", "largest_identical_answer_set", "scope",
        ),
        "question_surface": (
            "semantic_language_warnings", "reference_copying",
            "unique_normalized_questions", "duplicate_normalized_questions",
            "unique_abstract_shapes", "scope",
        ),
        "macro_graph_diversity": (
            "distinct_executable_graph_signatures", "maximum_repeated_graph_count",
            "task_count_histogram", "mean_macro_task_count", "mean_dependency_edges",
            "graph_to_question_contract_failures", "scope",
        ),
        "evidence_acquisition": (
            "scenes_with_keyed_acquisition", "keyed_lookup_count",
            "task_plan_keyed_source_contract_mismatches",
            "mean_evidence_acquisition_depth", "scope",
        ),
        "reasoning": (
            "media_specific_observation_predicates_used", "semantic_pattern_count",
            "unique_structural_program_signatures", "mean_operator_depth",
            "mean_macro_task_count", "mean_macro_dependency_depth",
            "one_source_shortcut_policy",
        ),
    }
    for name, keys in sections.items():
        if name in report:
            result[name] = {k: report[name][k] for k in keys if k in report[name]}
    # Aggregate historical difficulty bins, rather than pretending that the
    # maintained generator uses difficulty quotas.
    if "reasoning" in report:
        reasoning = report["reasoning"]
        for old, new in (
            ("one_source_shortcut_success_by_difficulty", "one_source_shortcut_successes"),
            ("source_counterfactual_full_pass_by_difficulty", "source_counterfactual_full_pass"),
        ):
            if old in reasoning:
                result["reasoning"][new] = sum(reasoning[old].values())
    grounding = report.get("knowledge_world_grounding")
    if grounding is not None:
        keys = ("scenes", "pattern_distribution", "yago_relation_hops_histogram",
                "macro_count_histogram", "macro_roles", "all_source_counterfactuals_passed",
                "all_handoffs_necessary", "provenance_note", "scope")
        result["knowledge_world_grounding"] = {k: grounding[k] for k in keys if k in grounding}
        plan = grounding.get("single_task_plan")
        if plan is not None:
            keys = ("scenes", "necessity_passed", "mode_distribution",
                    "event_condition_distribution", "goal_output_distribution", "goal_operation_distribution",
                    "capability_combinations", "macro_decision_opportunities",
                    "grounded_evidence", "answer_shortcut_warning_fields",
                    "macro_task_count_range", "mean_macro_tasks",
                    "question_topic_distribution")
            result["knowledge_world_grounding"]["single_task_plan"] = {
                k: plan[k] for k in keys if k in plan}
    result["report_layout"] = "production_quality_v1"
    return result
