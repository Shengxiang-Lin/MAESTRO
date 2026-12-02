"""Read-only audit of evidence opportunities in reviewed Canonical banks."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from environment.persistence import read_jsonl, file_digest
from environment.trajectory_synthesis.subagent.realize import realize_scene, _fact_index
from environment.trajectory_synthesis.subagent.auxiliary_evidence import analyze_record_context, visible_context_claims
from environment.evidence_intervention.inspection.goal_assessment import static_consumer_requirements
from environment.evidence_intervention.state_machine import ExecutionState


def _native_selected_pair(contract, parent, child):
    """One selected compact-only pair, using the same subject/handoff scope.

    A proposed pair is not a visible report or a nonblocking proof.
    Avoid double-counting typed records that repeat the compact claim.
    """
    if parent.get("catalog_records") or child.get("catalog_records"):
        return None
    field = contract["condition"]["field"]
    selected = []
    for record, source in zip((parent, child), (contract["parent_source"], contract["source"])):
        claim = record.get("compact_event_claim") or {}
        rows = record.get("answer_with_provenance") or []
        refs = claim.get("fact_refs") or []
        if (len(rows) != 1 or len(refs) != 1 or not refs[0].startswith(source + ":")
                or refs[0] not in rows[0]["source_fact_refs"]
                or claim.get("attribute") != field or claim.get("value") is None):
            return None
        selected.append(claim)
    p, c = selected
    if (p["subject"] != c["subject"] or p["value"] != c["value"]
            or parent["answer_with_provenance"][0]["values"].get(contract["subject_field"]) != p["subject"]
            or not child["answer_with_provenance"][0]["values"].get("entity_0")
            or p["fact_refs"][0] not in child["answer_with_provenance"][0]["source_fact_refs"]):
        return None
    return selected


def _native_pair_visible(contract, selected, parent, child):
    """Rebind both proposed assertions to reviewed, actually cited Results."""
    from environment.evidence_intervention.inspection.goal_support import _compact_prior_claims
    from environment.evidence_intervention.reporting.surface import delivered_records
    rows, public = [], []
    for report in (parent, child):
        finish = (report or {}).get("finish_result") or {}
        # The reviewed artifact stores a private trace object; Main receives
        # only its narrative. Audit exactly that narrative, not private atoms.
        trace = report.get("trace_summary")
        narrative = trace.get("narrative") if isinstance(trace, dict) else trace
        public.append({"finish_result": finish, "trace_summary": narrative})
        records = delivered_records(finish.get("result"))
        if finish.get("status") != "done" or not records or len(records) != 1:
            return False
        rows.append(records[0])
    if (rows[0]["values"].get(contract["subject_field"]) != selected[0]["subject"]
            or not rows[1]["values"].get("entity_0")):
        return False
    actual = _compact_prior_claims(contract, *public, rows, selected[0]["subject"])
    return bool(actual and all(all(witness.get(k) == claim[k] for k in
                    ("subject", "attribute", "value", "fact_refs"))
                    for witness, claim in zip(actual, selected)))


def audit_opportunities(scenes_path, reports_path=None, episodes_path=None):
    scenes = read_jsonl(Path(scenes_path))
    if not scenes or len({s["task_id"] for s in scenes}) != len(scenes):
        raise ValueError("opportunity_requires_unique_scenes")
    reports = {}
    if reports_path is not None:
        for report in read_jsonl(Path(reports_path)):
            key = (report["scene_task_id"], report["macro_task_id"])
            if key in reports:
                raise ValueError("opportunity_duplicate_report")
            reports[key] = report
    counts, fields, roles = Counter(), Counter(), Counter()
    projected_fields, unused_fields = Counter(), Counter()
    by_scene, details = {}, []
    comparable = defaultdict(list)
    relational = Counter()
    contract_counts = Counter()
    support_counts = Counter()
    support_by_surface = defaultdict(Counter)
    from environment.task_construction.execution.alternative_access import (
        descriptor, alternative_route, alternative_source_id, INDEPENDENT,
    )
    route_counts = Counter()
    route_policies = Counter()
    for scene in scenes:
        sid = scene["task_id"]
        tasks = {task["task_id"]: task for task in scene["macro_graph"]["tasks"]}
        waves = {tid: i for i, wave in enumerate(scene["macro_graph"]["reference_waves"], 1) for tid in wave}
        facts = _fact_index(scene["world"])
        current = Counter()
        scoped_contracts = {}
        # realize_scene performs strict replay, including context provenance
        # and complete goal-execution invariance, before using stored audit data.
        teacher = realize_scene(scene)
        route = descriptor(scene["problem_spec"])
        if route is not None:
            route_counts["scenes_with_routes"] += 1
            route_policies[route["policy"]] += 1
            current["alternative_acquisition_available"] += 1
            if alternative_route(route) == INDEPENDENT:
                # realize_scene validated the frozen independent-source audit,
                # including full-goal replay with the primary source removed.
                # This measures available acquisition, NOT returned evidence.
                route_counts["independent_scenes"] += 1
                route_counts["independent_full_goal_replay_passed"] += 1
                alt_id = alternative_source_id(route)
                alt = scene["world"]["acquisition_alternatives"][alt_id]
                route_counts["independent_available_records"] += len(alt["observations"])
                current["independent_acquisition_available"] += 1
                route_counts["canonical_reference_uses_independent_source"] += any(
                    ref.startswith(alt_id + ":")
                    for record in teacher["macro_tasks"]
                    for row in record["answer_with_provenance"]
                    for ref in row["source_fact_refs"])
        context_audit = scene.get("difficulty_audit", {}).get("contextual_evidence_audit")
        if context_audit is not None:
            relational["audited_scenes"] += 1
            relational["goal_execution_invariant_scenes"] += context_audit["goal_execution_invariant"]
            relational["scenes_with_selected_context"] += context_audit["selected_context_records"] > 0
            relational["scenes_with_selected_cross_report_relations"] += context_audit["selected_cross_report_relation_anchors"] > 0
            for key in ("records", "acquired_context_records", "selected_context_records",
                        "selected_cross_report_relation_anchors", "macros_with_selected_context"):
                relational[key] += context_audit[key]
        # Distinguish already-acquired redundant constraint support from
        # mirror endpoints and optional catalog fields. These are structural
        # opportunities, not published counterfactual labels.
        from environment.task_construction.execution.field_contract import prior_constraint_support
        from environment.trajectory_synthesis.subagent.catalog_context import parse_catalog
        from environment.evidence_intervention.reporting.surface import delivered_records
        record_by_task={r["macro_task_id"]:r for r in teacher["macro_tasks"]}
        condition=scene["problem_spec"]["macro_plan"].get("condition") or {}
        for tid in tasks:
            contract=prior_constraint_support(scene,tid,condition.get("field"))
            if not contract:
                continue
            support_counts["structural_contracts"]+=1
            pid=contract["parent_task_id"]
            field=condition["field"]
            parent_record, child_record = record_by_task[pid], record_by_task[tid]
            native = _native_selected_pair(contract, parent_record, child_record)
            if native:
                surface = support_by_surface["native_compact"]
                surface["selected_record_pairs"] += 1
                support_counts["selected_record_pairs"] += 1
                refs = {c["fact_refs"][0] for c in native}
                roots = {obs.get("evidence_origin_id") for source in scene["world"]["sources"].values()
                         for obs in source["observations"] if set(obs["fact_refs"]) & refs}
                if len(roots) == 2 and None not in roots:
                    surface["distinct_origin_selected_pairs"] += 1
                    support_counts["distinct_origin_selected_pairs"] += 1
                    if _native_pair_visible(contract, native, reports.get((sid,pid), {}),
                                            reports.get((sid,tid), {})):
                        surface["cited_visible_pairs"] += 1
                        support_counts["cited_visible_pairs"] += 1
                        current["cited_goal_support_pairs"] += 1
                continue
            def pairs_for(a,b):
                return [(p,c) for p in a for c in b
                        if p["subject_field"]==c["subject_field"]=="event_id"
                        and p["subject"]==c["subject"]
                        and field in p["values"] and field in c["values"]
                        and p["values"][field] is not None and p["values"][field]==c["values"][field]
                        and any(link["parent_fact_ref"]==p["source_fact_ref"] and field in link["shared_fields"]
                                for link in c["reference_relations"])]
            pairs=pairs_for(record_by_task[pid].get("catalog_records",[]),
                            record_by_task[tid].get("catalog_records",[]))
            surface = support_by_surface["typed_context"]
            surface["selected_record_pairs"]+=len(pairs)
            support_counts["selected_record_pairs"]+=len(pairs)
            for p,c in pairs:
                roots={obs.get("evidence_origin_id") for source in scene["world"]["sources"].values()
                       for obs in source["observations"]
                       if set(obs["fact_refs"]) & {p["source_fact_ref"],c["source_fact_ref"]}}
                if len(roots)!=2 or None in roots:
                    continue
                support_counts["distinct_origin_selected_pairs"]+=1
                surface["distinct_origin_selected_pairs"]+=1
                def public_record(tid,record):
                    old=reports.get((sid,tid)) or {}
                    finish=old.get("finish_result") or {}
                    parsed=parse_catalog(finish.get("summary"))
                    rows=delivered_records(finish.get("result"))
                    return (finish.get("status")=="done" and record in (parsed or {}).get("records",[])
                            and bool(rows and any(record["source_fact_ref"] in row.get("source_fact_refs",[]) for row in rows)))
                if public_record(pid,p) and public_record(tid,c):
                    support_counts["cited_visible_pairs"]+=1
                    surface["cited_visible_pairs"]+=1
                    current["cited_goal_support_pairs"]+=1
        for record in teacher["macro_tasks"]:
            tid = record["macro_task_id"]
            task = tasks[tid]
            from environment.task_construction.execution.field_contract import macro_field_contract
            contract = macro_field_contract(scene, tid)
            scoped_contracts[tid] = contract
            contract_counts["macros_with_known_contract" if contract else "macros_with_unknown_contract"] += 1
            if contract:
                for scope in contract["sources"].values():
                    contract_counts["source_scopes"] += 1
                    for role in ("execution_required_fields", "handoff_required_fields", "constraint_required_fields",
                                 "decision_required_fields", "optional_fields", "strictly_optional_fields"):
                        contract_counts[role] += len(scope[role])
            context = analyze_record_context(scene, task, record["answer_with_provenance"],
                                              record["trace_summary"]["steps"], facts)
            consumers = static_consumer_requirements(tasks, tid, ExecutionState.required_parent_fields)
            live = {f for child in consumers for f in child["required_fields"]} if consumers is not None else None
            unused = sorted(set(context["handoff_fields"]) - live) if live is not None else None
            old = reports.get((sid, tid))
            if old is not None and (old.get("report_authoring", {}).get("status") != "accepted"
                                    or old.get("output_schema") != record["output_schema"]
                                    or old.get("answer_with_provenance") != record["answer_with_provenance"]):
                raise ValueError("opportunity_reviewed_report_drift:" + sid + ":" + tid)
            actual = visible_context_claims((old or {}).get("finish_result", {}).get("summary"))
            projected_fields.update(context["projected_away_fields"])
            unused_fields.update(unused or [])
            proposed = context["public_context_claims"]
            current["macros"] += 1
            current["macros_with_projected_fields"] += bool(context["projected_away_fields"])
            current["macros_with_unused_handoff_fields"] += bool(unused)
            current["macros_with_unknown_consumer_contract"] += consumers is None
            current["macros_with_context_opportunity"] += bool(proposed)
            current["proposed_context_claims"] += len(proposed)
            current["context_claims_with_acquired_alternatives"] += sum(
                x["acquired_alternative_count"] > 0 for x in context["context_candidates"]
                if x["claim"] in proposed)
            current["reports_available"] += old is not None
            current["explicit_context_claims_already_visible"] += sum(c in actual for c in proposed)
            for c in proposed:
                fields[c["attribute"]] += 1
                roles[task.get("macro_role") or "unknown"] += 1
                comparable[(sid, c["subject_field"], c["subject"], c["attribute"])].append(
                    (tid, c["fact_refs"][0].split(":", 1)[0], waves[tid]))
            from environment.task_construction.execution.field_contract import contextual_field_role
            contextual_roles = []
            for catalog_record in record.get("catalog_records", []):
                field_roles = {f: contextual_field_role(scene, tasks, tid, catalog_record, {f},
                                     contracts=scoped_contracts) for f in sorted(catalog_record["values"])}
                for role in field_roles.values():
                    contract_counts["selected_context_" + role] += 1
                contextual_roles.append({"source_fact_ref": catalog_record["source_fact_ref"],
                                         "subject_field": catalog_record["subject_field"], "field_roles": field_roles})
            details.append({"scene_task_id": sid, "macro_task_id": tid, "feedback_round": waves[tid],
                "consumer_requirements": consumers, "unused_handoff_fields": unused,
                "existing_reviewed_report": old is not None, "field_contract": contract,
                "selected_context_field_roles": contextual_roles, **context})
        by_scene[sid] = dict(current)
        counts.update(current)
    pairs = [items for items in comparable.values()
             if len({item[1] for item in items}) > 1 and len({item[0] for item in items}) > 1]
    public_goal = None
    if episodes_path is not None:
        from environment.evidence_intervention.inspection.public_goal import audit_public_goals
        public_goal = audit_public_goals(scenes, read_jsonl(Path(episodes_path)))
    return {"status": "done", "schema": "maestro.evidence_opportunity_audit",
            **({"public_goal_replay": public_goal} if public_goal is not None else {}),
            "private_only": True, "scenes": len(scenes),
            "input_sha256": {"scenes": file_digest(scenes_path),
                             **({"reports": file_digest(reports_path)} if reports_path is not None else {}),
                             **({"episodes": file_digest(episodes_path)} if episodes_path is not None else {})},
            "projected_field_macro_counts": dict(projected_fields),
            "unused_handoff_field_macro_counts": dict(unused_fields),
            "counts": dict(counts), "field_contract_counts": dict(contract_counts),
            "goal_support": {**{k:support_counts[k] for k in ("structural_contracts","selected_record_pairs",
                       "distinct_origin_selected_pairs","cited_visible_pairs")},
                       "by_surface": {name: {k: support_by_surface[name][k] for k in (
                           "selected_record_pairs", "distinct_origin_selected_pairs", "cited_visible_pairs")}
                           for name in ("native_compact", "typed_context")},
                       "limits":"Selected and cited prior eligibility opportunities, not accepted interventions or evidence of general multi-Macro substitution. Compact-only and typed surfaces are counted once."},
            "alternative_acquisition": {
                **{k: route_counts[k] for k in (
                    "scenes_with_routes", "independent_scenes",
                    "independent_full_goal_replay_passed", "independent_available_records",
                    "canonical_reference_uses_independent_source")},
                "by_policy": dict(sorted(route_policies.items())),
                "limits": "Available, replay-validated OR routes are not acquired public evidence, redundant support, or accepted intervention labels.",
            },
            "context_by_field": dict(fields), "context_by_macro_role": dict(roles),
            **({"relational_context": dict(relational)} if relational else {}),
            "scenes_with_context_opportunity": sum(v["macros_with_context_opportunity"] > 0 for v in by_scene.values()),
            "scenes_with_acquired_context_alternatives": sum(v["context_claims_with_acquired_alternatives"] > 0 for v in by_scene.values()),
            "opportunities": {
                "I1_context_coverage_anchors": counts["proposed_context_claims"],
                "I2_context_alternative_anchors": counts["context_claims_with_acquired_alternatives"],
                "II1_cross_source_subject_attribute_groups": len(pairs),
                "I3_II2_II3": "require explicit local constraints, dependency or joint witnesses; not inferred from projected fields"
            },
            "by_scene": by_scene, "macros": details,
            "limits": "Opportunity counts are not Benign candidates or proof of invariance; cross-source groups are not proof of independent origins. No model calls or changes to Canonical inputs."}
