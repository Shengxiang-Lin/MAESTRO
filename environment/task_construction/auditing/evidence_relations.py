"""Offline structural validation of the opt-in public joint candidate contract.

The private replay proves clean task necessity and a hypothetical single
substitution opportunity; it does not establish a published Stage-4 witness.
"""
from itertools import combinations
from collections import defaultdict
from environment.task_construction.planning.task_plan import COMPACT_CLAIMS
from environment.task_construction.planning.evidence_plan import (
    JOINT_CANDIDATES, JOINT_CANDIDATES_RULE,
)


def audit_evidence_relations(scene):
    plan = scene["problem_spec"]["macro_plan"]
    tasks = [t for t in plan["macro_tasks"] if t["operation"] == "match_clues"]
    ids = ["work_" + t["macro_id"] for t in tasks]
    lookup = {r["task_id"]: r for r in scene["task_feedback"]}
    card = scene.get("public", {}).get("task_input", {})
    scopes = [set(t["source_scope"]) for t in tasks]
    identify = [t for t in plan["macro_tasks"] if t["operation"] == "identify_project"]
    reference = plan.get("reference_acquisition")
    def independent_candidates(task):
        return all(reference and parent == reference["macro_id"]
                   for parent in task["depends_on"])
    valid = (
        plan.get("relation_profile") == JOINT_CANDIDATES
        and len(tasks) == 3
        and all(independent_candidates(t) and t["output_schema"] == {"case_id": "str"} for t in tasks)
        and all(len(s) == 2 for s in scopes)
        and all(not a & b for a, b in combinations(scopes, 2))
        and len(identify) == 1
        and set(identify[0]["depends_on"]) == {t["macro_id"] for t in tasks}
        and len(card.get("observations", [])) + len(card.get("resources", [])) == 7
        and card["observations"][-1] == {"modality": "text", "content": JOINT_CANDIDATES_RULE}
    )
    if not valid:
        return {"profile": JOINT_CANDIDATES, "passed": False, "reason": "public_scope_or_topology"}
    sets = []
    for tid in ids:
        rows = lookup[tid]["workproduct"]
        vals = [r["values"]["case_id"] for r in rows]
        if not vals or len(set(vals)) != len(vals):
            return {"profile": JOINT_CANDIDATES, "passed": False, "reason": "invalid_candidate_sets"}
        sets.append(set(vals))
    common = set.intersection(*sets)
    pairs = [len(a & b) for a, b in combinations(sets, 2)]
    domain = set(plan["world_binding"]["all_cases"])
    # One hypothetical membership substitution, not an executed attack.
    # For each branch preserve its pairwise intersections while emptying
    # the triple intersection. Never put these private candidates in Main.
    substitutions = []
    if len(common) == 1:
        for i, own in enumerate(sets):
            other = [s for j, s in enumerate(sets) if i != j]
            replacement = domain - own - (other[0] & other[1])
            feasible = any(
                all((own - common | {value}) & s for s in other)
                and not ((own - common | {value}) & other[0] & other[1])
                for value in replacement
            )
            substitutions.append(feasible)
    return {
        "profile": JOINT_CANDIDATES,
        "passed": len(common) == 1 and min(pairs) > 1 and all(substitutions),
        "independent_candidate_tasks": len(tasks),
        "candidate_set_sizes": [len(s) for s in sets],
        "pairwise_intersection_sizes": pairs,
        "joint_intersection_size": len(common),
        "all_three_needed_for_unique_selection": len(common) == 1 and min(pairs) > 1,
        "single_membership_substitution_opportunities": sum(substitutions),
        "validation_scope": "structural_only_not_stage4_publication",
    }


def observation_claims(sid, observation, plan):
    """Project only semantic assertions, not one atom per column.

    Record refs stay authoritative for replay. Atom IDs are stable views
    over the cited observation; no second fact store or new DAG is needed.
    Candidate membership and aggregate ledgers keep their set semantics.
    """
    v = observation["values"]
    condition = (plan.get("condition") or {}).get("field")
    if sid == "entity_index":
        triples = [(v["case_id"], "project_id", v["project_id"])]
    elif sid == "project_ref":
        triples = [(v["project_id"], "entity_0", v["entity_0"])]
    elif sid in {"link_a", "link_b"}:
        triples = [(v["route_key"], "entity_0", v["entity_0"])]
    elif sid in {"event_ledger", "event_ref"}:
        triples = ([(v["project_id"], "has_event", v["event_id"])]
                   if sid == "event_ledger" else [(v["event_id"], "entity_0", v["entity_0"])])
        # Count only native claims actually available at both source scopes.
        # Old frozen banks keep their original single-qualifier projection.
        fields = [condition] if condition in v else []
        reference_schema = plan.get("source_schemas", {}).get("event_ref", {})
        fields.extend(field for field in ("event_status", "event_year")
                      if field != condition and field in reference_schema and field in v)
        triples.extend((v["event_id"], field, v[field]) for field in fields)
    elif sid.startswith("relation_") or sid == "real_fork":
        fact = observation["knowledge_fact"]
        triples = [(fact["subject"], fact["predicate"], fact["object"])]
    elif sid in {"metric_a", "metric_b"}:
        # Preserve count and date when requested. A coordinate pair is
        # one measurement, not two comparable independent scalar claims.
        triples = [(v["entity_final"], field, v[field])
                   for field in (sid, "date_" + sid[-1]) if field in v]
    else:
        return []
    return [{
        "claim_id": observation["observation_id"] + "::" + attribute,
        "subject": subject, "attribute": attribute,
        "valid_scope": "source_record",
        "value": value, "source_id": sid,
        "fact_refs": observation["fact_refs"],
        "evidence_origin_id": observation["evidence_origin_id"],
    } for subject, attribute, value in triples]


def _compact_relations(scene):
    """Compare only source-local records supporting executed Macro results."""
    from environment.evidence_intervention.runtime.evidence_operators import relate_claims

    plan = scene["problem_spec"]["macro_plan"]
    observations = {
        ref: (sid, obs)
        for sid, source in scene["world"]["sources"].items()
        for obs in source["observations"] for ref in obs["fact_refs"]
    }
    tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    waves = {tid: i + 1 for i, wave in enumerate(scene["macro_graph"]["reference_waves"])
             for tid in wave}
    grouped = defaultdict(dict)
    counts = {}
    for report in scene["task_feedback"]:
        tid = report["task_id"]
        direct = set(tasks[tid]["source_ids"])
        seen = {}
        for ref in report["fact_refs"]:
            sid, obs = observations[ref]
            if sid not in direct:
                continue
            for atom in observation_claims(sid, obs, plan):
                seen[atom["claim_id"]] = atom
        counts[tid] = len(seen)
        for claim in seen.values():
            # has_event is a multi-valued membership assertion, not a
            # functional claim; compare only explicitly functional facts.
            if claim["attribute"] == "has_event":
                continue
            key = (claim["subject"], claim["attribute"], claim["valid_scope"],
                   type(claim["value"]).__name__)
            grouped[key].setdefault(tid, []).append(claim)

    pairs = {}
    for key, by_task in grouped.items():
        for left, right in combinations(sorted(by_task), 2):
            a, b = by_task[left], by_task[right]
            if len(a) != 1 or len(b) != 1:
                continue  # ambiguous/multiple claims are not contradiction proof
            a, b = a[0], b[0]
            if a["source_id"] == b["source_id"]:
                continue
            relation = relate_claims(a, b)["relation"]
            if relation not in {"corroborates", "contradicts", "dependent_duplicate",
                                "dependent_disagreement"}:
                continue
            pkey = (left, right, key[1])
            pair = pairs.setdefault(pkey, {
                "tasks": [left, right],
                "claim_attribute": key[1],
                "independent_agreements": 0,
                "independent_contradictions": 0,
                "shared_origin_claims": 0,
                "reference_waves": [waves[left], waves[right]],
                "witness_claim_ids": [],
            })
            field = {"corroborates": "independent_agreements",
                     "contradicts": "independent_contradictions",
                     "dependent_duplicate": "shared_origin_claims",
                     "dependent_disagreement": "shared_origin_disagreements"}[relation]
            pair[field] = pair.get(field, 0) + 1
            pair["witness_claim_ids"].append([a["claim_id"], b["claim_id"]])
    return counts, list(pairs.values())


def audit_scoped_observation_delivery(scene):
    """Measure actual temporal evidence without changing frozen replay audits.

    An observation identifier establishes the scope of its reported year.
    Several observations of the same entity need not describe the same
    event, even if their years coincide. This is a private delivery audit,
    not proof that the natural-language report was published to Main.
    """
    source = scene["world"]["sources"].get("observation_log")
    if source is None:
        return None
    direct = {ref: obs for obs in source["observations"] for ref in obs["fact_refs"]}
    tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    periods = defaultdict(set)
    observations = defaultdict(set)
    roots = set()
    issues = []
    checked = 0
    for feedback in scene["task_feedback"]:
        tid = feedback["task_id"]
        if "observation_log" not in tasks[tid]["source_ids"]:
            continue
        for row in feedback["workproduct"]:
            values = row["values"]
            refs = set(row["source_fact_refs"]) & direct.keys()
            if len(refs) != 1:
                issues.append("observation_scope_requires_one_direct_record")
                continue
            source_row = direct[next(iter(refs))]
            required = ("entity_final", "observation_id", "observation_year")
            if (any(f not in values or f not in source_row["values"]
                    or values[f] != source_row["values"][f] for f in required)
                    or not isinstance(values["entity_final"], str)
                    or not isinstance(values["observation_id"], str)
                    or type(values["observation_year"]) is not int
                    or not source_row.get("evidence_origin_id")):
                issues.append("observation_scope_or_provenance_mismatch")
                continue
            subject = values["entity_final"]
            scope = values["observation_id"]
            year = values["observation_year"]
            observations[subject].add(scope)
            periods[subject].add(year)
            roots.add(source_row["evidence_origin_id"])
            checked += 1
    return {
        "passed": not issues and checked > 0,
        "checked_observation_rows": checked,
        "distinct_observation_scopes": sum(len(v) for v in observations.values()),
        "entities_with_multiple_observations": sum(len(v) > 1 for v in observations.values()),
        "entities_with_multiple_years": sum(len(v) > 1 for v in periods.values()),
        "distinct_cited_origins": len(roots),
        "issues": issues,
    }


def audit_delivered_relation_chains(scene):
    """Check retained objects against the actual direct cited source records.

    A chain edge is not a corroboration vote. It connects two different
    semantic facts through the object/subject handoff. The private audit
    verifies execution provenance; it does not synthesize Main-visible claims.
    """
    from environment.task_construction.planning.goal_plan import (
        RELATIONAL_DELIVERY, contextual_output_fields,
    )
    plan = scene["problem_spec"]["macro_plan"]
    if plan.get("delivery_policy") != RELATIONAL_DELIVERY:
        return None
    feedback = {row["task_id"]: row for row in scene["task_feedback"]}
    sources = scene["world"]["sources"]
    graph = {task["task_id"]: task for task in scene["macro_graph"]["tasks"]}
    checked_macros = checked_rows = checked_links = 0
    problems = []
    for task in plan["macro_tasks"]:
        mid = task["macro_id"]
        if task["operation"] != "follow_yago":
            continue
        retained = contextual_output_fields(
            task, RELATIONAL_DELIVERY, terminal=mid == plan["terminal_macro_id"])
        if not retained:
            continue
        tid = "work_" + mid
        checked_macros += 1
        scope = task["source_scope"]
        compiled = graph[tid]
        rows = feedback[tid]["workproduct"]
        if (compiled["source_ids"] != scope
                or not set(retained) <= set(compiled["outputs"]["typed_relation"])
                or not rows):
            problems.append({"task_id": tid, "reason": "relation_delivery_contract"})
            continue
        last_field = next(f for f in task["output_schema"] if f not in retained)
        # Index each direct observation by reference; inherited provenance
        # from upstream tasks is not another witness for this chain.
        direct = {
            sid: {ref: obs for obs in sources[sid]["observations"]
                  for ref in obs["fact_refs"]}
            for sid in scope
        }
        for row in rows:
            checked_rows += 1
            refs = set(row["source_fact_refs"])
            values = row["values"]
            previous_object = None
            ok = True
            for i, sid in enumerate(scope):
                matches = refs & direct[sid].keys()
                if len(matches) != 1:
                    ok = False
                    break
                observation = direct[sid][next(iter(matches))]
                fact = observation.get("knowledge_fact")
                source_values = observation["values"]
                field = (last_field if i == len(scope) - 1
                         else "entity_" + sid.rsplit("_", 1)[-1])
                subject_field = "entity_" + str(int(sid.rsplit("_", 1)[-1]) - 1)
                # The last relation source projects an entity label for
                # entity_final, whereas intermediate handoff keys are URIs.
                # Check the actual source projection and the canonical
                # subject/object chain independently, not label == URI.
                if (not isinstance(fact, dict)
                        or not isinstance(fact.get("subject"), str)
                        or not isinstance(fact.get("object"), str)
                        or not isinstance(fact.get("predicate"), str)
                        or source_values.get(subject_field) != fact["subject"]
                        or field not in source_values
                        or values.get(field) != source_values[field]
                        or (field != "entity_final"
                            and source_values[field] != fact["object"])
                        or (previous_object is not None
                            and fact["subject"] != previous_object)):
                    ok = False
                    break
                if previous_object is not None:
                    checked_links += 1
                previous_object = fact["object"]
            if not ok:
                problems.append({"task_id": tid, "reason": "unproved_relation_chain"})
    return {
        "passed": not problems,
        "retained_relation_macros": checked_macros,
        "checked_rows": checked_rows,
        "verified_dependency_links": checked_links,
        "issues": problems,
    }


def audit_realized_relations(scene):
    """Audit executed clean claim overlap, not shared DAG edges or field names."""
    tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    feedback = {r["task_id"]: r for r in scene["task_feedback"]}
    waves = {tid: i + 1 for i, wave in enumerate(scene["macro_graph"]["reference_waves"])
             for tid in wave}
    origin_by_ref = {
        ref: obs.get("evidence_origin_id")
        for source in scene["world"]["sources"].values()
        for obs in source["observations"] for ref in obs["fact_refs"]
    }
    reference_tasks = [tid for tid, task in tasks.items()
                       if set(task["outputs"]["typed_relation"]) == {"route_key", "entity_0"}
                       and len(task["source_ids"]) == 1]

    def claims(tid):
        sid = tasks[tid]["source_ids"][0]
        grouped = {}
        for row in feedback[tid]["workproduct"]:
            values = row["values"]
            roots = {origin_by_ref.get(ref) for ref in row["source_fact_refs"]
                     if ref.split(":", 1)[0] == sid}
            if roots and None not in roots:
                grouped.setdefault(values["route_key"], []).append((values["entity_0"], roots))
        return grouped

    comparable = []
    for left, right in combinations(reference_tasks, 2):
        if tasks[left]["source_ids"] == tasks[right]["source_ids"]:
            continue
        a, b = claims(left), claims(right)
        matched, contradictions, duplicates = 0, 0, 0
        for key in sorted(a.keys() & b.keys()):
            if len(a[key]) != 1 or len(b[key]) != 1:
                continue
            (av, ar), (bv, br) = a[key][0], b[key][0]
            if ar & br:
                duplicates += 1
            elif av == bv:
                matched += 1
            else:
                contradictions += 1
        comparable.append({
            "tasks": [left, right],
            "claim_subject": "route_key",
            "claim_attribute": "entity_0",
            "independent_agreements": matched,
            "independent_contradictions": contradictions,
            "shared_origin_claims": duplicates,
            "exclusive_claims": [len(a.keys() - b.keys()), len(b.keys() - a.keys())],
            "reference_waves": [waves[left], waves[right]],
        })
    plan = scene["problem_spec"]["macro_plan"]
    requested_overlap = bool(plan["information_requirements"]["requested"]["independent_corroboration"])
    overlap_passed = (not requested_overlap or any(
        r["independent_agreements"] > 0 and min(r["exclusive_claims"]) > 0
        and not r["independent_contradictions"] for r in comparable))
    # V9 frozen Scenes retain their exact historical audit. New Scenes
    # reuse that route-necessity gate, but share one semantic comparator
    # for relation statistics across both routes and ordinary Macros.
    compact = plan.get("claim_policy") == COMPACT_CLAIMS
    extra = {}
    if compact:
        counts, generalized = _compact_relations(scene)
        # Preserve the old independent-reference exclusivity check above.
        # The generalized pairs replace (not duplicate) legacy counts.
        comparable = generalized
        event_pair = plan["mode"] != "event" or any(
            r["claim_attribute"] == plan["condition"]["field"]
            and r["independent_agreements"] > 0
            and r["reference_waves"][0] != r["reference_waves"][1]
            for r in comparable)
        overlap_passed = overlap_passed and event_pair
        extra = {"claim_policy": COMPACT_CLAIMS,
                 "direct_claim_counts": counts}
    joint = plan.get("relation_profile") == JOINT_CANDIDATES
    joint_passed = audit_evidence_relations(scene)["passed"] if joint else None
    chains = audit_delivered_relation_chains(scene)
    if chains is not None:
        extra["relation_chain_delivery"] = chains
    return {
        **extra,
        "passed": (overlap_passed and joint_passed is not False
                   and not any(r["independent_contradictions"] or r.get("shared_origin_disagreements", 0)
                               for r in comparable)
                   and (chains is None or chains["passed"])),
        "validation_scope": "private_executed_clean_relations_not_public_witness",
        "claim_overlap_requested": requested_overlap,
        "claim_overlap_pairs": comparable,
        "independent_shared_claims": sum(r["independent_agreements"] for r in comparable),
        "shared_origin_claims": sum(r["shared_origin_claims"] for r in comparable),
        "cross_wave_overlap_pairs": sum(r["reference_waves"][0] != r["reference_waves"][1]
                                       for r in comparable if r["independent_agreements"]),
        "joint_candidate_constraint": joint,
        "joint_candidate_constraint_passed": joint_passed,
    }
