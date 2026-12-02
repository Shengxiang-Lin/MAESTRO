"""Typed synthetic document-catalog context attached to acquired source records.

These are fictional catalog observations, not new real-world knowledge facts.
They do not modify the required executable relation or its provenance.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from environment.schema import digest
from environment.task_construction.planning.contextual_evidence import frozen_contextual_evidence_plan
from environment import typed_evidence as typed

SECTIONS = ("General catalog", "Reference collection", "Supplementary register")


def _number(seed, ordinal, *parts, size):
    return int(digest(seed, ordinal, "record-context", *parts)[:15], 16) % size


def _records(bank):
    for sid, source in sorted(bank.items()):
        for observation in source["observations"]:
            for context in observation.get("contextual_records", []):
                yield sid, observation, context


def materialize_context(spec, bank):
    """Materialize every applicable record, independent of target/eligibility."""
    policy = spec["macro_plan"].get("contextual_evidence_plan")
    if policy is None:
        return
    seed, ordinal = spec["seed"], spec["ordinal"]
    index = defaultdict(list)
    for sid, config in policy["sources"].items():
        for obs in bank[sid]["observations"]:
            if len(obs["fact_refs"]) != 1:
                raise ValueError("context_requires_single_record_reference")
            ref = obs["fact_refs"][0]
            entries = []
            for field in config["subject_fields"]:
                subject = obs["values"][field]
                if not isinstance(subject, str) or not subject:
                    raise ValueError("context_requires_subject_identity")
                entry = {"subject_field": field, "subject": subject,
                         "source_fact_ref": ref, "observation_origin_id": obs["evidence_origin_id"],
                         "reference_relations": []}
                if policy["policy"] == typed.POLICY:
                    profile = config["profiles"][field]
                    entry["profile"] = profile
                    entry["values"] = typed.materialize_values(profile,
                        _number(seed,ordinal,field,subject,"shared",size=1000000),
                        _number(seed,ordinal,sid,ref,field,"local",size=1000000), obs["values"])
                else:
                    section = SECTIONS[_number(seed, ordinal, field, subject, "section", size=len(SECTIONS))]
                    pages = 8 + _number(seed, ordinal, sid, ref, field, "pages", size=25)
                    indexed = 1 + _number(seed, ordinal, sid, ref, field, "indexed", size=pages)
                    revision = 1 + _number(seed, ordinal, sid, field, subject, "revision", size=8)
                    entry["values"] = {"catalog_section": section, "catalog_revision": revision,
                                       "document_pages": pages, "indexed_pages": indexed}
                entries.append(entry)
                index[(sid, field, subject)].append(entry)
            obs["contextual_records"] = entries
    for edge in policy["relations"]:
        left, right, field = edge["parent_source"], edge["child_source"], edge["subject_field"]
        for sid, _, child in _records(bank):
            if sid != right or child["subject_field"] != field:
                continue
            parent_rows = index[(left, field, child["subject"])]
            # Do not invent a resolution to an ambiguous source key.
            if len(parent_rows) != 1:
                continue
            parent = parent_rows[0]
            if policy["policy"] == typed.POLICY:
                child["reference_relations"].append(typed.reference_record(parent, child))
                continue
            child["reference_relations"].append({
                "parent_source": left, "parent_fact_ref": parent["source_fact_ref"],
                "referenced_revision": parent["values"]["catalog_revision"],
                "combined_indexed_pages": parent["values"]["indexed_pages"] + child["values"]["indexed_pages"],
            })


def strip_context(bank):
    stripped = deepcopy(bank)
    for source in stripped.values():
        for obs in source["observations"]:
            obs.pop("contextual_records", None)
    return stripped


def audit_context_world(spec, bank):
    """Check deterministic materialization plus typed local and cross-record constraints."""
    policy = spec["macro_plan"].get("contextual_evidence_plan")
    if policy is None:
        return None
    issues = []
    if policy != frozen_contextual_evidence_plan(spec):
        issues.append("context_plan_not_frozen")
    expected = strip_context(bank)
    materialize_context(spec, expected)
    if expected != bank:
        issues.append("context_observation_replay_mismatch")
    index = {(c["source_fact_ref"], c["subject_field"]): (sid, c)
             for sid, _, c in _records(bank)}
    count = 0
    for sid, obs, c in _records(bank):
        count += 1
        v = c["values"]
        if policy["policy"] == typed.POLICY:
            left, op, right = typed.PROFILES[c["profile"]]["local"]
            if (c["source_fact_ref"] not in obs["fact_refs"] or c["subject"] != obs["values"].get(c["subject_field"])
                    or c["observation_origin_id"] != obs["evidence_origin_id"]
                    or not typed.local_holds(v[left],op,v[right])):
                issues.append("context_local_record_contract")
            for rel in c["reference_relations"]:
                row = index.get((rel["parent_fact_ref"],c["subject_field"]))
                if row is None or row[0] != rel["parent_source"] or row[0] == sid:
                    issues.append("context_parent_record_missing")
                    continue
                p = row[1]
                if (p["subject"] != c["subject"] or p["profile"] != c["profile"]
                        or p["observation_origin_id"] == c["observation_origin_id"]
                        or rel != typed.reference_record(p,c)
                        or any(p["values"].get(f) != v.get(f) for f in rel["shared_fields"])):
                    issues.append("context_cross_record_relation_contract")
            continue
        if (c["source_fact_ref"] not in obs["fact_refs"]
                or c["subject"] != obs["values"].get(c["subject_field"])
                or c["observation_origin_id"] != obs["evidence_origin_id"]
                or type(v["indexed_pages"]) is not int or type(v["document_pages"]) is not int
                or not 1 <= v["indexed_pages"] <= v["document_pages"]):
            issues.append("context_local_record_contract")
        for rel in c["reference_relations"]:
            row = index.get((rel["parent_fact_ref"], c["subject_field"]))
            if row is None:
                issues.append("context_parent_record_missing")
                continue
            psid, p = row
            if (psid != rel["parent_source"] or psid == sid
                    or p["subject"] != c["subject"]
                    or p["observation_origin_id"] == c["observation_origin_id"]
                    or p["values"]["catalog_section"] != v["catalog_section"]
                    or rel["referenced_revision"] != p["values"]["catalog_revision"]
                    or rel["combined_indexed_pages"] != p["values"]["indexed_pages"] + v["indexed_pages"]):
                issues.append("context_cross_record_relation_contract")
    return {"passed": not issues and count > 0, "records": count, "issues": sorted(set(issues))}


def acquired_context(scene, execution):
    """Inventory only directly acquired facts, and distinguish selected support."""
    by_ref = defaultdict(list)
    for sid, _, c in _records(scene["world"]["sources"]):
        by_ref[c["source_fact_ref"]].append(c)
    steps = {row["node_id"]: row for row in execution["trace"]}
    feedback = {row["task_id"]: row for row in scene["task_feedback"]}
    output = {}
    for task in scene["macro_graph"]["tasks"]:
        tid = task["task_id"]
        acquired = set()
        for op in task["operator_chain"]:
            if op["op"] not in {"scan", "lookup_by_key"}:
                continue
            sid = op["source_id"]
            acquired.update(ref for ref in steps[op["id"]]["source_fact_refs"]
                            if ref.startswith(sid + ":"))
        selected = set(feedback[tid]["fact_refs"]) & acquired
        output[tid] = {"acquired": [deepcopy(c) for ref in sorted(acquired) for c in by_ref[ref]],
                       "selected": [deepcopy(c) for ref in sorted(selected) for c in by_ref[ref]]}
    return output


def audit_context_execution(scene, execution, macro):
    """Run the original program and every Macro with contextual records removed."""
    from .program_ir import evaluate_program
    from .compiler import run_macro_tasks
    spec, bank = scene["problem_spec"], scene["world"]["sources"]
    result = audit_context_world(spec, bank)
    if result is None:
        return None
    bare = strip_context(bank)
    replay = evaluate_program(scene["gold_program"], sources=bare)
    plain = run_macro_tasks(scene["macro_graph"], sources=bare)
    invariant = (execution["answer"] == replay["answer"] and execution["trace"] == replay["trace"]
                 and macro["answer_with_provenance"] == plain["answer_with_provenance"]
                 and macro["task_feedback"] == plain["task_feedback"])
    records = acquired_context(scene, execution)
    waves = {tid: i for i, wave in enumerate(scene["macro_graph"]["reference_waves"]) for tid in wave}
    tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    parents = defaultdict(list)
    for tid, rec in records.items():
        for c in rec["selected"]:
            parents[(c["source_fact_ref"], c["subject_field"])].append((tid, c))
    pairs = set()
    for tid, rec in records.items():
        for c in rec["selected"]:
            for rel in c["reference_relations"]:
                for ptid, p in parents[(rel["parent_fact_ref"], c["subject_field"])]:
                    if (ptid in tasks[tid]["depends_on"] and waves[ptid] < waves[tid]
                            and p["subject"] == c["subject"]
                            and p["observation_origin_id"] != c["observation_origin_id"]):
                        pairs.add((ptid, tid, p["source_fact_ref"], c["source_fact_ref"], c["subject_field"]))
    from collections import Counter
    selected = [c for rec in records.values() for c in rec["selected"]]
    if spec["macro_plan"]["contextual_evidence_plan"]["policy"] == typed.POLICY:
        result.update(profile_counts=dict(Counter(c["profile"] for c in selected)),
                      selected_attribute_counts=dict(Counter(f for c in selected for f in c["values"])))
    result.update(goal_execution_invariant=invariant,
                  acquired_context_records=sum(len(rec["acquired"]) for rec in records.values()),
                  selected_context_records=sum(len(rec["selected"]) for rec in records.values()),
                  selected_cross_report_relation_anchors=len(pairs),
                  macros_with_selected_context=sum(bool(rec["selected"]) for rec in records.values()))
    result["passed"] = result["passed"] and invariant
    if not invariant:
        result["issues"].append("context_changes_goal_execution")
    return result
