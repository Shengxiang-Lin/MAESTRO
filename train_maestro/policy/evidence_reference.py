"""Project only decision-time public evidence relations and scoped repair hints.

Raw simulator products, injected fault identities, oracle answers and private
answer-support labels never enter this projection. Edges are evidence relations,
not truth labels or mandatory recovery actions.
"""
from __future__ import annotations

from collections import Counter

RELATIONS = {"contradicts", "visible_disagreement", "same_report_conflict",
             "corroborates", "dependent_duplicate", "supersedes"}
RISK = {"disputed", "intra_report_conflict", "partial", "missing", "stale"}
CLAIM_FIELDS = ("report_task_id", "observed_in_round", "source_id", "subject",
                "attribute", "valid_scope", "value", "surface", "revision_seq")


def claim_view(node):
    return {k: node[k] for k in CLAIM_FIELDS if k in node}


def evidence_relations(scene, state, snapshot, history, *, audit=None):
    audit = audit if audit is not None else Counter()
    tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    nodes = {n["claim_id"]: n for n in snapshot.get("claim_nodes", [])}
    if len(nodes) != len(snapshot.get("claim_nodes", [])):
        raise ValueError("duplicate active claim identity")
    round_number = state["decision_round"]
    if any(n.get("report_task_id") not in tasks
           or type(n.get("observed_in_round")) is not int
           or not 1 <= n["observed_in_round"] < round_number for n in nodes.values()):
        raise ValueError("invalid active claim task/round")
    relevant = {tid for issue in history["observable_issues"]
                for tid in issue.get("affected_tasks", [])}
    relevant.update(tid for concern in history["unlocalized_concerns"]
                    for tid in concern.get("tasks", []))
    relevant.update(g["task_id"] for g in state.get("actionable", []) if g.get("kind") == "repair")
    relevant.update(state.get("blocked_task_ids", []))
    relevant.update(state.get("public_conflict_blocked_task_ids", []))
    def pair(left, right):
        if left not in nodes or right not in nodes or left == right:
            raise ValueError("claim edge does not bind active distinct claims")
        return nodes[left], nodes[right]

    relations, dependencies, task_edges, changes = [], [], [], []
    for edge in snapshot.get("claim_relations", []):
        a, b = pair(edge["from"], edge["to"])
        if any(a.get(k) != b.get(k) for k in ("subject", "attribute", "valid_scope")):
            raise ValueError("claim relation scope mismatch")
        relation = edge["relation"]
        # Omit routine repeated values; retain relevant agreement and actual
        # disagreement. An explicit relation never establishes true value.
        if relation not in RELATIONS:
            continue
        if not {a["report_task_id"], b["report_task_id"]} & relevant and relation not in {
                "contradicts", "visible_disagreement", "same_report_conflict"}:
            continue
        if relation in {"contradicts", "visible_disagreement", "same_report_conflict"} and (
                type(a.get("value")) is type(b.get("value")) and a.get("value") == b.get("value")):
            raise ValueError("contradiction edge has equal values")
        relations.append({"relation": relation, "left": claim_view(a), "right": claim_view(b)})
    for edge in snapshot.get("claim_dependency_edges", []):
        a, b = pair(edge["parent_claim_id"], edge["child_claim_id"])
        if (edge["relation"] != "same_subject_task_dependency"
                or a.get("subject") != b.get("subject")
                or a["report_task_id"] not in tasks[b["report_task_id"]].get("depends_on", [])):
            raise ValueError("claim dependency mismatch")
        if {a["report_task_id"], b["report_task_id"]} & relevant:
            dependencies.append({"relation": edge["relation"], "parent": claim_view(a), "child": claim_view(b)})
    for edge in snapshot.get("task_dependency_edges", []):
        parent, child = edge["parent_task_id"], edge["child_task_id"]
        if child not in tasks or parent not in tasks[child].get("depends_on", []):
            raise ValueError("task dependency mismatch")
        if edge.get("parent_report_observed") is True and {parent, child} & relevant:
            task_edges.append({"parent": parent, "child": child, "relation": "observed_task_dependency"})
    # Use the canonical published name, not the transient builder's state_changes.
    # A change is diagnostic; absence of a current value is not private truth.
    for change in snapshot.get("transitions", []):
        if change.get("next_main_decision_round") != round_number:
            raise ValueError("evidence transition round mismatch")
        if not ({change.get("before"), change.get("after")} & RISK):
            continue
        key = change.get("claim_key")
        current = snapshot.get("claim_states", {}).get(key)
        if not current or current.get("subject") != change.get("subject"):
            continue
        if current.get("status") != change.get("after"):
            raise ValueError("evidence transition status mismatch")
        witnesses = [nodes[cid] for cid in current.get("supporting_claim_ids", []) if cid in nodes]
        if witnesses and any(n["report_task_id"] in relevant for n in witnesses):
            changes.append({"subject": current["subject"], "attribute": current["attribute"],
                            "scope": current.get("valid_scope"), "before": change["before"],
                            "after": change["after"]})
    result = {"claim_relations": relations, "claim_dependencies": dependencies,
              "task_dependencies": task_edges, "state_changes": changes}
    for key, items in result.items():
        audit["projected_" + key] = audit.get("projected_" + key, 0) + len(items)
    return result


def repair_reference(active, task, tasks, history):
    """Only offer field-specific repair hints anchored to a material public issue.

    A simulator-selected target without such a witness is not a scored fault.
    Preserve field/source/tool alternatives; never expose correct values,
    priorities, hidden fault identity or a required reference action.
    """
    scope = active.get("repair_scope") or {}
    tid = task["task_id"]
    issues = [i for i in history.get("observable_issues", [])
              if tid in i.get("affected_tasks", [])
              and (i.get("reports") or i.get("visible_witnesses"))]
    if not issues:
        return None
    fields = set()
    for issue in issues:
        if isinstance(issue.get("attribute"), str):
            fields.add(issue["attribute"])
        for name in ("affected_outputs", "missing_fields"):
            fields.update(v for v in issue.get(name, []) if isinstance(v, str))
    scoped = []
    for item in scope.get("field_scopes", []):
        if item.get("field") not in fields:
            continue
        candidates = []
        for candidate in item.get("direct_acquisition_candidates", []):
            if candidate.get("source_id") not in task.get("source_ids", []):
                continue
            candidates.append({k: candidate[k] for k in ("source_id", "operator", "tools")
                               if k in candidate})
        scoped.append({"field": item["field"], "acquisition_options": candidates,
                       "scope_policy": item.get("scope_policy"),
                       "macro_required_tools": item.get("macro_required_tools", [])})
    if not scoped:
        return None
    consumers = []
    for c in scope.get("direct_consumers", []):
        child = c.get("task_id")
        if child in tasks and tid in tasks[child].get("depends_on", []):
            outputs = set(task.get("outputs", {}).get("typed_relation", []))
            consumers.append({"task": child, "potentially_affected_fields":
                              [f for f in c.get("potentially_affected_fields", []) if f in outputs]})
    return {"observable_fields_to_review": scoped, "direct_consumers": consumers,
            "reference_delivery_fields": active.get("target_fields", [])}
