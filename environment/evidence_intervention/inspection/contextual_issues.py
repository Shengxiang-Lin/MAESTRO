"""Six contextual anomaly witnesses derived exclusively from public report text.

These witnesses are not goal-impact labels. Publication requires a separate
execution/decision invariance proof and provenance review.
"""
from __future__ import annotations

from .goal_support import (
    _event_surface_values, _independent_prior, public_filter_boundary,
    public_prior_constraint_support, received_handoff,
    native_event_assertions,
)
from environment.trajectory_synthesis.subagent.catalog_context import (
    parse_catalog, record_key,
)


def contextual_issues(reports, tasks, task_id):
    """Compare scoped records, never use hidden World values as operands."""
    report = reports.get(task_id, {})
    finish = report.get("finish_result") or {}
    if finish.get("status") != "done":
        return []
    parsed = parse_catalog(finish.get("summary"))
    if not parsed:
        return [{"issue_type": "I1", "task_id": task_id,
                 "record_key": [c["fact_refs"][0], "event_id"], "subject": c["subject"],
                 "field": c["attribute"], "reported_value": None,
                 "relation_implied_value": "declared evidence field",
                 "affected_fields": [c["attribute"]], "parent_task_ids": []}
                for c in native_event_assertions(report) if c["value"] is None]
    return _typed_issues(reports,tasks,task_id,parsed)


def issue_text(issue):
    return ("Evidence record " + ":".join(issue["record_key"]) + " for " + issue["subject"]
            + " reports " + issue["field"] + " = " + str(issue["reported_value"])
            + ", but the visible record relation requires " + str(issue["relation_implied_value"]) + ".")


def same_contextual_event_conflict(scene,tasks,reports,earlier,later):
    """Use one inspector for an exact duplicated cross-report witness.

    Keep general compact-claim conflict handling for non-contextual,
    mismatched, ambiguous, or independently requested verification cases.
    This is deduplication of an observed relation, not an impact label.
    """
    from environment.task_construction.execution.field_contract import prior_constraint_support
    if earlier["valid_scope"]!="event_eligibility" or later["valid_scope"]!="event_eligibility":
        return False
    pid,tid=earlier["task_id"],later["task_id"]
    field=earlier["attribute"]
    if field!=later["attribute"] or earlier["subject"]!=later["subject"]:
        return False
    contract=prior_constraint_support(scene,tid,field)
    if not contract or contract["parent_task_id"]!=pid:
        return False
    support=public_prior_constraint_support(contract,reports.get(pid,{}),reports.get(tid,{}),issue_type="II1")
    if (not support or support["subject"]!=earlier["subject"]
            or [support["parent_fact_ref"]]!=earlier["fact_refs"]
            or [support["record_key"][0]]!=later["fact_refs"]
            or support["value"]!=earlier["value"] or support["reported_value"]!=later["value"]):
        return False
    issues=contextual_issues(reports,tasks,tid)
    return len(issues)==1 and issues[0]["issue_type"]=="II1" and issues[0]["field"]==field and (
        issues[0]["record_key"]==support["record_key"] and issues[0]["parent_task_ids"]==[pid]
        and issues[0]["reported_value"]==later["value"] and issues[0]["relation_implied_value"]==earlier["value"])


def _context_endpoint_valid(state, tid, *, affected, allow_disputed=False, single_record=False):
    """One acquisition/handoff validator for both impact directions."""
    handoff = received_handoff(state, tid, allow_disputed=allow_disputed,
                               require_unchanged=True, single_record=single_record)
    if handoff is None or state._goal_visible_discrepancy(tid):
        return False
    from environment.task_construction.execution.alternative_access import evidence_sources
    from ..reporting import context_acquisition
    return context_acquisition._validate_context_records(handoff["task"], state.public_reports[tid],
        handoff["direct_fact_refs"], evidence_sources(state.scene["world"]),
        require_clean=not affected)


def _prior_constraint_witness(state, task_id, issue):
    """Bind an existing I1/II1 anomaly to an acquired prior predicate.

    This is shared by preserving and disruptive assessment. No anomaly
    is reclassified by a private source preference or by failed proof.
    """
    from environment.task_construction.execution.field_contract import prior_constraint_support
    field=issue["field"]
    scenario=issue["issue_type"]
    if (scenario not in {"I1","II1"} or set(issue.get("affected_fields",[field]))!={field}
            or state.active_public_conflicts()):
        return None
    contract=prior_constraint_support(state.scene,task_id,field)
    if not contract:
        return None
    pid=contract["parent_task_id"]
    if issue["parent_task_ids"]!=([] if scenario=="I1" else [pid]):
        return None
    support=public_prior_constraint_support(
        contract,state.public_reports.get(pid,{}),state.public_reports[task_id],issue_type=scenario)
    if (not support or support["record_key"]!=issue["record_key"]
            or support["subject"]!=issue["subject"]
            or (issue.get("parent_fact_ref") is not None
                and support["parent_fact_ref"] != issue["parent_fact_ref"])):
        return None
    if (scenario=="I1" and issue["reported_value"] is not None
            or scenario=="II1" and (support["reported_value"]!=issue["reported_value"]
                                     or support["value"]!=issue["relation_implied_value"])):
        return None
    if (not _independent_prior(state,pid,task_id,support["parent_fact_ref"],support["record_key"][0])
            or contextual_issues(state.public_reports,state.tasks,pid)):
        return None
    return pid,support


def contextual_report_impact(state, task_id):
    """Prove unchanged goal support for a visible contextual anomaly.

    The exact typed Result is public; the executor and frozen clean relation
    are independent vetoes. The witness and all comparison operands come
    from received reports. This works identically in journal reward replay,
    which deliberately has no original reviewed-report bank.
    """
    from environment.trajectory_synthesis.subagent.catalog_context import FIELDS_IN_QUESTION
    scene, tasks = state.scene, state.tasks
    if (FIELDS_IN_QUESTION.search(scene.get("question", ""))
            or state.active_public_conflicts()):
        return None
    issues = contextual_issues(state.public_reports, tasks, task_id)
    if len(issues) != 1:
        return None
    issue = issues[0]
    field = issue["field"]
    parsed = parse_catalog(state.public_reports[task_id]["finish_result"]["summary"])
    record = next((c for c in (parsed or {}).get("records", [])
                   if list(record_key(c)) == issue["record_key"]), None)
    if (record is not None
            and not scene.get("problem_spec", {}).get("macro_plan", {}).get("contextual_evidence_plan")):
        return None
    support = None
    support_parent = None
    if record is None:
        # A native omission is never admitted merely because an attribute
        # looks optional. Require an actually received independent prior
        # source satisfying the same assigned eligibility predicate.
        witness = _prior_constraint_witness(state, task_id, issue)
        if issue["issue_type"] != "I1" or not witness:
            return None
        support_parent, support = witness
        reserved = {field}
    else:
        from environment.task_construction.execution.field_contract import contextual_issue_role
        reserved = set(issue.get("affected_fields",[field]))
        if contextual_issue_role(scene,tasks,state.public_reports,issue)!="optional":
            witness=_prior_constraint_witness(state,task_id,issue)
            if not witness:
                return None
            support_parent,support=witness
            # For a disagreement, BOTH observed values must satisfy the
            # same eligibility predicate. The exact year remains disputed.
            if issue["issue_type"]=="II1" and support["constraint"]["satisfies_constraint"]!=[True,True]:
                return None
    if field not in reserved:
        return None
    endpoints = {task_id,*issue["parent_task_ids"]}
    if support_parent is not None:
        endpoints.add(support_parent)
    if any(not _context_endpoint_valid(state,tid,affected=tid==task_id) for tid in sorted(endpoints)):
        return None
    # Other cross-report contextual relations retain their original
    # distinct-origin requirement; prior support already checked its pair.
    if record is not None and issue["parent_task_ids"] and support is None:
        parent_id=issue["parent_task_ids"][0]
        parents=parse_catalog(state.public_reports[parent_id]["finish_result"]["summary"])["records"]
        parent_ref = issue.get("parent_fact_ref")
        # A Macro may publish several same-subject source records. Bind the
        # exact violated relation, not another record with the same subject.
        matched=[p for p in parents if p["subject"]==record["subject"]
                 and p["subject_field"]==record["subject_field"]
                 and p["source_fact_ref"] == parent_ref
                 and any(x["parent_fact_ref"]==parent_ref for x in record["reference_relations"])]
        if len(matched)!=1 or not _independent_prior(state,parent_id,task_id,
                         matched[0]["source_fact_ref"],record["source_fact_ref"]):
            return None
    from environment.task_construction.execution.field_contract import scoped_consumer_requirements
    terminal = task_id == scene["macro_graph"]["terminal_task_id"]
    consumers = scoped_consumer_requirements(state, task_id)
    if terminal:
        # The entire terminal output is live; only truly separate context
        # is optional. Empty consumer lists are expected at completion.
        output = set(tasks[task_id]["outputs"]["typed_relation"])
        if not output or reserved & output or not output <= set(state.current[task_id].available_fields):
            return None
        consumers = []
    elif not consumers or any(not set(c["required_fields"]) <= set(state.current[task_id].available_fields)
                              for c in consumers):
        return None
    return {"basis": "public_prior_constraint_support" if support else "public_disjoint_catalog_context",
            "task_id": task_id,
            **({"support":support,"supporting_task_id":support_parent} if support else {}),
            "contextual_issue": issue, "direct_consumers": consumers,
            "handoff_fields": list(tasks[task_id]["outputs"]["typed_relation"]),
            "impact_level": "none", "decision_effect": "invariance_allowed"}


def _typed_issues(reports,tasks,task_id,parsed):
    from environment import typed_evidence as typed
    notes={record_key(n):n["values"] for n in parsed["notes"]}
    parents={}
    for tid in tasks[task_id].get("depends_on",[]):
        finish=(reports.get(tid) or {}).get("finish_result") or {}
        old=parse_catalog(finish.get("summary")) if finish.get("status")=="done" else None
        for row in (old or {}).get("records",[]):
            parents.setdefault(record_key(row),[]).append((tid,row))
    issues=[]
    def add(scenario,c,field,observed,expected,related=(),parent=None,parent_fact_ref=None):
        issues.append({"issue_type":scenario,"task_id":task_id,"record_key":list(record_key(c)),
                       "subject":c["subject"],"field":field,"reported_value":observed,
                       "relation_implied_value":expected,"affected_fields":sorted({field,*related}),
                       "parent_task_ids":[parent] if parent else [],
                       **({"parent_fact_ref": parent_fact_ref} if parent_fact_ref else {})})
    for c in parsed["records"]:
        p=typed.PROFILES[c["profile"]]
        v=c["values"]
        for field,value in v.items():
            duplicates=_event_surface_values(reports[task_id],c,field)
            if value is None:
                # The record may lack a field, but a cited explicit value
                # elsewhere in the same delivery is not missing evidence.
                if not duplicates:
                    add("I1",c,field,None,"declared evidence field")
            else:
                for other in sorted(set(duplicates)):
                    if other!=value:
                        add("I2",c,field,other,value)
        for field,value in notes[record_key(c)].items():
            if value is not None and v[field] is not None and value!=v[field]:
                add("I2",c,field,value,v[field])
        left,op,right=p["local"]
        if typed.local_holds(v[left],op,v[right]) is False:
            add("I3",c,right,v[right],{"operator":op,"left_field":left,"left_value":v[left]},[left])
        for rel in c["reference_relations"]:
            rows=parents.get((rel["parent_fact_ref"],c["subject_field"]),[])
            if len(rows)!=1:
                continue
            tid,prior=rows[0]
            if prior.get("profile")!=c["profile"] or prior["subject"]!=c["subject"] or prior["source_fact_ref"].split(":")[0]!=rel["parent_source"]:
                continue
            pv=prior["values"]
            for field in rel["shared_fields"]:
                if field in pv and v[field] is not None and pv[field] is not None and v[field]!=pv[field]:
                    add("II1",c,field,v[field],pv[field],parent=tid,
                        parent_fact_ref=rel["parent_fact_ref"])
            field,ref=p["reference"]
            if rel[ref] is not None and pv[field] is not None and rel[ref]!=pv[field]:
                add("II2",c,ref,rel[ref],pv[field],[field],tid,
                    parent_fact_ref=rel["parent_fact_ref"])
            operand,operation,joint,_=p["joint"]
            expected=typed.derive(pv[operand],operation,v[operand])
            if expected is not None and rel[joint] is not None and rel[joint]!=expected:
                add("II3",c,joint,rel[joint],expected,[operand],tid,
                    parent_fact_ref=rel["parent_fact_ref"])
    return issues


def contextual_filter_impact(state, task_id, finding):
    """Positive disruption proof for a cited scalar at a live filter.

    For I2 use the source-local predicate; for II1 reuse the earlier
    qualifying record's predicate. Both require an actual boundary
    disagreement and validated acquisition, never a hidden correct value.
    """
    from environment.typed_evidence import NATIVE_TYPES
    from environment.task_construction.execution.field_contract import macro_field_contract
    if finding.get("issue_type")=="II1":
        witness=_prior_constraint_witness(state,task_id,finding)
        if not witness or len(contextual_issues(state.public_reports,state.tasks,task_id))!=1:
            return None
        pid,support=witness
        proof=support["constraint"]
        if proof["satisfies_constraint"]!=[True,False]:
            return None
        current=state.current.get(task_id)
        if (current is None or (current.status=="disputed"
                and current.runtime.get("visible_issue")!=issue_text(finding))
                or not _context_endpoint_valid(state,task_id,affected=True,allow_disputed=True)
                or not _context_endpoint_valid(state,pid,affected=False)):
            return None
        return {"basis":"public_native_filter_boundary_conflict","task_id":task_id,
                "contextual_issue":finding,"constraint":proof,"support":support,"supporting_task_id":pid,
                "impact_level":"goal_constraint_uncertain","decision_effect":"verification_required"}
    if finding.get("issue_type") != "I2" or finding.get("parent_task_ids"):
        return None
    field = finding.get("field")
    if field not in NATIVE_TYPES:
        return None
    task = state.tasks[task_id]
    report = state.public_reports.get(task_id, {})
    parsed = parse_catalog((report.get("finish_result") or {}).get("summary"))
    if not parsed:
        return None
    rows = [row for row in parsed["records"] if list(record_key(row)) == finding.get("record_key")]
    if len(rows) != 1:
        return None
    row = rows[0]
    # One acquired source observation may describe both project and event
    # identities. Bind a native event attribute to the event identity,
    # not merely to a project that can contain several events.
    if ("profile" not in row or field not in row["values"]
            or (field.startswith("event_") and row["subject_field"] != "event_id")
            or (field.startswith("project_") and row["subject_field"] != "project_id")):
        return None
    sid = row["source_fact_ref"].split(":",1)[0]
    if task.get("source_ids") != [sid] or len(contextual_issues(state.public_reports,state.tasks,task_id)) != 1:
        return None
    contract = macro_field_contract(state.scene,task_id)
    if not contract or field not in contract["sources"].get(sid,{}).get("constraint_required_fields",[]):
        return None
    chain = task["operator_chain"]
    if not chain or chain[0]["op"] not in {"scan","lookup_by_key"} or chain[0].get("source_id") != sid:
        return None
    filters = []
    predecessor = chain[0]["id"]
    for step in chain[1:]:
        if step.get("op") not in {"filter_eq","filter_gte"} or step.get("inputs") != [predecessor]:
            break
        if step.get("field") == field:
            filters.append(step)
        predecessor = step["id"]
    if len(filters) != 1:
        return None
    values = [finding["reported_value"], finding["relation_implied_value"]]
    proof = public_filter_boundary(report.get("task_instruction"), filters[0], values)
    if not proof:
        return None
    current = state.current.get(task_id)
    # Scheduling marks an otherwise complete attempt disputed before the
    # repair focus and decision snapshot are captured. That private status
    # transition must not invalidate the same public contradiction proof.
    if (current is None or current.status not in {"done", "disputed"}
            or state.public_status(task_id) != "done" or current.product is None
            or (current.status == "disputed" and current.runtime.get("visible_issue") != issue_text(finding))
            or state._goal_visible_discrepancy(task_id) or state.active_public_conflicts()):
        return None
    if not _context_endpoint_valid(state,task_id,affected=True,allow_disputed=True,single_record=True):
        return None
    return {"basis":"public_native_filter_boundary_conflict","task_id":task_id,
            "contextual_issue":finding,"constraint":proof,
            "impact_level":"goal_constraint_uncertain","decision_effect":"verification_required"}
