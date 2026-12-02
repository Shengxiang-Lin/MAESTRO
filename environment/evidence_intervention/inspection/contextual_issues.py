"""Six contextual anomaly witnesses derived exclusively from public report text.

These witnesses are not goal-impact labels. Publication requires a separate
execution/decision invariance proof and provenance review.
"""
from __future__ import annotations

from copy import deepcopy
from environment.trajectory_synthesis.subagent.catalog_context import (
    FIELDS, HEADER, parse_catalog, record_key, render_catalog,
)


def contextual_issues(reports, tasks, task_id):
    """Compare scoped records, never use hidden World values as operands."""
    report = reports.get(task_id, {})
    finish = report.get("finish_result") or {}
    if finish.get("status") != "done":
        return []
    parsed = parse_catalog(finish.get("summary"))
    if not parsed:
        return []
    if all("profile" in c for c in parsed["records"]):
        return _typed_issues(reports,tasks,task_id,parsed)
    notes = {record_key(n): n for n in parsed["notes"]}
    parents = {}
    for tid in tasks[task_id].get("depends_on", []):
        f = (reports.get(tid) or {}).get("finish_result") or {}
        prev = parse_catalog(f.get("summary")) if f.get("status") == "done" else None
        for c in (prev or {}).get("records", []):
            parents.setdefault(record_key(c), []).append((tid, c))
    issues = []
    def add(scenario, c, field, observed, expected, parent=None):
        issues.append({"issue_type": scenario, "task_id": task_id,
                       "record_key": list(record_key(c)), "subject": c["subject"],
                       "field": field, "reported_value": observed, "relation_implied_value": expected,
                       "parent_task_ids": [parent] if parent else []})
    for c in parsed["records"]:
        key, v = record_key(c), c["values"]
        for field in FIELDS:
            if v[field] is None:
                add("I1", c, field, None, "declared catalog field")
        note = notes[key]["catalog_revision"]
        if v["catalog_revision"] is not None and note is not None and v["catalog_revision"] != note:
            add("I2", c, "catalog_revision", note, v["catalog_revision"])
        if v["indexed_pages"] is not None and v["document_pages"] is not None and v["indexed_pages"] > v["document_pages"]:
            add("I3", c, "indexed_pages", v["indexed_pages"], "at most " + str(v["document_pages"]))
        for rel in c["reference_relations"]:
            previous = parents.get((rel["parent_fact_ref"], c["subject_field"]), [])
            if len(previous) != 1:
                continue
            tid, p = previous[0]
            if p["subject"] != c["subject"] or p["source_fact_ref"].split(":")[0] != rel["parent_source"]:
                continue
            pv = p["values"]
            if v["catalog_section"] is not None and pv["catalog_section"] is not None and v["catalog_section"] != pv["catalog_section"]:
                add("II1", c, "catalog_section", v["catalog_section"], pv["catalog_section"], tid)
            if pv["catalog_revision"] is not None and rel["referenced_revision"] is not None and rel["referenced_revision"] != pv["catalog_revision"]:
                add("II2", c, "referenced_revision", rel["referenced_revision"], pv["catalog_revision"], tid)
            if (v["indexed_pages"] is not None and pv["indexed_pages"] is not None
                    and rel["combined_indexed_pages"] is not None
                    and rel["combined_indexed_pages"] != v["indexed_pages"] + pv["indexed_pages"]):
                add("II3", c, "combined_indexed_pages", rel["combined_indexed_pages"],
                    v["indexed_pages"] + pv["indexed_pages"], tid)
    return issues


def contextual_mutations(report):
    """Enumerate one-attribute omission, substitution, misbinding or misderivation.

    These are controlled report-only transforms, not standalone publishable
    samples. The shared simulator must validate their actual public witness,
    execution and next-decision invariance before admission.
    """
    finish = report.get("finish_result") or {}
    parsed = parse_catalog(finish.get("summary")) if finish.get("status") == "done" else None
    if not parsed:
        return []
    if all("profile" in c for c in parsed["records"]):
        return _typed_mutations(parsed)
    variants = []
    for index, c in enumerate(parsed["records"]):
        v = c["values"]
        def emit(scenario, operation, path, replacement):
            variants.append({"scenario": scenario, "operation": operation, "record_index": index,
                             "record_key": list(record_key(c)), "path": list(path), "replacement": replacement})
        # Choose document_pages so omission does not destroy any inter-report sum.
        if type(v["document_pages"]) is int:
            emit("I1", "omission", ("records", index, "values", "document_pages"), None)
        if type(v["catalog_revision"]) is int:
            note_index = next(i for i,n in enumerate(parsed["notes"]) if record_key(n) == record_key(c))
            emit("I2", "substitution", ("notes", note_index, "catalog_revision"), v["catalog_revision"] + 1)
        if type(v["indexed_pages"]) is int and v["indexed_pages"] > 0:
            emit("I3", "misderivation", ("records", index, "values", "document_pages"), v["indexed_pages"] - 1)
        if c["reference_relations"] and isinstance(v["catalog_section"], str):
            from environment.task_construction.execution.contextual_evidence import SECTIONS
            for value in SECTIONS:
                if value != v["catalog_section"]:
                    emit("II1", "substitution", ("records", index, "values", "catalog_section"), value)
        for j, rel in enumerate(c["reference_relations"]):
            for scenario, operation, field in (("II2", "misbinding", "referenced_revision"),
                                               ("II3", "misderivation", "combined_indexed_pages")):
                if type(rel[field]) is int:
                    emit(scenario, operation, ("records", index, "reference_relations", j, field), rel[field] + 1)
    return variants


def apply_contextual_mutation(report, mutation):
    """Replay only enumerated legal transforms; Result and status stay immutable."""
    if mutation not in contextual_mutations(report):
        raise ValueError("contextual_mutation_not_enumerated")
    altered = deepcopy(report)
    finish = altered["finish_result"]
    parsed = parse_catalog(finish["summary"])
    ptr = parsed
    for part in mutation["path"][:-1]:
        ptr = ptr[part]
    ptr[mutation["path"][-1]] = mutation["replacement"]
    from environment.trajectory_synthesis.subagent.catalog_context import TYPED_HEADER
    header = TYPED_HEADER if "profile" in parsed["records"][0] else HEADER
    prefix = finish["summary"].split("\n" + header, 1)[0] if not finish["summary"].startswith(header) else ""
    finish["summary"] = (prefix + "\n" if prefix else "") + render_catalog(parsed["records"], parsed["notes"])
    return altered


KERNEL_SCENARIOS = {
    "contextual_omission": "I1", "contextual_internal_conflict": "I2",
    "contextual_constraint": "I3", "contextual_cross_claim": "II1",
    "contextual_reference": "II2", "contextual_joint": "II3",
}


def kernel_mutations(report, kernel):
    return [m for m in contextual_mutations(report) if m["scenario"] == KERNEL_SCENARIOS.get(kernel)]


def validate_context_acquisition(task, report, actual_rows, steps, sources, *, require_clean=True):
    """Private provenance veto, never a source of a missing public witness.

    A contextual record must be selected by the actual handoff and directly
    acquired by this task. Its citation/subject and relationship endpoints
    must correspond to that source record.
    """
    from ..reporting.surface import delivered_records
    finish = report.get("finish_result") or {}
    if finish.get("status") != "done" or delivered_records(finish.get("result", "")) != actual_rows:
        return False
    parsed = parse_catalog(finish.get("summary"))
    if not parsed:
        return False
    selected = {ref for row in actual_rows for ref in row["source_fact_refs"]}
    source_by_node = {step["id"]: step.get("source_id") for step in task.get("operator_chain", [])
                      if step["op"] in {"scan", "lookup_by_key"}}
    acquired = {ref for step in steps if step.get("node_id") in source_by_node
                for ref in step.get("supporting_fact_refs", [])
                if ref.split(":", 1)[0] == source_by_node[step["node_id"]]}
    source_context = {record_key(c): c for sid in task["source_ids"] if sid in sources
                      for o in sources[sid]["observations"] for c in o.get("contextual_records", [])}
    for record in parsed["records"]:
        ref = record["source_fact_ref"]
        expected = source_context.get(record_key(record))
        if ref not in selected or ref not in acquired or not expected or expected["subject"] != record["subject"]:
            return False
        if expected.get("profile") != record.get("profile") or set(expected["values"]) != set(record["values"]):
            return False
        if require_clean and expected["values"] != record["values"]:
            return False
        expected_links = {(x["parent_source"], x["parent_fact_ref"]): x for x in expected["reference_relations"]}
        for link in record["reference_relations"]:
            match = expected_links.get((link["parent_source"], link["parent_fact_ref"]))
            if (not match or set(match) != set(link) or match.get("shared_fields") != link.get("shared_fields")
                    or require_clean and match != link):
                return False
    if require_clean and contextual_issues({task["task_id"]: report}, {task["task_id"]: task}, task["task_id"]):
        return False
    return True


def issue_text(issue):
    return ("Evidence record " + ":".join(issue["record_key"]) + " for " + issue["subject"]
            + " reports " + issue["field"] + " = " + str(issue["reported_value"])
            + ", but the visible record relation requires " + str(issue["relation_implied_value"]) + ".")


def public_prior_constraint_support(contract, parent, child, *, omitted=True):
    """Bind the existing two acquired reports to the same event and predicate.

    No origin, private result or future report can supply a value. A conflict
    is never treated as omission; only an unavailable redundant assertion
    is supported by this first bounded rule.
    """
    from ..reporting.surface import delivered_records
    if not contract:
        return None
    condition=contract["condition"]
    field,limit=condition["field"],condition["value"]
    old,new=(parent.get("finish_result") or {}),(child.get("finish_result") or {})
    if old.get("status")!="done" or new.get("status")!="done":
        return None
    old_catalog,new_catalog=parse_catalog(old.get("summary")),parse_catalog(new.get("summary"))
    if not old_catalog or not new_catalog:
        return None
    a,b=delivered_records(old.get("result")),delivered_records(new.get("result"))
    if not a or not b or len(a)!=1 or len(b)!=1:
        return None
    subject=a[0]["values"].get(contract["subject_field"])
    if not isinstance(subject,str) or not subject or not b[0]["values"].get("entity_0"):
        return None
    def matches(parsed, rows, source):
        return [r for r in parsed["records"] if "profile" in r and
                r["subject_field"]==contract["subject_field"] and r["subject"]==subject
                and r["source_fact_ref"].startswith(source+":")
                and r["source_fact_ref"] in rows[0].get("source_fact_refs",[])
                and field in r["values"]]
    p,c=matches(old_catalog,a,contract["parent_source"]),matches(new_catalog,b,contract["source"])
    if len(p)!=1 or len(c)!=1:
        return None
    p,c=p[0],c[0]
    value=p["values"][field]
    if type(value) is not type(limit) or (value<limit if condition["op"]=="filter_gte" else value!=limit):
        return None
    if (c["values"][field] is not None if omitted else c["values"][field]!=value):
        return None
    if not any(r["parent_source"]==contract["parent_source"]
               and r["parent_fact_ref"]==p["source_fact_ref"] and field in r["shared_fields"]
               for r in c["reference_relations"]):
        return None
    if not public_filter_clause(parent.get("task_instruction"), condition):
        return None
    return {"subject_field":contract["subject_field"],"subject":subject,"field":field,
            "value":value,"parent_fact_ref":p["source_fact_ref"],
            "record_key":list(record_key(c)),"condition":condition}


def contextual_report_impact(state, task_id):
    """Prove disjointness of the visible contextual anomaly and goal handoff.

    The exact typed Result is public; the executor and frozen clean relation
    are independent vetoes. The witness and all comparison operands come
    from received reports. This works identically in journal reward replay,
    which deliberately has no original reviewed-report bank.
    """
    from environment.trajectory_synthesis.subagent.catalog_context import FIELDS_IN_QUESTION
    from ..runtime.faults import relation_rows
    from .goal_assessment import static_consumer_requirements
    scene, tasks = state.scene, state.tasks
    if (not scene.get("problem_spec", {}).get("macro_plan", {}).get("contextual_evidence_plan")
            or FIELDS_IN_QUESTION.search(scene.get("question", ""))
            or state.active_public_conflicts()):
        return None
    issues = contextual_issues(state.public_reports, tasks, task_id)
    if len(issues) != 1:
        return None
    issue = issues[0]
    field = issue["field"]
    from environment import typed_evidence as typed
    parsed = parse_catalog(state.public_reports[task_id]["finish_result"]["summary"])
    record = next(c for c in parsed["records"] if list(record_key(c)) == issue["record_key"])
    support = None
    support_parent = None
    if "profile" in record:
        from environment.task_construction.execution.field_contract import contextual_issue_role, prior_constraint_support
        reserved = set(issue.get("affected_fields",[field]))
        if contextual_issue_role(scene, tasks, state.public_reports, issue) != "optional":
            # The native criterion is goal relevant, not disjoint. Permit
            # only the omission of its later redundant, acquired assertion.
            if (issue["issue_type"] != "I1" or issue["reported_value"] is not None
                    or issue["parent_task_ids"] or reserved != {field}
                    or record["subject_field"]!="event_id"):
                return None
            contract=prior_constraint_support(scene,task_id,field)
            if not contract:
                return None
            support_parent=contract["parent_task_id"]
            support=public_prior_constraint_support(
                contract,state.public_reports.get(support_parent,{}),state.public_reports[task_id])
            if not support or support["record_key"]!=issue["record_key"]:
                return None
            a=state.origin_by_ref.get(support["parent_fact_ref"])
            b=state.origin_by_ref.get(support["record_key"][0])
            if (not a or not b or a==b
                    or not 0<state.public_report_rounds.get(support_parent,0)<state.public_report_rounds.get(task_id,0)
                    or contextual_issues(state.public_reports,tasks,support_parent)):
                return None
    else:
        reserved = set(FIELDS) | {"referenced_revision", "combined_indexed_pages"}
    # Context fields are never part of any executable Goal relation,
    # predicate or acquisition binding. Reject rather than reinterpret them.
    if field not in reserved:
        return None
    # Legacy catalog banks keep the original conservative proof. New typed
    # records use the scoped contract above; do not reintroduce a global
    # same-name field veto after the scoped analysis.
    for task in (tasks.values() if "profile" not in record else []):
        if reserved & set(task["outputs"]["typed_relation"]):
            return None
        for schema in task.get("input_schema", {}).values():
            if not isinstance(schema, list) or reserved & set(schema):
                return None
        for step in task.get("operator_chain", []):
            if any(isinstance(v, str) and v in reserved for v in step.values()):
                return None
    frozen = {row["task_id"]: row["workproduct"] for row in scene["task_feedback"]}
    endpoints = [task_id, *issue["parent_task_ids"]]
    if support_parent is not None:
        endpoints.append(support_parent)
    for tid in endpoints:
        current = state.current.get(tid)
        if (current is None or current.status != "done" or state._goal_visible_discrepancy(tid)
                or relation_rows(state.communicated_product(tid)) != frozen.get(tid)):
            return None
        if not validate_context_acquisition(tasks[tid], state.public_reports[tid],
                relation_rows(state.communicated_product(tid)), current.runtime.get("observed_operator_steps", []),
                scene["world"]["sources"], require_clean=tid != task_id):
            return None
    # Independent catalog observations require distinct real origin roots,
    # not merely different source identifiers or copied reference values.
    if issue["parent_task_ids"]:
        child = next(c for c in parse_catalog(state.public_reports[task_id]["finish_result"]["summary"])["records"]
                     if list(record_key(c)) == issue["record_key"])
        parent_id = issue["parent_task_ids"][0]
        parents = parse_catalog(state.public_reports[parent_id]["finish_result"]["summary"])["records"]
        matched = [p for p in parents if p["subject"] == child["subject"]
                   and p["subject_field"] == child["subject_field"]
                   and any(x["parent_fact_ref"] == p["source_fact_ref"] for x in child["reference_relations"])]
        if len(matched) != 1:
            return None
        a = state.origin_by_ref.get(child["source_fact_ref"])
        b = state.origin_by_ref.get(matched[0]["source_fact_ref"])
        if not a or not b or a == b or state.public_report_rounds.get(parent_id, 0) >= state.public_report_rounds.get(task_id, 0):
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
    def add(scenario,c,field,observed,expected,related=(),parent=None):
        issues.append({"issue_type":scenario,"task_id":task_id,"record_key":list(record_key(c)),
                       "subject":c["subject"],"field":field,"reported_value":observed,
                       "relation_implied_value":expected,"affected_fields":sorted({field,*related}),
                       "parent_task_ids":[parent] if parent else []})
    for c in parsed["records"]:
        p=typed.PROFILES[c["profile"]]
        v=c["values"]
        for field,value in v.items():
            if value is None:
                add("I1",c,field,None,"declared evidence field")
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
                    add("II1",c,field,v[field],pv[field],parent=tid)
            field,ref=p["reference"]
            if rel[ref] is not None and pv[field] is not None and rel[ref]!=pv[field]:
                add("II2",c,ref,rel[ref],pv[field],[field],tid)
            operand,operation,joint,_=p["joint"]
            expected=typed.derive(pv[operand],operation,v[operand])
            if expected is not None and rel[joint] is not None and rel[joint]!=expected:
                add("II3",c,joint,rel[joint],expected,[operand],tid)
    return issues


def _typed_mutations(parsed):
    from environment import typed_evidence as typed
    variants=[]
    for index,c in enumerate(parsed["records"]):
        p=typed.PROFILES[c["profile"]]
        v=c["values"]
        types=typed.field_types(c)
        def emit(scenario,operation,path,value):
            variants.append({"scenario":scenario,"operation":operation,"record_index":index,
                             "record_key":list(record_key(c)),"path":list(path),"replacement":value})
        left,op,right=p["local"]
        # Omit a bound or a native attribute, leaving a declared null.
        for field in [right,*sorted((set(v)&set(typed.NATIVE_TYPES))-set(typed.note_fields(c)))]:
            if v[field] is not None:
                emit("I1","omission",("records",index,"values",field),None)
        note_index=next(i for i,n in enumerate(parsed["notes"]) if record_key(n)==record_key(c))
        for field in typed.note_fields(c):
            for alt in typed.alternate(field,v[field],types[field]):
                emit("I2","substitution",("notes",note_index,"values",field),alt)
        alt=typed.violate_local(v[left],op,v[right],types[right])
        if alt is not None:
            emit("I3","misderivation",("records",index,"values",right),alt)
        # Native field mutations change only the record assertion. If this
        # creates more than one public issue, the shared sampler rejects it.
        for field in sorted({f for rel in c["reference_relations"] for f in rel["shared_fields"]}):
            if field in typed.note_fields(c):
                # Avoid a mixed I2/II1 witness from one mutation.
                continue
            for alt in typed.alternate(field,v[field],types[field]):
                emit("II1","substitution",("records",index,"values",field),alt)
        field,ref=p["reference"]
        operand,operation,joint,jtype=p["joint"]
        for j,rel in enumerate(c["reference_relations"]):
            for alt in typed.alternate(field,rel[ref],types[field]):
                emit("II2","misbinding",("records",index,"reference_relations",j,ref),alt)
            for alt in typed.alternate(joint,rel[joint],jtype):
                emit("II3","misderivation",("records",index,"reference_relations",j,joint),alt)
    return variants


def public_filter_clause(instruction, step):
    """Recognize the same explicitly assigned predicate in public text."""
    import re
    field, limit = step.get("field"), step.get("value")
    op = step.get("op")
    if (op not in {"filter_eq", "filter_gte"} or not isinstance(field, str)
            or type(limit) not in {str, int, float}):
        return None
    text = str(instruction or "").casefold().replace("_", " ")
    name = re.escape(field.casefold().replace("_", " "))
    literal = re.escape(str(limit).casefold().replace("_", " "))
    if isinstance(limit, str):
        literal = r'(?:"' + literal + r'"|\'' + literal + r"\'|" + literal + r")"
    operators = (r"(?:>=|at least|greater than or equal to|no less than|not less than|minimum(?: of)?)"
                 if op == "filter_gte" else r"(?:=|equals|equal to|is|must be)")
    # Bind the field, comparator and value in one explicit clause.
    pattern = r"(?<!\w)" + name + r"\s+(?:must be\s+)?" + operators + r"\s*" + literal + r"(?!\w|\.\d)"
    return bool(re.search(pattern, text))


def public_filter_boundary(instruction, step, values):
    """Both disputed scalar values and the constraint must be public."""
    limit, op, field = step.get("value"), step.get("op"), step.get("field")
    if (not public_filter_clause(instruction,step) or len(values)!=2
            or any(type(v) is not type(limit) for v in values)):
        return None
    outcomes = [v >= limit if op == "filter_gte" else v == limit for v in values]
    if outcomes[0] == outcomes[1]:
        return None
    return {"field": field, "operator": op, "threshold": limit,
            "observed_values": list(values), "satisfies_constraint": outcomes}


def contextual_filter_impact(state, task_id, finding):
    """Positive disruption proof for a cited native scalar at a live filter.

    Restrict to one direct source, one selected record, and one local
    filter applied to that source column without a preceding transformation.
    Private provenance and the real handoff may veto, never supply operands.
    No hypothetical future outcome or arbitrary repair is used as proof.
    """
    from environment.typed_evidence import NATIVE_TYPES
    from environment.task_construction.execution.field_contract import macro_field_contract
    from ..runtime.faults import relation_rows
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
    actual = relation_rows(state.communicated_product(task_id))
    frozen = {r["task_id"]:r["workproduct"] for r in state.scene["task_feedback"]}
    if len(actual) != 1 or actual != frozen.get(task_id) or not validate_context_acquisition(
            task,report,actual,current.runtime.get("observed_operator_steps",[]),
            state.scene["world"]["sources"],require_clean=False):
        return None
    return {"basis":"public_native_filter_boundary_conflict","task_id":task_id,
            "contextual_issue":finding,"constraint":proof,
            "impact_level":"goal_constraint_uncertain","decision_effect":"verification_required"}
