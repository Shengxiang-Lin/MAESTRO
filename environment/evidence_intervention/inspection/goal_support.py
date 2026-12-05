"""Public evidence support: explicit predicate and cited handoff binding.

The same qualification contract is evaluated over native compact claims
or structured contextual records. Neither representation creates another
observation, and private checks can only veto an unsupported handoff.
"""
from __future__ import annotations

from environment.trajectory_synthesis.subagent.catalog_context import (
    HEADER, PREFIX, TYPED_HEADER, TYPED_RECORD, parse_catalog, record_key,
)

def public_delivery_refs(task, report, actual_rows, steps):
    """Bind a complete public handoff to its actually acquired source roots.

    An upstream inherited FactRef is not a direct observation of this
    producer. Return only cited refs acquired by a scan/keyed lookup in
    the selected task's source scope, or None for an unsupported delivery.
    This is a private admission veto, not a source of public claim values.
    """
    from environment.evidence_semantics.report_surface import delivered_records
    finish = (report or {}).get("finish_result") or {}
    if (finish.get("status") != "done" or not actual_rows
            or delivered_records(finish.get("result", "")) != actual_rows):
        return None
    selected = {ref for row in actual_rows for ref in row["source_fact_refs"]}
    authorized = set(task.get("source_ids", []))
    sources = {node["id"]: node["source_id"] for node in task.get("operator_chain", [])
               if node["op"] in {"scan", "lookup_by_key"}
               and node.get("source_id") in authorized}
    return {ref for step in steps if step.get("node_id") in sources
            for ref in step.get("supporting_fact_refs", [])
            if ref in selected and ref.split(":", 1)[0] == sources[step["node_id"]]}


def received_handoff(state, task_id, *, allow_disputed=False,
                     require_unchanged=False, single_record=False):
    """Use the executed producer (including an authorized OR route).

    Availability in the World is insufficient. The current communicated
    relation must match the actually returned Result, with direct source
    citations bound to the actual operator trace. Callers may additionally
    demand exact frozen-handoff equality when proving that a contextual
    mutation changed no goal evidence. No frozen values are returned.
    """
    from environment.task_construction.execution import program_ir
    from environment.task_construction.execution.alternative_access import (
        PRIMARY, task_for_route,
    )
    current = state.current.get(task_id)
    if (current is None or task_id not in state.tasks
            or current.status not in ({"done", "disputed"} if allow_disputed else {"done"})):
        return None
    product = state.communicated_product(task_id)
    if product is None:
        return None
    actual = program_ir.relation_rows(product)
    if single_record and len(actual) != 1:
        return None
    if require_unchanged:
        expected = next((r["workproduct"] for r in state.scene.get("task_feedback", [])
                         if r["task_id"] == task_id), None)
        if actual != expected:
            return None
    try:
        task = task_for_route(state.scene, state.tasks[task_id],
                              current.runtime.get("acquisition_route", PRIMARY))
    except (KeyError, TypeError, ValueError):
        return None
    report = state.public_reports.get(task_id, {})
    refs = public_delivery_refs(task, report, actual,
                               current.runtime.get("observed_operator_steps", []))
    if refs is None:
        return None
    return {"task": task, "rows": actual, "direct_fact_refs": refs}


def public_filter_clause(instruction, step):
    """Recognize the same explicitly assigned predicate in public text."""
    import re
    field, limit = step.get("field"), step.get("value")
    op = step.get("op")
    if (op not in {"filter_eq", "filter_gte"} or not isinstance(field, str)
            or type(limit) not in {str, int, float}):
        return None
    # Keep identifier boundaries intact. Normalizing the entire text
    # turned another_event_year into "another event year", admitting
    # an unrelated identifier as the requested field.
    text = str(instruction or "").casefold()
    name = re.escape(field.casefold()).replace("_", "[_ ]").replace(r"\ ", "[_ ]")
    literal = re.escape(str(limit).casefold()).replace("_", "[_ ]").replace(r"\ ", "[_ ]")
    if isinstance(limit, str):
        literal = r'(?:"' + literal + r'"|\'' + literal + r"\'|" + literal + r")"
    # A copula is grammatical, not a different comparison operator.
    # Accept it only when followed by an explicit range comparator.
    operators = (r"(?:(?:is|must be)\s+)?(?:>=|at least|greater than or equal to|no less than|not less than|minimum(?: of)?)"
                 if op == "filter_gte" else r"(?:must be\s+)?(?:=|equals|equal to|is(?:\s+exactly)?|must be(?:\s+exactly)?)")
    # Bind the field, comparator and value in one explicit clause.
    pattern = r"(?<!\w)" + name + r"(?:\s+|(?=[=>]))" + operators + r"\s*" + literal + r"(?!\w|\.\d)"
    return bool(re.search(pattern, text))


def public_filter_evaluation(instruction, step, values):
    """Evaluate only explicitly assigned predicates over public operands."""
    limit, op, field = step.get("value"), step.get("op"), step.get("field")
    if (not public_filter_clause(instruction,step) or not values
            or any(type(v) is not type(limit) for v in values)):
        return None
    return {"field":field,"operator":op,"threshold":limit,"observed_values":list(values),
            "satisfies_constraint":[v>=limit if op=="filter_gte" else v==limit for v in values]}


def public_filter_boundary(instruction, step, values):
    """A positive boundary witness, not merely a failed invariance proof."""
    proof=public_filter_evaluation(instruction,step,values)
    return proof if proof and len(values)==2 and len(set(proof["satisfies_constraint"]))==2 else None


def _bound_event_clauses(text, record, field):
    """Reuse the existing literal claim parser and its exact cited spans."""
    from environment.trajectory_synthesis.subagent.visible_evidence import visible_event_claims
    if record["subject_field"] != "event_id" or field not in {"event_year","event_status"}:
        return []
    ref=record["source_fact_ref"]
    return [claim for claim in visible_event_claims(text,ref.split(":",1)[0],with_spans=True)
            if claim["subject"]==record["subject"] and claim["attribute"]==field
            and claim["fact_refs"]==[ref]]


def _event_surface_values(report, record, field):
    finish=report.get("finish_result") or {}
    return [c["value"] for text in (finish.get("summary"),finish.get("result"),report.get("trace_summary"))
            for c in _bound_event_clauses(text,record,field)]


def _independent_prior(state, parent_id, child_id, parent_ref, child_ref):
    """Common source-origin and delivery-order admission veto."""
    a,b=state.origin_by_ref.get(parent_ref),state.origin_by_ref.get(child_ref)
    return bool(a and b and a!=b
                and 0<state.public_report_rounds.get(parent_id,0)<state.public_report_rounds.get(child_id,0))


def native_event_assertions(report):
    """Explicit, cited native assertions on a cleanly bound compact surface.

    A null literal denotes explicitly unavailable evidence, not a factual
    value. Silence, inconsistent duplicate assertions, mixed Catalog text,
    and uncited prose are not admitted as an omission witness.
    """
    from environment.trajectory_synthesis.subagent.visible_evidence import visible_event_claims
    finish = (report or {}).get("finish_result") or {}
    if finish.get("status") != "done":
        return []
    texts = (finish.get("summary"), finish.get("result"), report.get("trace_summary"))
    if any(marker in str(text or "") for text in texts
           for marker in (HEADER, PREFIX, TYPED_HEADER, TYPED_RECORD)):
        return []
    from environment.evidence_semantics.report_surface import delivered_records
    rows = delivered_records(finish.get("result"))
    if not rows or len(rows) != 1:
        return []
    refs = set(rows[0]["source_fact_refs"])
    def claims(text):
        return [c for sid in ("event_ledger", "event_ref")
                for c in visible_event_claims(text, sid, include_missing=True)]
    primary = claims(texts[0])
    keys = [(c["subject"], c["attribute"], tuple(c["fact_refs"])) for c in primary]
    if not primary or len(keys) != len(set(keys)):
        return []
    if any(not set(c["fact_refs"]) <= refs for c in primary):
        return []
    for text in texts[1:]:
        if any(c not in primary for c in claims(text)):
            return []
    return primary


def _compact_prior_claims(contract, parent, child, rows, subject):
    """Bind native claim literals to their own delivered source references.

    An explicit cited null is an omission; an absent assertion is not.
    Mixed or ambiguous structured context must use its consistency checks.
    """
    matched = []
    field = contract["condition"]["field"]
    for report, row, source in zip(
            (parent, child), rows, (contract["parent_source"], contract["source"])):
        claims = [c for c in native_event_assertions(report)
                  if c["attribute"] == field and c["source_id"] == source]
        if len(claims) != 1:
            return None
        claim = claims[0]
        if claim["subject"] != subject or claim["fact_refs"][0] not in row["source_fact_refs"]:
            return None
        matched.append(claim)
    if matched[0]["value"] is None:
        return None
    if matched[0]["fact_refs"][0] not in rows[1].get("source_fact_refs", []):
        return None
    return matched


def public_prior_constraint_support(contract, parent, child, *, issue_type="I1"):

    """Bind the existing two acquired reports to the same event and predicate.

    No origin, private result or future report can supply a value.
    For II1, retain both distinct reported values and their predicate
    outcomes: the caller must distinguish invariant eligibility from
    a boundary conflict. Never resolve the exact disputed fact here.
    """
    from environment.evidence_semantics.report_surface import delivered_records
    if not contract or issue_type not in {"I1","II1"}:
        return None
    condition=contract["condition"]
    field=condition["field"]
    old,new=(parent.get("finish_result") or {}),(child.get("finish_result") or {})
    if old.get("status")!="done" or new.get("status")!="done":
        return None
    a,b=delivered_records(old.get("result")),delivered_records(new.get("result"))
    if not a or not b or len(a)!=1 or len(b)!=1:
        return None
    subject=a[0]["values"].get(contract["subject_field"])
    if not isinstance(subject,str) or not subject or not b[0]["values"].get("entity_0"):
        return None
    old_catalog,new_catalog=parse_catalog(old.get("summary")),parse_catalog(new.get("summary"))
    if old_catalog and new_catalog:
        def matches(parsed, rows, source):
            return [r for r in parsed["records"] if r["subject_field"]==contract["subject_field"] and r["subject"]==subject
                    and r["source_fact_ref"].startswith(source+":")
                    and r["source_fact_ref"] in rows[0].get("source_fact_refs",[])
                    and field in r["values"]]
        p,c=matches(old_catalog,a,contract["parent_source"]),matches(new_catalog,b,contract["source"])
        if len(p)!=1 or len(c)!=1:
            return None
        p,c=p[0],c[0]
        value, reported = p["values"][field], c["values"][field]
        if (any(v!=value for v in _event_surface_values(parent,p,field))
                or any(v!=reported for v in _event_surface_values(child,c,field))):
            return None
        if not any(r["parent_source"]==contract["parent_source"]
                   and r["parent_fact_ref"]==p["source_fact_ref"] and field in r["shared_fields"]
                   for r in c["reference_relations"]):
            return None
        parent_ref, child_key = p["source_fact_ref"], list(record_key(c))
    elif not old_catalog and not new_catalog:
        matched = _compact_prior_claims(contract, parent, child, (a[0], b[0]), subject)
        if not matched:
            return None
        p, c = matched
        value, reported = p["value"], c["value"]
        parent_ref, child_key = p["fact_refs"][0], [c["fact_refs"][0], contract["subject_field"]]
    else:
        return None
    if issue_type=="I1":
        if reported is not None:
            return None
        evaluation=public_filter_evaluation(parent.get("task_instruction"),condition,[value])
    else:
        if reported is None or reported==value:
            return None
        evaluation=public_filter_evaluation(parent.get("task_instruction"),condition,[value,reported])
    if not evaluation or not evaluation["satisfies_constraint"][0]:
        return None
    return {"subject_field":contract["subject_field"],"subject":subject,"field":field,
            "value":value,"parent_fact_ref":parent_ref,
            "record_key":child_key,"condition":condition,
            **({"reported_value":reported,"constraint":evaluation} if issue_type=="II1" else {})}


def native_constraint_conflict_impact(state, task_ids, claim, values):
    """A native, already received II1 disagreement can be nonblocking.

    No catalog or fault metadata supplies a witness. Both acquired
    handoffs must stay unchanged and both observed values must satisfy
    the same explicit predicate. The exact value remains contested.
    """
    from environment.task_construction.execution.field_contract import (
        prior_constraint_support, scoped_consumer_requirements,
    )
    if len(task_ids) != 2 or claim.get("valid_scope") != "event_eligibility":
        return None
    pid, tid = task_ids
    field = claim.get("attribute")
    contract = prior_constraint_support(state.scene, tid, field)
    if not contract or contract["parent_task_id"] != pid:
        return None
    parent, child = (state.public_reports.get(k, {}) for k in task_ids)
    # The existing structured inspector owns structured/mixed reports.
    # Do not publish a second proof of the same linked assertion.
    if any(parse_catalog((r.get("finish_result") or {}).get("summary"))
           for r in (parent, child)):
        return None
    support = public_prior_constraint_support(contract, parent, child, issue_type="II1")
    if (not support or support["subject"] != claim.get("subject")
            or list(values) != [support["value"], support["reported_value"]]
            or support["constraint"]["satisfies_constraint"] != [True, True]
            or not _independent_prior(state, pid, tid, support["parent_fact_ref"], support["record_key"][0])):
        return None
    endpoints = []
    for k, ref in zip(task_ids, (support["parent_fact_ref"], support["record_key"][0])):
        handoff = received_handoff(state, k, require_unchanged=True, single_record=True)
        if (handoff is None or ref not in handoff["direct_fact_refs"]
                or state.visible_discrepancy(k)):
            return None
        current = state.current[k]
        consumers = scoped_consumer_requirements(state, k)
        if (not consumers or any(field in c["required_fields"] for c in consumers)
                or any(not set(c["required_fields"]) <= set(current.available_fields) for c in consumers)):
            return None
        endpoints.append({"task_id": k, "direct_consumers": consumers})
    return {"basis": "public_prior_constraint_invariant_conflict",
            "claim": dict(claim), "observed_values": list(values),
            "support": support, "endpoints": endpoints,
            "impact_level": "none", "decision_effect": "invariance_allowed"}
