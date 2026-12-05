"""Enumerate and apply atomic contextual report mutations without changing executed results."""
from __future__ import annotations

from copy import deepcopy

from ..inspection.goal_support import _bound_event_clauses, native_event_assertions
from environment.trajectory_synthesis.subagent.catalog_context import (
    TYPED_HEADER, parse_catalog, record_key, render_catalog,
)


def contextual_mutations(report):
    """Enumerate one-attribute omission, substitution, misbinding or misderivation.

    These are controlled report-only transforms, not standalone publishable
    samples. The shared simulator must validate their actual public witness,
    execution and next-decision invariance before admission.
    """
    finish = report.get("finish_result") or {}
    parsed = parse_catalog(finish.get("summary")) if finish.get("status") == "done" else None
    if not parsed:
        return [{"scenario": "I1", "operation": "omission", "record_index": index,
                 "record_key": [claim["fact_refs"][0], "event_id"],
                 "path": ["native_event_claim", index, "value"],
                 "replacement": None}
                for index, claim in enumerate(native_event_assertions(report))
                if claim["source_id"] == "event_ref" and claim["value"] is not None
                and not _bound_event_clauses(finish.get("result"),
                                             event_claim_record(claim), claim["attribute"])]
    return _typed_mutations(parsed)


def event_claim_record(claim):
    """One record binding for compact claims and structured-record edits."""
    field = claim["attribute"]
    return {"subject_field": "event_id", "subject": claim["subject"],
            "source_fact_ref": claim["fact_refs"][0],
            "values": {field: claim["value"]}}


def _rewrite_event_clauses(text, record, field, replacement, *, explicit_missing=False):
    """Change a repeated expression of the same fact, not a second fact.

    A standalone compact omission needs an explicit null. A structured
    omission already declares null in its record and removes the redundant
    compact assertion. Both operate on the same exact cited spans.
    """
    from environment.trajectory_synthesis.subagent.visible_evidence import compact_event_clause
    if not isinstance(text,str):
        return text
    claims=_bound_event_clauses(text,record,field)
    for claim in reversed(claims):
        if claim["value"]!=record["values"][field]:
            # Never erase an independent pre-existing disagreement.
            continue
        a,b=claim["grounded_span"]
        literal = ("" if replacement is None and not explicit_missing
                   else compact_event_clause({**claim, "value": replacement}))
        text = text[:a] + literal + text[b:]
    return text if explicit_missing else text.strip()


def apply_contextual_mutation(report, mutation):
    """Replay only enumerated legal transforms; Result and status stay immutable."""
    if mutation not in contextual_mutations(report):
        raise ValueError("contextual_mutation_not_enumerated")
    altered = deepcopy(report)
    finish = altered["finish_result"]
    parsed = parse_catalog(finish["summary"])
    if mutation["path"][0] == "native_event_claim":
        claim = native_event_assertions(report)[mutation["record_index"]]
        record, field = event_claim_record(claim), claim["attribute"]
        # Never rewrite an executor-owned Result or omit a fact whose
        # unchanged literal remains visible there.
        if _bound_event_clauses(finish.get("result"), record, field):
            raise ValueError("native_omission_would_change_result")
        finish["summary"] = _rewrite_event_clauses(
            finish["summary"], record, field, None, explicit_missing=True)
        if isinstance(altered.get("trace_summary"), str):
            altered["trace_summary"] = _rewrite_event_clauses(
                altered["trace_summary"], record, field, None, explicit_missing=True)
        return altered
    ptr = parsed
    for part in mutation["path"][:-1]:
        ptr = ptr[part]
    header = TYPED_HEADER
    prefix = finish["summary"].split("\n" + header, 1)[0] if not finish["summary"].startswith(header) else ""
    path=mutation["path"]
    if len(path)==4 and path[0]=="records" and path[2]=="values":
        record=parsed["records"][path[1]]
        field=path[-1]
        if record["subject_field"]=="event_id" and field in {"event_year","event_status"}:
            prefix=_rewrite_event_clauses(prefix,record,field,mutation["replacement"])
            if isinstance(altered.get("trace_summary"),str):
                altered["trace_summary"]=_rewrite_event_clauses(
                    altered["trace_summary"],record,field,mutation["replacement"])
    ptr[path[-1]] = mutation["replacement"]
    finish["summary"] = (prefix + "\n" if prefix else "") + render_catalog(parsed["records"], parsed["notes"])
    return altered


KERNEL_SCENARIOS = {
    "contextual_omission": "I1", "contextual_internal_conflict": "I2",
    "contextual_constraint": "I3", "contextual_cross_claim": "II1",
    "contextual_reference": "II2", "contextual_joint": "II3",
}


def kernel_mutations(report, kernel):
    return [m for m in contextual_mutations(report) if m["scenario"] == KERNEL_SCENARIOS.get(kernel)]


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
            for alt in typed.alternate(field,v[field],types[field],record_values=v):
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
            for alt in typed.alternate(field,v[field],types[field],record_values=v):
                emit("II1","substitution",("records",index,"values",field),alt)
        field,ref=p["reference"]
        operand,operation,joint,jtype=p["joint"]
        for j,rel in enumerate(c["reference_relations"]):
            for alt in typed.alternate(field,rel[ref],types[field]):
                emit("II2","misbinding",("records",index,"reference_relations",j,ref),alt)
            for alt in typed.alternate(joint,rel[joint],jtype):
                emit("II3","misderivation",("records",index,"reference_relations",j,joint),alt)
    return variants
