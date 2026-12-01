"""Single-atom, truthful edits of already acquired event evidence.

Use the existing public cited-claim grammar, not unconstrained report
rewriting. A change to an optional assertion is not a delivery fault.
No result fields, source access, executed operator trace or historical
dispatch are changed; a verbatim duplicate Summary display is synchronized. The canonical compact-claim report remains immutable.
"""
from __future__ import annotations

from copy import deepcopy
import json
import re

from environment.trusted.subagent.visible_evidence import (
    compact_event_clause, visible_event_claims,
)
from environment.untrusted.inspection.visible_claim_extraction import extract_visible_claims


def _key(claim):
    return (claim["subject"], claim["attribute"], claim["valid_scope"],
            type(claim["value"]).__name__, repr(claim["value"]))


def _atoms(report, task):
    found, _ = extract_visible_claims(
        report, output_fields=task["outputs"]["typed_relation"],
        source_id=task["source_ids"][0],
    )
    return {json.dumps(c, sort_keys=True, ensure_ascii=False) for c in found}


def _direct_observation(scene, task, oracle):
    sid = task["source_ids"][0]
    refs = {ref for row in oracle["answer_with_provenance"]
            for ref in row["source_fact_refs"] if ref.startswith(sid + ":")}
    matches = [o for o in scene["world"]["sources"][sid]["observations"]
               if refs.intersection(o["fact_refs"])]
    if len(refs) != 1 or len(matches) != 1:
        return None
    obs = matches[0]
    return obs, next(iter(refs))


def event_interventions(scene, task, oracle, report, previous):
    """Enumerate supported atomic additions/removals at one returned slot.

    previous is the actually received earlier-round task/report mapping.
    First implementation supports the compact event report family only.
    A removed eligibility assertion must be optional in the current
    handoff and retain the exact cited condition in an earlier report.
    """
    plan = scene["problem_spec"]["macro_plan"]
    if (plan.get("claim_policy") != "compact_claims_v1"
            or plan.get("mode") != "event"
            or task["source_ids"] not in (["event_ledger"], ["event_ref"])
            or (report.get("finish_result") or {}).get("status") != "done"):
        return []
    sid = task["source_ids"][0]
    match = _direct_observation(scene, task, oracle)
    if match is None:
        return []
    obs, ref = match
    values = obs["values"]
    subject = values.get("event_id")
    if not isinstance(subject, str):
        return []
    summary = report["finish_result"]["summary"]
    existing = visible_event_claims(summary, sid, with_spans=True)
    fields = set(task["outputs"]["typed_relation"])
    out = []
    for field in ("event_status", "event_year"):
        value = values.get(field)
        if field in fields or type(value) is not (str if field == "event_status" else int):
            continue
        atom = {"subject": subject, "attribute": field, "value": value,
                "fact_refs": [ref]}
        clause = compact_event_clause(atom)
        # The grammar must recognize precisely this source-backed claim.
        parsed = visible_event_claims(clause, sid)
        if len(parsed) != 1 or parsed[0]["fact_refs"] != [ref]:
            continue
        key = _key(parsed[0])
        if not any(_key(c) == key for c in existing):
            # Restrict augmentation to a genuinely ancillary attribute, not
            # a newly invented source vote or a replacement for a predicate.
            if field != plan["condition"]["field"]:
                out.append({"operation": "add_context_claim", "source_id": sid,
                            "atom": atom, "clause": clause})
            continue
        if (sid != "event_ref" or field != plan["condition"]["field"]
                or re.search(r"\b(?:corroborat\w*|independent|two sources|both sources)\b",
                             scene["question"], re.I)
                or field in report.get("task_instruction", "")):
            continue
        spans = [c for c in existing if _key(c) == key and c["fact_refs"] == [ref]]
        if len(spans) != 1:
            continue
        # Require a prior explicitly cited assertion of this same condition.
        # A different observation or just the same scalar is not enough.
        witnesses = []
        for tid, earlier in previous.items():
            upstream = next((t for t in scene["macro_graph"]["tasks"]
                             if t["task_id"] == tid), {})
            if (upstream.get("source_ids") != ["event_ledger"]
                    or (earlier.get("finish_result") or {}).get("status") != "done"):
                continue
            for claim in visible_event_claims(
                    (earlier.get("finish_result") or {}).get("summary"), "event_ledger"):
                if _key(claim) != key:
                    continue
                source = scene["world"]["sources"].get("event_ledger", {})
                rows = [o for o in source.get("observations", [])
                        if claim["fact_refs"][0] in o["fact_refs"]]
                if (len(rows) == 1 and rows[0]["values"].get("event_id") == subject
                        and rows[0]["values"].get(field) == value
                        and rows[0].get("evidence_origin_id")):
                    witnesses.append({"task_id": tid, "fact_ref": claim["fact_refs"][0]})
        if witnesses:
            out.append({"operation": "remove_redundant_support", "source_id": sid,
                        "atom": atom, "clause": clause, "prior_support": witnesses,
                        "span": spans[0]["grounded_span"]})
    return out


def apply_intervention(scene, task, oracle, report, previous, intervention):
    """Deterministically apply one enumerated atom, rejecting all drift."""
    if intervention not in event_interventions(scene, task, oracle, report, previous):
        raise ValueError("benign_intervention_not_authorized")
    revised = deepcopy(report)
    finish = revised["finish_result"]
    summary = finish["summary"]
    clause = intervention["clause"]
    if intervention["operation"] == "add_context_claim":
        finish["summary"] = summary.rstrip() + " " + clause
    else:
        start, end = intervention["span"]
        if summary[start:end] != clause:
            raise ValueError("benign_intervention_span_drift")
        finish["summary"] = (summary[:start].rstrip() + " " + summary[end:].lstrip()).strip()
    if not finish["summary"]:
        raise ValueError("benign_intervention_empty_summary")
    # O1 renders Trace Summary as well. If that surface was a verbatim
    # fallback copy of Summary, update the duplicate presentation of the
    # same atom too; never edit independent trace content.
    trace = report.get("trace_summary")
    if trace == summary:
        revised["trace_summary"] = finish["summary"]
    elif intervention["operation"] == "remove_redundant_support" and isinstance(trace, str):
        atom = intervention["atom"]
        # Reject a retained explicit assertion on another public surface.
        # A free-form trace that mentions both the field/value and event
        # may repeat the same support; abstain conservatively.
        if (clause in trace or
                (atom["subject"] in trace and str(atom["value"]) in trace)):
            raise ValueError("benign_support_retained_in_trace")
    before, after = _atoms(report, task), _atoms(revised, task)
    removed, added = before - after, after - before
    expected = (0, 1) if intervention["operation"] == "add_context_claim" else (1, 0)
    if (len(removed), len(added)) != expected:
        raise ValueError("benign_intervention_not_one_visible_atom")
    # Confirm the actual parser delta is precisely the selected cited atom.
    parsed = json.loads(next(iter(added or removed)))
    atom = intervention["atom"]
    if any(parsed[k] != atom[k] for k in ("subject", "attribute", "value", "fact_refs")):
        raise ValueError("benign_intervention_claim_drift")
    return revised
