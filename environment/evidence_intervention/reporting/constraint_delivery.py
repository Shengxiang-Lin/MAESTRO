"""Preserve a reviewed closed candidate surface under one member replacement."""
from copy import deepcopy
import json
from environment.trajectory_synthesis.subagent.public_surface import reviewed_public_view
from ..runtime.faults import FaultUnsupported, relation_rows
from ..inspection.joint_evidence import _literal_pattern
from .surface import delivered_records, parse_records, render_records


def render_constraint_delivery(base, task, attempt, reviewed):
    if not reviewed or reviewed.get("closed_candidate_delivery") is not True:
        raise FaultUnsupported("candidate_delivery_requires_reviewed_closed_set")
    public = reviewed_public_view(reviewed)
    result = deepcopy(base)
    result.pop("_report_mode", None)
    result["finish_result"] = deepcopy(public["finish_result"])
    result["trace_summary"] = (public.get("trace_summary", {}).get("narrative")
                               or result["finish_result"]["summary"])
    finish = result["finish_result"]
    before = delivered_records(finish["result"])
    after = relation_rows(attempt.product)
    if not before or len(before) != len(after):
        raise FaultUnsupported("candidate_delivery_not_closed")
    changes = [i for i, (a, b) in enumerate(zip(before, after))
               if a["values"] != b["values"]]
    if len(changes) != 1:
        raise FaultUnsupported("candidate_delivery_not_single_member")
    i = changes[0]
    old, new = before[i]["values"]["case_id"], after[i]["values"]["case_id"]
    if any(a["values"] != b["values"] or
           set(a.get("source_fact_refs", [])) != set(b.get("source_fact_refs", []))
           for j, (a, b) in enumerate(zip(before, after)) if j != i):
        raise FaultUnsupported("candidate_delivery_untouched_rows_changed")
    # Keep the exact record encoding family; never drop a field or citation.
    replacement = deepcopy(before[i])
    replacement["values"] = deepcopy(after[i]["values"])
    replacement["source_fact_refs"] = list(after[i]["source_fact_refs"])
    updated = deepcopy(before)
    updated[i] = replacement
    if parse_records(finish["result"]) is not None:
        finish["result"] = render_records(updated)
    else:
        raw = json.loads(finish["result"])
        if not isinstance(raw, list) or any("values" not in row for row in raw):
            raise FaultUnsupported("candidate_delivery_unsupported_json_surface")
        raw[i] = replacement
        finish["result"] = json.dumps(raw, ensure_ascii=False, separators=(",", ":"))
    # Only change the member and its unambiguously matched citations.
    # A source-specific citation is not interchangeable with another source.
    old_refs = set(before[i].get("source_fact_refs", []))
    new_refs = set(after[i]["source_fact_refs"])
    other_refs = {ref for j, row in enumerate(before) if j != i
                  for ref in row.get("source_fact_refs", [])}
    for container, key in ((finish, "summary"), (result, "trace_summary")):
        text = container[key]
        if _literal_pattern(new).search(text):
            raise FaultUnsupported("candidate_delivery_ambiguous_narrative_member")
        for ref in sorted(old_refs - new_refs):
            if not _literal_pattern(ref).search(text):
                continue
            same_source = [x for x in new_refs - old_refs
                           if x.split(":", 1)[0] == ref.split(":", 1)[0]]
            old_source = [x for x in old_refs - new_refs
                          if x.split(":", 1)[0] == ref.split(":", 1)[0]]
            if ref in other_refs or len(same_source) != 1 or len(old_source) != 1:
                raise FaultUnsupported("candidate_delivery_ambiguous_narrative_citation")
            text = _literal_pattern(ref).sub(lambda _: same_source[0], text)
        container[key] = _literal_pattern(old).sub(lambda _: new, text)
    parsed = delivered_records(finish["result"])
    if parsed != updated:
        raise FaultUnsupported("candidate_delivery_reparse_mismatch")
    return result, {"status": "accepted", "mode": "controlled_untrusted_report",
                    "fault_surface": "execution", "llm_authored": False,
                    "same_reviewed_surface": True}
