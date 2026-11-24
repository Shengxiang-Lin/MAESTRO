"""Controlled, same-surface delivery of an actually misderived scalar.

No new boilerplate or removed evidence: reuse the reviewed report's
wording and replace only the delivered output literal. Unsupported surfaces
fail closed rather than manufacturing a cross-report witness.
"""
from copy import deepcopy
from environment.trusted.subagent.public_surface import reviewed_public_view
from ..inspection.joint_evidence import public_rows, _literal_pattern
from ..runtime.faults import relation_rows, FaultUnsupported
from .surface import sanitize_public_report


def render_joint_delivery(base, task, attempt, reviewed):
    if reviewed is None:
        raise FaultUnsupported("joint_delivery_requires_reviewed_surface")
    old_rows = reviewed.get("answer_with_provenance") or []
    new_rows = relation_rows(attempt.product)
    fields = task["outputs"]["typed_relation"]
    if len(fields) != 1 or len(old_rows) != 1 or len(new_rows) != 1:
        raise FaultUnsupported("joint_delivery_requires_scalar_output")
    field = fields[0]
    old, new = old_rows[0]["values"][field], new_rows[0]["values"][field]
    if old == new or type(old) not in {str, int, float} or type(new) not in {str, int, float}:
        raise FaultUnsupported("joint_delivery_requires_changed_scalar")
    public = reviewed_public_view(reviewed)
    result = deepcopy(base)
    result.pop("_report_mode", None)
    result["finish_result"] = deepcopy(public["finish_result"])
    result["trace_summary"] = (public.get("trace_summary", {}).get("narrative")
                               or result["finish_result"]["summary"])
    rows = public_rows(result, fields)
    if not rows or len(rows) != 1 or rows[0][field] != old:
        raise FaultUnsupported("joint_delivery_clean_literal_not_aligned")
    from .surface import delivered_records
    if delivered_records(result["finish_result"]["result"]) is not None:
        raise FaultUnsupported("joint_delivery_cited_surface_not_supported")
    visible_old = rows[0][field]
    pattern = _literal_pattern(visible_old)
    if len(pattern.findall(result["finish_result"]["result"])) != 1:
        raise FaultUnsupported("joint_delivery_ambiguous_result_literal")
    # Replace all equivalent output mentions without changing other wording.
    # Preflight excludes aliasing between the output and matched operands.
    for key in ("result", "summary"):
        result["finish_result"][key] = pattern.sub(lambda _: str(new),
                                                    result["finish_result"][key])
    result["trace_summary"] = pattern.sub(lambda _: str(new), result["trace_summary"])
    result = sanitize_public_report(result)
    parsed = public_rows(result, fields)
    if not parsed or len(parsed) != 1 or parsed[0][field] != new:
        raise FaultUnsupported("joint_delivery_changed_literal_not_aligned")
    return result, {"status": "accepted", "mode": "controlled_untrusted_report",
                    "fault_surface": "execution", "llm_authored": False,
                    "same_reviewed_surface": True}
