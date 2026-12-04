"""Grounded record context, separate from the executable handoff.

Only directly acquired, selected source records can supply public context.
The field-role analysis is a construction affordance, not an impact label.
"""
from __future__ import annotations

from collections import defaultdict
import json
import re

# Start with display attributes. Never publish arbitrary unused source
# fields, selectors, identifiers, measures or hidden source observations.
DISPLAY_FIELDS = frozenset({"project_name", "event_name", "description"})
IDENTITY_FIELDS = ("event_id", "project_id", "case_id", "candidate_id",
                   "route_key", "entity_final", "entity_0", "entity_1",
                   "entity_2", "entity_3", "record_key_1", "record_key_2",
                   "accession_id", "entry_label")
MAX_CONTEXT_CLAIMS = 2
_KEYS = ("field", "left_field", "right_field", "input_key_field",
         "key_field", "left_on", "right_on", "subject_field")
_PREFIX = "Source record "
_JSON_STRING = r'"(?:[^"\\\r\n]|\\.)*"'
_CLAUSE = re.compile(
    r'(?<!\S)Source record ([A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+) identifies '
    r'([a-z][a-z_0-9]*) (' + _JSON_STRING + r') with '
    r'(project_name|event_name|description) = (' + _JSON_STRING + r')\.'
)


def _valid_literal(value):
    from .report.surface import clean_public_prose
    return (isinstance(value, str) and 0 < len(value.strip()) <= 120
            and not any(ord(ch) < 32 for ch in value)
            and clean_public_prose(value) == value)


def render_context_claim(claim):
    return (_PREFIX + claim["fact_refs"][0] + " identifies " + claim["subject_field"]
            + " " + json.dumps(claim["subject"], ensure_ascii=False)
            + " with " + claim["attribute"] + " = "
            + json.dumps(claim["value"], ensure_ascii=False) + ".")


def visible_context_claims(summary, source_id=None):
    """Literal public parser. A private fact index cannot fill absent claims."""
    if not isinstance(summary, str):
        return []
    found = []
    for match in _CLAUSE.finditer(summary):
        ref, subject_field, subject, field, value = match.groups()
        if subject_field not in IDENTITY_FIELDS or (source_id is not None
                and ref.split(":", 1)[0] != source_id):
            continue
        try:
            subject, value = json.loads(subject), json.loads(value)
        except ValueError:
            continue
        if not _valid_literal(subject) or not _valid_literal(value):
            continue
        found.append({"subject_field": subject_field, "subject": subject,
                      "attribute": field, "value": value, "fact_refs": [ref]})
    return found


def _question_mentions(question, field, value):
    return not question or any(re.search(r"(?<!\w)" + re.escape(x) + r"(?!\w)", question, re.I)
                               for x in (field, field.replace("_", " "), value) if x)


def analyze_record_context(scene, task, workproduct, evidence_steps, fact_index):
    """Inventory actual acquired evidence; propose only unambiguous context.

    Source schema and actual acquisition are intentionally separate. Each
    proposed claim must be tied to an acquired fact supporting an actual
    delivered row and share an explicit record identifier with that row.
    """
    output = set(task["outputs"]["typed_relation"])
    direct = set(task.get("source_ids", []))
    tasks = scene["macro_graph"]["tasks"]
    consumers = [t for t in tasks if task["task_id"] in t.get("depends_on", [])]
    downstream = set()
    for child in consumers:
        idx = child["depends_on"].index(task["task_id"])
        schema = child.get("input_schema", {}).get("input_" + str(idx))
        if not isinstance(schema, list):
            downstream = None
            break
        downstream.update(schema)
    keys = {step.get(k) for step in task.get("operator_chain", []) for k in _KEYS}
    acquired = {ref for step in evidence_steps if step["operation"] in {"scan", "lookup_by_key"}
                for ref in step["supporting_fact_refs"]
                if ref in fact_index and fact_index[ref]["source_id"] in direct
                and fact_index[ref]["source_id"] == step.get("source_id")}
    selected = {ref for row in workproduct for ref in row["source_fact_refs"]} & acquired
    source_fields = {field for sid in direct for obs in scene["world"]["sources"][sid]["observations"]
                     for field in obs["values"]}
    acquired_fields = {field for ref in acquired for field in fact_index[ref]["values"]}
    selected_fields = {field for ref in selected for field in fact_index[ref]["values"]}
    projected = selected_fields - output
    # For a first production path require one direct source and one row.
    # Multi-record/ambiguous source association is inventoried but abstains.
    candidates = []
    if (len(direct) == 1 and len(workproduct) == 1 and consumers and downstream is not None
            and len(selected) == 1 and task["task_id"] != scene["macro_graph"]["terminal_task_id"]):
        ref = next(iter(selected))
        values = fact_index[ref]["values"]
        row = workproduct[0]["values"]
        identity = next((field for field in IDENTITY_FIELDS
                         if field in row and _valid_literal(row[field])
                         and row[field] == values.get(field)), None)
        if identity:
            for field in sorted(DISPLAY_FIELDS & projected - downstream - keys):
                value = values.get(field)
                if not _valid_literal(value) or _question_mentions(scene.get("question", ""), field, value):
                    continue
                # Alternatives must also have been acquired in this Macro;
                # this diagnostic never supplies unobserved values to Main.
                alternatives = sorted({fact_index[r]["values"][field] for r in acquired
                    if r != ref and _valid_literal(fact_index[r]["values"].get(field))
                    and fact_index[r]["values"][field] != value})
                candidates.append({"claim": {"subject_field": identity, "subject": row[identity],
                    "attribute": field, "value": value, "fact_refs": [ref]},
                    "acquired_alternative_count": len(alternatives)})
    return {"direct_source_fields": sorted(source_fields), "acquired_fields": sorted(acquired_fields),
            "selected_source_fields": sorted(selected_fields), "handoff_fields": sorted(output),
            "consumer_contract_fields": sorted(downstream) if downstream is not None else None,
            "producer_constraint_fields": sorted(k for k in keys if isinstance(k, str)),
            "projected_away_fields": sorted(projected),
            "acquired_fact_count": len(acquired), "selected_acquired_fact_count": len(selected),
            "context_candidates": candidates,
            "public_context_claims": [c["claim"] for c in candidates[:MAX_CONTEXT_CLAIMS]]}


def validate_published_context(report, expected):
    """Recompute the bounded context against the frozen Oracle on replay.

    Existing reviewed banks without the new publication marker remain valid.
    Newly published claims are exact; missing/tampered clauses fail closed.
    """
    summary = report["finish_result"]["summary"]
    marker = report.get("report_authoring", {}).get("context_claims_published")
    parsed = visible_context_claims(summary)
    if marker is None and not parsed:
        return
    if (type(marker) is not int or marker < 1 or marker != len(expected)
            or report.get("record_context_claims") != expected
            or parsed != expected
            or any(summary.count(render_context_claim(claim)) != 1 for claim in expected)):
        raise ValueError("trusted_main_record_context_drift:" + report["macro_task_id"])
