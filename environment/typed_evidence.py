"""Typed relational evidence contracts, independent of scenario and goal impact.

Profiles describe fictional operational records, not new real-world facts.
Native attributes are copied only from the actual source observation.
All types/relations are public contracts; no role or fault label is encoded.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import date, timedelta
import re

POLICY = "typed_relational_context"
# Subject identity is distinct from an arbitrary string-valued column.
# Entity positions are schema roles, not independent sources; identical
# values in different roles must not be merged into one context record.
_SUBJECT_KEYS = frozenset({"case_id", "project_id", "event_id",
                           "observation_id", "entity_final", "resource_id", "tag_group_id"})
_ENTITY_POSITION = re.compile(r"entity_[0-9]+")


def is_subject_field(field):
    return isinstance(field, str) and (
        field in _SUBJECT_KEYS or bool(_ENTITY_POSITION.fullmatch(field)))


def subject_fields(schema):
    """Typed source identity roles; never infer an identity from a measure."""
    return sorted(field for field, kind in schema.items()
                  if kind == "str" and is_subject_field(field))


def valid_subject(value):
    # Entity identifiers may be full IRIs. Keep exact identifiers, not
    # truncated aliases that could accidentally conflate two subjects.
    return (isinstance(value, str) and 0 < len(value.strip()) <= 1024
            and not any(ord(c) < 32 for c in value))

NATIVE_TYPES = {"project_name": "str", "event_name": "str",
                "event_year": "int", "event_status": "str",
                "item_tag": "str", "collection_tag": "str"}
# Native attributes that share a bounded value vocabulary. For strings
# without an enumerated domain, use an actually observed alternative in
# the same record rather than inventing a label.
COOBSERVED_VALUE_DOMAINS = (frozenset({"item_tag", "collection_tag"}),)
# Native group attributes describe the group rather than each dossier
# in that group. Avoid publishing duplicate claims under a second subject.
NATIVE_SUBJECT_FIELDS = {"item_tag": "tag_group_id", "collection_tag": "tag_group_id"}


def subject_values(source_values, subject_field):
    return {k: v for k, v in source_values.items()
            if k not in NATIVE_SUBJECT_FIELDS or NATIVE_SUBJECT_FIELDS[k] == subject_field}
DOMAINS = {
    "participant_type": ("Public", "Staff", "Invited"),
    "reporting_region": ("North", "Central", "South"),
    "collection_type": ("Historical", "Technical", "General"),
    "review_status": ("Reviewed", "Pending", "Registered"),
    "event_status": ("completed", "scheduled", "recorded"),
}
TOPICS = ("education", "health", "culture", "transport", "environment", "science")
# Each profile declares roles for the SAME relation operators.
PROFILES = {
    "attendance": {
        "types": {"participant_type": "str", "registration_date": "date",
                  "registered_count": "int", "attendance_count": "int"},
        "shared": "participant_type", "note": "registration_date",
        "local": ["attendance_count", "le", "registered_count"],
        "reference": ["registration_date", "referenced_registration_date"],
        "joint": ["attendance_count", "sum", "combined_attendance_count", "int"],
    },
    "timeline": {
        "types": {"reporting_region": "str", "start_date": "date", "end_date": "date"},
        "shared": "reporting_region", "note": "start_date",
        "local": ["start_date", "le", "end_date"],
        "reference": ["start_date", "referenced_start_date"],
        "joint": ["start_date", "date_gap", "date_gap_days", "int"],
    },
    "coverage": {
        "types": {"collection_type": "str", "review_status": "str",
                  "requested_topics": "set", "covered_topics": "set"},
        "shared": "collection_type", "note": "review_status",
        "local": ["covered_topics", "subset", "requested_topics"],
        "reference": ["review_status", "referenced_review_status"],
        "joint": ["covered_topics", "intersection", "common_topics", "set"],
    },
}


def value_type(value, kind):
    if value is None:
        return True
    if kind == "int":
        return type(value) is int and 0 <= value <= 1000000
    if kind == "str":
        return isinstance(value, str) and 0 < len(value.strip()) <= 120 and not any(ord(c)<32 for c in value)
    if kind == "date":
        try:
            return isinstance(value, str) and date.fromisoformat(value).isoformat() == value
        except ValueError:
            return False
    if kind == "set":
        return (isinstance(value, list) and len(value) <= 32
                and all(value_type(v, "str") and v is not None for v in value)
                and value == sorted(set(value)))
    return False


def field_types(record):
    profile = PROFILES[record["profile"]]
    values = record["values"]
    return {**profile["types"], **{k: kind for k,kind in NATIVE_TYPES.items()
                                    if k in values and k not in profile["types"]}}


def note_fields(record):
    shared = {f for rel in record["reference_relations"] for f in rel["shared_fields"]}
    return [PROFILES[record["profile"]]["note"], *sorted((set(record["values"]) & set(NATIVE_TYPES)) - shared)]


def local_holds(a, op, b):
    if a is None or b is None:
        return None
    if op == "le":
        return a <= b
    if op == "subset":
        return set(a) <= set(b)
    raise ValueError("unsupported_context_constraint")


def derive(a, op, b):
    if a is None or b is None:
        return None
    if op == "sum":
        return a + b
    if op == "date_gap":
        return abs((date.fromisoformat(a) - date.fromisoformat(b)).days)
    if op == "intersection":
        return sorted(set(a) & set(b))
    raise ValueError("unsupported_context_joint")


def alternate(field, value, kind, *, record_values=None):
    """Bounded typed counterfactual values, never new source observations."""
    if value is None:
        return []
    if kind == "int":
        if field == "event_year":
            return [v for v in (value + 1, value - 1) if 0 <= v <= 1000000]
        return [value + 1] if value < 1000000 else [value - 1]
    if kind == "date":
        try:
            return [(date.fromisoformat(value) + timedelta(days=1)).isoformat()]
        except OverflowError:
            return []
    if kind == "set":
        return [value[:-1]] if value else [[TOPICS[0]]]
    if field in DOMAINS:
        return [x for x in DOMAINS[field] if x != value]
    if kind == "str" and record_values:
        for group in COOBSERVED_VALUE_DOMAINS:
            if field in group:
                return sorted({record_values[k] for k in group - {field}
                               if k in record_values and record_values[k] != value
                               and record_values[k] is not None
                               and value_type(record_values[k], kind)})
    # Names must not be replaced by invented entities/labels. The original
    # evidence is kept; actual alternate names need a source-backed candidate.
    return []


def violate_local(left, op, right, kind):
    if left is None or right is None:
        return None
    if op == "le" and kind == "int" and left > 0:
        return left - 1
    if op == "le" and kind == "date":
        try:
            return (date.fromisoformat(left) - timedelta(days=1)).isoformat()
        except OverflowError:
            return None
    if op == "subset" and left:
        return sorted(set(right) - {left[0]})
    return None


def materialize_values(profile, shared_number, local_number, source_values):
    """Generate clean operational facts without conditioning on goal eligibility."""
    p = PROFILES[profile]
    shared = p["shared"]
    values = {shared: DOMAINS[shared][shared_number % len(DOMAINS[shared])]}
    if profile == "attendance":
        registered = 12 + local_number % 48
        values.update(registration_date=(date(2024,1,1) + timedelta(days=local_number % 730)).isoformat(),
                      registered_count=registered, attendance_count=1 + (local_number // 11) % registered)
    elif profile == "timeline":
        start = date(2023,1,1) + timedelta(days=local_number % 1095)
        values.update(start_date=start.isoformat(), end_date=(start + timedelta(days=1+local_number % 30)).isoformat())
    elif profile == "coverage":
        requested = sorted({TOPICS[(shared_number+i) % len(TOPICS)] for i in range(4)})
        covered = sorted({requested[(local_number+i) % len(requested)] for i in range(2)})
        values.update(review_status=DOMAINS["review_status"][local_number % 3],
                      requested_topics=requested, covered_topics=covered)
    values.update({k: deepcopy(source_values[k]) for k,kind in NATIVE_TYPES.items()
                   if k in source_values and source_values[k] is not None and value_type(source_values[k],kind)})
    return values


def reference_record(parent, child):
    p = PROFILES[child["profile"]]
    source = parent["source_fact_ref"].split(":")[0]
    f, ref = p["reference"]
    operand, op, joint, _ = p["joint"]
    # Cross-source semantic comparisons require actual observations at both
    # ends; never fill a missing native field by copying an upstream report.
    common = [p["shared"]] + sorted(k for k in NATIVE_TYPES
        if k in parent["values"] and k in child["values"] and parent["values"][k] == child["values"][k])
    return {"parent_source": source, "parent_fact_ref": parent["source_fact_ref"],
            "shared_fields": common, ref: deepcopy(parent["values"][f]),
            joint: derive(parent["values"][operand], op, child["values"][operand])}


def public_contract(profiles):
    return {name: PROFILES[name] for name in sorted(set(profiles))}


def valid_record(record, ref_check):
    if not isinstance(record, dict) or set(record) != {"subject_field","subject","source_fact_ref","profile","values","reference_relations"}:
        return False
    if (record["profile"] not in PROFILES or not is_subject_field(record["subject_field"])
            or not valid_subject(record["subject"])
            or not ref_check(record["source_fact_ref"]) or not isinstance(record["values"],dict)
            or not isinstance(record["reference_relations"],list)):
        return False
    p = PROFILES[record["profile"]]
    types = field_types(record)
    if set(types) != set(record["values"]) or any(not value_type(record["values"][f],k) for f,k in types.items()):
        return False
    f, ref = p["reference"]
    _,_,joint,jtype = p["joint"]
    seen = set()
    for rel in record["reference_relations"]:
        if (not isinstance(rel,dict) or set(rel) != {"parent_source","parent_fact_ref","shared_fields",ref,joint}
                or not ref_check(rel["parent_fact_ref"]) or rel["parent_source"] != rel["parent_fact_ref"].split(":")[0]
                or rel["parent_source"] == record["source_fact_ref"].split(":")[0]
                or rel["parent_fact_ref"] in seen or not isinstance(rel["shared_fields"],list)
                or not rel["shared_fields"] or rel["shared_fields"][0] != p["shared"]
                or any(k not in types or (k != p["shared"] and k not in NATIVE_TYPES) for k in rel["shared_fields"])
                or len(set(rel["shared_fields"])) != len(rel["shared_fields"])
                or not value_type(rel[ref],types[f]) or not value_type(rel[joint],jtype)):
            return False
        seen.add(rel["parent_fact_ref"])
    return True


ALIASES = {
    "event_year": ("year", "date", "when", "annual", "since", "after", "before"),
    "event_status": ("status", "completed", "scheduled", "recorded", "eligib"),
    "event_name": ("name", "title", "called"),
    "project_name": ("name", "title", "called"),
}


def field_used_by_goal(scene, fields):
    """Conservative semantic liveness veto, not a whitelist of benign fields.

    Inspect all exact program/contract field references (including nested
    lists) and explicit question terminology. Missing contracts abstain.
    The source schema itself is not a use of a field.
    """
    question = scene.get("question", "")
    if not question:
        return True
    def mentions(value):
        if isinstance(value,str):
            return value in fields
        if isinstance(value,list) or isinstance(value,tuple):
            return any(mentions(x) for x in value)
        if isinstance(value,dict):
            return any(k in fields or mentions(v) for k,v in value.items())
        return False
    for field in fields:
        terms = (field, field.replace("_"," "), *ALIASES.get(field,()))
        if any(re.search(r"(?<!\w)"+re.escape(term)+r"(?!\w)",question,re.I) for term in terms):
            return True
    tasks = scene.get("macro_graph",{}).get("tasks")
    if not tasks:
        return True
    for t in tasks:
        if not {"outputs","input_schema","operator_chain"} <= set(t):
            return True
        if any(mentions(t[k]) for k in ("outputs","input_schema","operator_chain")):
            return True
    return mentions(scene.get("gold_program",{}))
