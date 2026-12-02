"""Offline cross-goal contrast selection over already validated public witnesses.

No label is inferred here. An opposite partition is supplied by independent
decision-impact replay; matching only influences sampling. Exact and weaker
semantic matches are deliberately reported separately.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import re
from pathlib import Path

SCHEMA = "maestro.goal_contrast_catalog"
CATALOG = "private/contrast_catalog.json"
PARTITIONS = {"goal_preserving", "goal_disrupting"}
LEVELS = ("strong", "attribute", "semantic")
# Explicit, deliberately coarse semantic families, not aliases or evidence
# of the same factual claim. No generic string/integer type matching.
SEMANTIC_FAMILIES = {
    "event_name": "entity_name", "project_name": "entity_name",
    "event_status": "lifecycle_status", "review_status": "lifecycle_status",
    "registration_date": "temporal_anchor", "start_date": "temporal_anchor",
    "registered_count": "attendance_quantity", "attendance_count": "attendance_quantity",
}
FIELD = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")


def descriptors(issues, conflicts, realized, perturbation):
    """Only explicit affected fields from public witness structures.

    Do not guess an anomaly from a selected repair task's requested fields.
    Multi-field changes retain their actual field set as one signature.
    """
    result = set()
    scenario = realized.get("scenario_id")
    operation = perturbation.get("operation")
    if scenario not in {"I1", "I2", "I3", "II1", "II2", "II3"} or not operation:
        return []
    def add(fields, kind, scope, relation):
        fields = tuple(sorted({f for f in fields if isinstance(f, str) and FIELD.fullmatch(f)}))
        if fields:
            result.add((fields, scenario, operation, kind or "unknown",
                        scope or "unknown", relation or "unknown", perturbation.get("surface") or "unknown"))
    for issue in issues:
        if issue.get("issue_type") != scenario:
            continue
        proof = issue.get("goal_impact") or {}
        context = issue.get("contextual_issue") or {}
        fields = []
        if context:
            # The disturbed field, not every operand of the relation.
            fields.append(context.get("field"))
        else:
            fields.extend(proof.get("missing_fields", []))
            # Parse exact public-inspector templates, not assigned targets.
            text = issue.get("evidence") or ""
            if issue.get("kind") == "intra_report_conflict":
                for pattern in (
                    r"^The returned Result and Summary explicitly disagree about ([a-z0-9 ]+) for ",
                    r"^The returned Result contains conflicting values for ([a-z0-9 ]+) of ",
                ):
                    m = re.match(pattern, text)
                    if m:
                        fields.append(m[1].replace(" ", "_"))
            if issue.get("kind") == "done_but_incomplete":
                m = re.fullmatch(r"The report is marked done but the delivered result lacks usable evidence for required outputs: ([a-z0-9 ,]+)\. The unfinished extraction needs follow-up\.", text)
                if m:
                    fields.extend(f.strip().replace(" ", "_") for f in m[1].split(","))
            fields.extend([issue.get("changed_field"), issue.get("field"),
                           proof.get("changed_field"), proof.get("disputed_field"),
                           (proof.get("claim") or {}).get("attribute")])
            returned, expected = issue.get("reported_values"), issue.get("relation_implied_values")
            if (isinstance(returned, list) and isinstance(expected, list)
                    and len(returned) == len(expected) == 1
                    and isinstance(returned[0], dict) and isinstance(expected[0], dict)
                    and set(returned[0]) == set(expected[0])):
                fields.extend(f for f in returned[0]
                              if (type(returned[0][f]), returned[0][f]) != (type(expected[0][f]), expected[0][f]))
        add(fields, issue.get("kind"), issue.get("report_scope") or realized.get("witness_scope"),
            issue.get("joint_relation") or proof.get("relation") or
            ("contextual_" + context["issue_type"] if context else realized.get("comparison_type")))
    for event in conflicts:
        claim = event.get("claim") or {}
        if scenario in {"II1", "II2"}:
            add([claim.get("attribute")], event.get("kind"), "inter_report", event.get("comparison_kind"))
    return [{"fields": list(fields), "scenario": s, "operation": op, "kind": kind,
             "scope": scope, "relation": relation, "surface": surface}
            for fields, s, op, kind, scope, relation, surface in sorted(result)]


def entry(row):
    return {"case_id": row["contrast_case_id"], "scene_id": row["question_id"],
            "goal_id": row["contrast_goal_id"], "partition": row["goal_partition"],
            "descriptors": row.get("contrast_descriptors", [])}


def make_catalog(rows, *, input_sha256, partition, stage):
    if partition not in PARTITIONS or stage not in {"eligible", "accepted"}:
        raise ValueError("invalid_contrast_catalog_kind")
    entries = sorted((entry(r) for r in rows if r["goal_partition"] == partition),
                     key=lambda e: e["case_id"])
    if len({e["case_id"] for e in entries}) != len(entries):
        raise ValueError("duplicate_contrast_case")
    return {"schema": SCHEMA, "private_only": True, "canonical_input_sha256": list(input_sha256),
            "partition": partition, "stage": stage, "entries": entries}


def load_catalog(path, *, input_sha256, partition):
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    if (data.get("schema") != SCHEMA or data.get("private_only") is not True
            or data.get("canonical_input_sha256") != list(input_sha256)
            or partition not in PARTITIONS or data.get("partition") not in PARTITIONS - {partition}
            or data.get("stage") not in {"eligible", "accepted"} or not isinstance(data.get("entries"), list)):
        raise ValueError("contrast_reference_not_opposite_partition_of_same_canonical_bank")
    seen = set()
    for e in data["entries"]:
        if (e.get("partition") != data["partition"]
                or not all(isinstance(e.get(k), str) and e[k] for k in ("case_id", "scene_id", "goal_id"))
                or e["case_id"] in seen or not isinstance(e.get("descriptors"), list)):
            raise ValueError("invalid_contrast_reference_entry")
        seen.add(e["case_id"])
        for d in e["descriptors"]:
            if (set(d) != {"fields", "scenario", "operation", "kind", "scope", "relation", "surface"}
                    or not isinstance(d["fields"], list) or not d["fields"]
                    or any(not isinstance(f, str) or not FIELD.fullmatch(f) for f in d["fields"])
                    or d["fields"] != sorted(set(d["fields"]))
                    or any(not isinstance(d[k], str) or not d[k] for k in set(d)-{"fields"})):
                raise ValueError("invalid_contrast_reference_descriptor")
    return data, sha256(raw).hexdigest()


def keys(d):
    fields = tuple(d["fields"])
    common = (d["scenario"], d["operation"])
    yield 0, (fields, *common, d["kind"], d["scope"], d["relation"], d["surface"])
    yield 1, (fields, *common)
    if len(fields) == 1 and fields[0] in SEMANTIC_FAMILIES:
        yield 2, (SEMANTIC_FAMILIES[fields[0]], *common, d["scope"], d["relation"])


class ContrastIndex:
    def __init__(self, catalog=None):
        self.entries = (catalog or {}).get("entries", [])
        self.index = defaultdict(list)
        for e in self.entries:
            for d in e["descriptors"]:
                for key in keys(d):
                    self.index[key].append((e, d))
        for entries in self.index.values():
            entries.sort(key=lambda pair: pair[0]["case_id"])

    def match(self, e, *, used=None, only_level=None):
        # One witness must establish all parts of a match. Different scene
        # and distinct question digest prevent within-scene pseudo-pairs.
        used = used if used is not None else set()
        for level in range(3) if only_level is None else (only_level,):
            for d in e["descriptors"]:
                for k in keys(d):
                    if k[0] != level:
                        continue
                    for other, rd in self.index.get(k, ()):
                        if (other["case_id"] in used or other["scene_id"] == e["scene_id"]
                                or other["goal_id"] == e["goal_id"] or other["partition"] == e["partition"]
                                or (level == 2 and rd["fields"] == d["fields"])):
                            continue
                        return level, other, d, rd
        return None

    def priority(self, row):
        result = self.match(entry(row))
        return result[0] if result else 3

    def pair(self, rows):
        """Deterministic one-to-one greedy audit; not maximum matching."""
        candidates = sorted((entry(r) for r in rows), key=lambda r: r["case_id"])
        paired, used, pairs = set(), set(), []
        for level, name in enumerate(LEVELS):
            for e in candidates:
                if e["case_id"] in paired:
                    continue
                result = self.match(e, used=used, only_level=level)
                if not result:
                    continue
                _, peer, d, rd = result
                paired.add(e["case_id"]); used.add(peer["case_id"])
                pairs.append({"level": name, "case_id": e["case_id"], "scene_id": e["scene_id"],
                              "reference_case_id": peer["case_id"], "reference_scene_id": peer["scene_id"],
                              "fields": d["fields"], "reference_fields": rd["fields"],
                              "scenario": d["scenario"], "operation": d["operation"]})
        return {"algorithm": "strong_first_deterministic_one_to_one_greedy",
                "rows": len(candidates), "reference_rows": len(self.entries),
                "rows_with_explicit_fields": sum(bool(e["descriptors"]) for e in candidates),
                "reference_rows_with_explicit_fields": sum(bool(e["descriptors"]) for e in self.entries),
                "pairs": len(pairs), "by_level": dict(sorted(Counter(p["level"] for p in pairs).items())),
                "same_field_pairs": sum(p["level"] != "semantic" for p in pairs),
                "unmatched_rows": len(candidates)-len(pairs),
                "unmatched_reference_rows": len(self.entries)-len(pairs)}, pairs
