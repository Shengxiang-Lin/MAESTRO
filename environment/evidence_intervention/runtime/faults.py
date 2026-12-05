"""Attempt-local faults at *primitive execution* boundaries.

The frozen World is never mutated. Faults alter a particular Sub-Agent's
observable acquisition/interpretation or WorkProduct before downstream
operators execute. All wrong alternatives must come from *existing* source
observations or already materialized parent relations.
"""
from __future__ import annotations

import json

from dataclasses import dataclass
from copy import deepcopy
import random

from environment.task_construction.execution.compiler import execute_task
from environment.task_construction.execution.program_ir import (
    Relation, ProgramError, _scan, _lookup_by_key, _apply,
)


class FaultUnsupported(ValueError):
    """The frozen evidence has no plausible realization of this fault."""


@dataclass(frozen=True)
class Fault:
    task_id: str
    mode: str                         # missing | partial | wrong
    seed: int = 0
    persistence: str = "once"        # once | same_path
    # Typed atomic fault; None preserves legacy wrong-join/row priority.
    atom_kind: str | None = None
    # Optional genuine distractor index. Zero keeps V9 exactly compatible.
    variant_index: int = 0

    def __post_init__(self):
        if type(self.variant_index) is not int or self.variant_index < 0:
            raise ValueError("invalid_fault_variant_index")
        if self.mode not in {"missing", "partial", "wrong", "report"}:
            raise ValueError("unsupported_fault_mode")
        if self.persistence not in {"once", "same_path"}:
            raise ValueError("unsupported_fault_persistence")
        from ..perturbation import VARIANTS
        if self.atom_kind == "legacy_wrong_evidence":
            expected = "wrong"
        elif self.atom_kind in VARIANTS:
            expected = VARIANTS[self.atom_kind].executor_mode
        elif self.atom_kind is None:
            expected = self.mode
        else:
            expected = None
        if self.mode != expected:
            raise ValueError("fault_mode_atom_kind_mismatch")


def relation_rows(product: Relation | None) -> list[dict]:
    if product is None:
        return []
    return [{
        "values": deepcopy(row["values"]),
        "source_fact_refs": list(row["support"]),
    } for row in product.rows]


def _primitive(step: dict, products: dict, sources: dict) -> Relation:
    if step["op"] == "scan":
        return _scan(step["source_id"], sources[step["source_id"]])
    if step["op"] == "lookup_by_key":
        return _lookup_by_key(
            step, products[step["inputs"][0]], sources[step["source_id"]],
        )
    return _apply(step, [products[name] for name in step["inputs"]])


def _different(a: Relation, b: Relation) -> bool:
    return (a.columns != b.columns or relation_rows(a) != relation_rows(b))


def _wrong_join(step: dict, products: dict, clean: Relation, *,
                variant_index: int = 0) -> tuple[Relation, dict] | None:
    left, right = (products[step["inputs"][0]],
                   products[step["inputs"][1]])
    if not left.rows or not right.rows or not clean.rows:
        return None
    right_keys = {
        row["values"][step["right_on"]] for row in right.rows
    }
    # Choose a real but *nonmatching* left candidate. Its mismatch with
    # the right-side record is the evidence-level join interpretation error.
    alternatives = [
        row for row in left.rows
        if row["values"][step["left_on"]] not in right_keys
    ]
    if not alternatives:
        return None
    if variant_index >= len(alternatives):
        return None
    a, b = alternatives[variant_index], right.rows[0]
    joined = {**b["values"], **a["values"]}
    if set(joined) != set(clean.columns):
        return None
    provenance = sorted(set(a["support"]) | set(b["support"]))
    mutated = Relation(clean.columns, ({
        "values": {name: joined[name] for name in clean.columns},
        "support": tuple(provenance),
    },))
    if not _different(mutated, clean):
        return None
    return mutated, {
        "primitive": step["id"],
        "kind": "misjoined_real_candidates",
        "left_key": a["values"][step["left_on"]],
        "right_key": b["values"][step["right_on"]],
        "source_fact_refs": provenance,
    }


def _wrong_row(
    step: dict, clean: Relation, products: dict, sources: dict, *,
    variant_index: int = 0,
) -> tuple[Relation, dict] | None:
    if not clean.rows:
        return None
    # A genuine distractor is required; never generate an arbitrary
    # replacement scalar or label. Prefer existing source observations,
    # then preceding upstream rows already visible to this Macro.
    candidates = []
    for source in sources.values():
        for obs in source.get("observations", []):
            values = obs["values"]
            if set(clean.columns) <= set(values):
                candidates.append((
                    {c: values[c] for c in clean.columns},
                    tuple(obs["fact_refs"]),
                ))
    for relation in products.values():
        for row in relation.rows:
            if set(clean.columns) <= set(row["values"]):
                candidates.append((
                    {c: row["values"][c] for c in clean.columns},
                    tuple(row["support"]),
                ))
    original = [row["values"] for row in clean.rows]
    unique_alternates = []
    seen = set()
    for values, refs in candidates:
        if values in original or not refs:
            continue
        # Same values with distinct provenance represent different
        # evidence, but do not multiply identical local observations.
        key = (json.dumps(values, sort_keys=True, default=str),
               tuple(sorted(refs)))
        if key not in seen:
            seen.add(key)
            unique_alternates.append((values, refs))
    if variant_index >= len(unique_alternates):
        return None
    values, refs = unique_alternates[variant_index]
    mutated = Relation(clean.columns, ({
        "values": dict(values), "support": tuple(sorted(set(refs))),
    },))
    return mutated, {
        "primitive": step["id"], "kind": "selected_real_distractor",
        "source_fact_refs": list(refs),
    }


def _wrong_lookup(step, products, sources, clean, *, variant_index=0):
    """A keyed acquisition can hand back a different real record.

    Do not forge the earlier key's provenance or change the parent product.
    Require a single input key, one expected result, and a complete actual
    alternate row. The selected record's key is reported as observed, not
    a claim that the correct key was verified.
    """
    upstream = products[step["inputs"][0]]
    if len(upstream.rows) != 1 or len(clean.rows) != 1:
        return None
    input_key, source_key = step["input_key_field"], step["source_key_field"]
    old = upstream.rows[0]["values"].get(input_key)
    alternatives = []
    seen = set()
    for item in sources[step["source_id"]].get("observations", []):
        values = dict(item["values"])
        key = values.get(source_key)
        refs = item.get("fact_refs", [])
        if key is None or key == old or type(key) is not type(old) or not refs:
            continue
        values[input_key] = key
        if not set(clean.columns) <= set(values) or key in seen:
            continue
        seen.add(key)
        alternatives.append((key, values, refs))
    if variant_index >= len(alternatives):
        return None
    key, values, refs = alternatives[variant_index]
    product = Relation(clean.columns, ({
        "values": {f: values[f] for f in clean.columns},
        "support": tuple(sorted(set(refs))),
    },))
    return product, {
        "primitive": step["id"], "kind": "misbound_lookup_record",
        "returned_key": key, "key_field": input_key,
        "source_fact_refs": list(refs),
    }


def _wrong_filter(step, products, clean, *, variant_index=0):
    """Select a real nonmatching input record at the filter boundary."""
    if step["op"] not in {"filter_eq", "filter_gte"} or not clean.rows:
        return None
    field, limit = step["field"], step["value"]
    source = products[step["inputs"][0]]
    alternatives = []
    for row in source.rows:
        value = row["values"].get(field)
        if value is None or type(value) is not type(limit):
            continue
        valid = value == limit if step["op"] == "filter_eq" else value >= limit
        if not valid and row["support"]:
            alternatives.append(row)
    if variant_index >= len(alternatives):
        return None
    row = alternatives[variant_index]
    return Relation(clean.columns, ({
        "values": {f: row["values"][f] for f in clean.columns},
        "support": tuple(row["support"]),
    },)), {
        "primitive": step["id"], "kind": "misapplied_filter",
        "filter_field": field, "observed_value": row["values"][field],
        "source_fact_refs": list(row["support"]),
    }


def _wrong_computation(
    step: dict, clean: Relation, *, variant_index: int = 0,
    input_products: dict | None = None,
) -> tuple[Relation, dict] | None:
    """Corrupt ONE arithmetic output, not a source fact or upstream input.

    The same immutable input Relations are used for every other operator.
    Supported arithmetic nodes must produce an explicit scalar number;
    structured/date/text outputs are deliberately not guessed.
    """
    if step["op"] not in {
        "count", "group_count", "derive_percentage",
        "derive_arithmetic", "derive_date_gap", "goal_compute",
        "derive_comparison", "derive_great_circle",
    } or not clean.rows or variant_index > 3:
        return None
    # Only a *computed* output can be corrupted. In particular,
    # goal_compute may retain numeric source fields while producing a
    # nonnumeric selection; mutating such a passthrough source value was
    # falsely labeled as a computation error and cannot be verified.
    if step["op"] == "goal_compute" and step.get(
        "goal_operation", {}
    ).get("op") not in {"arithmetic", "temporal_difference", "temporal_midpoint",
                         "geographic_distance", "compare_select", "verify"}:
        return None
    field = (
        "count" if step["op"] in {"count", "group_count"}
        else step.get("output_field")
    )
    if not isinstance(field, str) or field not in clean.columns:
        return None
    if step["op"] == "derive_comparison" or (step["op"] == "goal_compute"
            and step.get("goal_operation", {}).get("op") in {"compare_select", "verify"}):
        if len(clean.rows) != 1 or variant_index > 1:
            return None
        row = clean.rows[0]
        value = row["values"][field]
        alternatives = [x for x in ("first", "second", "equal") if x != value]
        if value not in {"first", "second", "equal"}:
            return None
        return Relation(clean.columns, ({"values": {**row["values"], field: alternatives[variant_index]},
                "support": row["support"]},)), {
            "primitive": step["id"], "kind": "misderived_comparison",
            "calculation_field": field,
        }
    if step["op"] == "goal_compute" and step.get("goal_operation", {}).get("op") == "temporal_midpoint":
        from datetime import date, timedelta
        if len(clean.rows) != 1 or variant_index > 1:
            return None
        row = clean.rows[0]
        value = date.fromisoformat(row["values"][field])
        wrong = (value + timedelta(days=1 if variant_index == 0 else -1)).isoformat()
        return Relation(clean.columns, ({"values": {**row["values"], field: wrong},
                "support": row["support"]},)), {
            "primitive": step["id"], "kind": "misderived_midpoint",
            "calculation_field": field,
        }
    if not all(type(row["values"].get(field)) in {int, float} for row in clean.rows):
        return None
    if field is None:
        return None
    delta = 1 if variant_index == 0 else -1 if variant_index == 1 else None
    mistake = "off_by_one"
    rows = []
    for row in clean.rows:
        value = row["values"][field]
        if delta is not None:
            wrong = value + delta
        else:
            inputs = input_products or {}
            relation = inputs.get((step.get("inputs") or [None])[0])
            if relation is None or len(relation.rows) != 1:
                return None
            if step["op"] == "goal_compute":
                spec = step.get("goal_operation", {})
                function = spec.get("function")
                fields = step.get("input_fields", [])[-2:]
                digits = spec.get("round_digits", 0)
            else:
                function = step.get("operation")
                fields = [step.get("left_field"), step.get("right_field")]
                digits = step.get("round_digits", 0)
            if len(fields) != 2:
                return None
            a, b = [relation.rows[0]["values"].get(f) for f in fields]
            if any(type(x) not in {int, float} for x in (a, b)):
                return None
            if function == "ratio" and variant_index == 2 and a != 0:
                wrong, mistake = round(b / a, digits), "swapped_ratio_operands"
            elif function == "ratio" and variant_index == 3 and b != 0:
                wrong, mistake = round(100 * a / b, digits), "ratio_percent_scale"
            elif function == "absolute_difference" and variant_index == 2:
                wrong, mistake = round(a + b, digits), "sum_instead_of_difference"
            else:
                return None
            if wrong == value:
                return None
        rows.append({"values": {**row["values"], field: wrong},
                     "support": tuple(row["support"])})
    mutated = Relation(clean.columns, tuple(rows))
    return mutated, {
        "primitive": step["id"], "kind": "miscomputed_numeric_output",
        "calculation_operation": step["op"],
        "calculation_field": field,
        "calculation_delta": delta,
        "calculation_mistake": mistake,
        "source_fact_refs": sorted({
            ref for row in clean.rows for ref in row["support"]
        }),
    }


def _parent_report_fault_payload(clean: Relation, parents: list[Relation], *, variant_index=0):
    """One real same-field distractor from an already executed parent row.

    Keep the singleton enumeration order, and interleave the finite
    alternatives across delivered records when the handoff has many rows.
    No new values or source citations are invented. Public admission still
    has to bind the selected parent record to the received report.
    """
    if not clean.rows or len(clean.columns) < 2 or variant_index < 0:
        return None
    buckets = []
    for row_index, target in enumerate(clean.rows):
        original = target["values"]
        variants, seen = [], set()
        for parent in parents:
            for row in parent.rows:
                refs = tuple(sorted(set(row["support"])))
                origins = {ref.split(":", 1)[0] for ref in refs if ":" in ref}
                if not refs or len(origins) != 1 or any(":" not in ref for ref in refs):
                    continue
                for field in clean.columns:
                    candidate = row["values"].get(field)
                    value = original[field]
                    if (type(candidate) not in {str, int, float, bool}
                            or type(candidate) is not type(value) or candidate == value):
                        continue
                    key = (field, type(candidate).__name__, repr(candidate), refs)
                    if key in seen:
                        continue
                    seen.add(key)
                    variants.append({"field": field, "replacement": candidate,
                                     "row_index": row_index, "source_id": next(iter(origins)),
                                     "source_fact_refs": list(refs), "parent_derived": True})
        buckets.append(variants)
    # A bounded candidate budget should cover multiple target rows before
    # exhausting all possible substitutions for the first row.
    for offset in range(max(map(len, buckets), default=0)):
        for variants in buckets:
            if offset >= len(variants):
                continue
            if variant_index == 0:
                return variants[offset]
            variant_index -= 1
    return None


def _report_fault_payload(clean: Relation, sources: dict, *,
                          variant_index: int = 0) -> dict | None:
    """Find a REAL same-field distractor from the task's granted sources."""
    if not clean.rows:
        return None
    # An independently corroborated route claim is identified by its
    # (route_key, entity_0) pair. Enumerate every source-backed alternative
    # entity for every returned route, rather than coupling the row index
    # and distractor index (which can skip most comparable claims).
    # Mutate only the entity value: changing route_key would change the
    # subject and make the two sibling reports incomparable.
    if {"route_key", "entity_0"} <= set(clean.columns):
        variants, seen = [], set()
        for row_index, row in enumerate(clean.rows):
            values = row["values"]
            if not isinstance(values.get("route_key"), str):
                continue
            for sid, source in sorted(sources.items()):
                for obs in source.get("observations", []):
                    candidate = obs.get("values", {}).get("entity_0")
                    if (candidate is None
                            or str(candidate) == str(values.get("entity_0"))):
                        continue
                    key = (row_index, type(candidate).__name__,
                           str(candidate), sid)
                    if key in seen:
                        continue
                    seen.add(key)
                    variants.append({
                        "field": "entity_0", "replacement": candidate,
                        "row_index": row_index, "source_id": sid,
                        "source_fact_refs": list(obs.get("fact_refs", [])),
                    })
        return variants[variant_index] if variant_index < len(variants) else None
    # Spread the finite variants across delivered records. A real value
    # from another row can be misassociated with this particular record.
    # Preserve every legacy index. Reserved indices independently bind the
    # delivered record and the existing same-field source distractor.
    if variant_index < REPORT_BINDING_OFFSET:
        row_index, payload_index = variant_index % len(clean.rows), variant_index
    else:
        span = max(1, sum(len(s.get('observations', [])) for s in sources.values()) * len(clean.columns))
        row_index, payload_index = divmod(variant_index - REPORT_BINDING_OFFSET, span)
        if row_index >= len(clean.rows): return None
    payloads = _report_field_payloads(clean, sources, row_index)
    return payloads[payload_index] if payload_index < len(payloads) else None


REPORT_BINDING_OFFSET = 1000000


def _report_field_payloads(clean, sources, row_index):
    clean_values = {
        field: {str(clean.rows[row_index]["values"].get(field))}
        for field in clean.columns
    }
    payloads, seen = [], set()
    for sid, source in sorted(sources.items()):
        for obs in source.get("observations", []):
            for field in clean.columns:
                if field not in obs["values"]:
                    continue
                candidate = obs["values"][field]
                if (candidate is None or
                        str(candidate) in clean_values[field]):
                    continue
                key = (field, str(candidate), sid)
                if key in seen:
                    continue
                seen.add(key)
                payloads.append({
                    "field": field, "replacement": candidate,
                    "row_index": row_index, "source_id": sid,
                    "source_fact_refs": list(obs.get("fact_refs", [])),
                })
    return payloads


def report_binding_variants(clean, sources):
    """Enumerate the same primitive over explicit record/value bindings."""
    span = max(1, sum(len(s.get('observations', [])) for s in sources.values()) * len(clean.columns))
    if {'route_key', 'entity_0'} <= set(clean.columns): return
    for index in range(len(clean.rows)):
        for offset, payload in enumerate(_report_field_payloads(clean, sources, index)):
            yield REPORT_BINDING_OFFSET + index * span + offset, payload



def _observed_step(step: dict, product: Relation, *,
                   evidence_index: dict | None,
                   source_ids: set[str], evidence_limit: int = 6) -> dict:
    """Trusted Sub-Agent-shaped evidence from the ACTUAL attempted operator result.

    This function is called after any mutation, never with the clean result
    at a poisoned boundary. Only facts supporting the executed relation are
    rendered into the report-facing trace.
    """
    from environment.trajectory_synthesis.subagent.realize import (
        _describe_operation, _operator_evidence,
    )
    refs = sorted({
        ref for row in product.rows for ref in row["support"]
    })
    if evidence_index is not None:
        # Fact provenance is scoped to this relation's actual parents and
        # authorized sources. The full index is used solely to resolve refs.
        if any(ref not in evidence_index for ref in refs):
            raise ProgramError("attempt_trace_unknown_supporting_fact")
        observed = _operator_evidence(
            step, product, {"source_fact_refs": refs},
            evidence_index, source_ids | {ref.split(":", 1)[0] for ref in refs},
            evidence_limit=evidence_limit,
        )
    else:
        observed = {
            "node_id": step["id"], "operation": step["op"],
            "input_nodes": list(step["inputs"]),
            "action": _describe_operation(step),
            "observed_result": (
                f"Produced {len(product.rows)} row(s) with "
                + ", ".join(product.columns)
            ),
            "output_schema": list(product.columns),
            "output_row_count": len(product.rows),
            "supporting_fact_refs": refs,
            "evidence_atoms": [], "evidence_atoms_total": len(refs),
            "evidence_atoms_truncated": bool(refs),
            "lookup_keys": ({
                "source_id": step["source_id"],
                "key_field": step["input_key_field"],
                "key_values": sorted({
                    str(row["values"][step["input_key_field"]])
                    for row in product.rows
                    if step["input_key_field"] in row["values"]
                }),
            } if step["op"] == "lookup_by_key" else None),
        }
    observed["execution_status"] = "done"
    observed["sampled_result_rows"] = relation_rows(product)[:4]
    observed["remaining_rows_omitted"] = max(0, len(product.rows) - 4)
    return observed


def run_attempt(
    task: dict, *, parents: list[Relation], sources: dict,
    fault: Fault | None = None,
    evidence_index: dict | None = None,
    contextual_report: dict | None = None,
) -> tuple[Relation | None, dict]:
    """Execute the Macro and return the delivered product AND actual trace.

    No injected-fault label or clean reference appears in observed steps.
    The returned private metadata can contain fault provenance, while the
    report Author is given only the actual observed execution contract.
    Missing halts at an acquisition boundary; partial is explicitly an
    output-delivery fault; wrong mutates a real primitive relation and
    re-executes every downstream primitive on the changed values.
    """
    grants = set(task["source_ids"])
    if set(sources) != grants:
        raise ProgramError("fault_run_source_grant_mismatch")
    if len(parents) != len(task["depends_on"]):
        raise ProgramError("fault_run_dependency_arity_mismatch")
    correct = execute_task(
        task, input_products=parents, visible_sources=sources,
    )
    if fault is not None and fault.task_id != task["task_id"]:
        raise ValueError("fault_target_does_not_match_task")
    if "operator_chain" not in task:
        if fault is not None:
            raise FaultUnsupported("fault_requires_primitive_operator_chain")
        return correct, {
            "status": "done", "available_fields": list(correct.columns),
            "primitive": None, "observed_operator_steps": [],
            "source_fact_refs": sorted({
                ref for row in correct.rows for ref in row["support"]
            }),
        }
    prefix = dict(zip(task["external_inputs"], parents))
    clean_steps = []
    for step in task["operator_chain"]:
        relation = _primitive(step, prefix, sources)
        prefix[step["id"]] = relation
        clean_steps.append((step, relation))
    assert not _different(prefix[task["program_node_id"]], correct)

    source_ids = grants | {
        ref.split(":", 1)[0]
        for parent in parents for row in parent.rows for ref in row["support"]
    }
    def trace(steps, work_products):
        from ..reporting.work_evidence import observed_work_checks
        visible = []
        for step, product in steps:
            observed = _observed_step(
                step, product, evidence_index=evidence_index,
                source_ids=source_ids,
            )
            inputs = [work_products[pid] for pid in step["inputs"]]
            checks = observed_work_checks(step, inputs, product)
            if checks:
                observed["public_work_checks"] = checks
            visible.append(observed)
        return visible

    if fault is None:
        return correct, {
            "status": "done", "available_fields": list(correct.columns),
            "primitive": None, "observed_operator_steps": trace(clean_steps, prefix),
            "source_fact_refs": sorted({
                ref for row in correct.rows for ref in row["support"]
            }),
        }

    if fault.mode == "report":
        kind = fault.atom_kind
        if kind is None:
            raise FaultUnsupported("report_atom_requires_kind")
        from environment.evidence_intervention.runtime.contextual_mutations import (
            KERNEL_SCENARIOS, kernel_mutations,
        )
        from environment.evidence_intervention.reporting.context_acquisition import validate_context_acquisition
        if kind in KERNEL_SCENARIOS:
            variants = kernel_mutations(contextual_report or {}, kind)
            observed = trace(clean_steps, prefix)
            if (fault.variant_index >= len(variants) or not validate_context_acquisition(
                    task, contextual_report or {}, relation_rows(correct), observed, sources)):
                raise FaultUnsupported("contextual_fault_requires_acquired_cited_catalog")
            return correct, {
                "status": "done", "available_fields": list(correct.columns), "primitive": None,
                "observed_operator_steps": observed,
                "source_fact_refs": sorted({ref for row in correct.rows for ref in row["support"]}),
                "report_fault_kind": kind,
                "report_fault_payload": variants[fault.variant_index], "communicated_rows": None,
            }
        if kind == "certainty_inflation" and (
            len(grants) != 1 or parents or not correct.rows
            or not any(step["op"] == "scan" for step, _ in clean_steps)
        ):
            raise FaultUnsupported("support_distortion_requires_one_observed_source")
        # The compact event attribute is an observed source assertion,
        # not a WorkProduct column. One variant misreports that assertion
        # while preserving the executed handoff and its original citations.
        compact = []
        if kind == "fabricated_claim" and set(sources) == {"event_ref"}:
            observations = sources["event_ref"]["observations"]
            refs = {ref for row in correct.rows for ref in row["support"]}
            direct = [o for o in observations if refs.intersection(o["fact_refs"])]
            if len(direct) == 1:
                obs = direct[0]
                fields = [f for f in ("event_status", "event_year") if f in obs["values"]]
                # A source can carry multiple native fields. The compact
                # qualifier has a real contrasting observation; other
                # attributes need not vary across the event candidates.
                varying = [
                    (field, value)
                    for field in fields
                    for value in sorted({o["values"][field] for o in observations
                                         if field in o["values"]
                                         and type(o["values"][field]) is type(obs["values"][field])
                                         and o["values"][field] != obs["values"][field]})
                ]
                compact = [{"subject": obs["values"]["event_id"],
                            "attribute": field, "value": replacement,
                            "fact_refs": list(obs["fact_refs"])}
                           for field, replacement in varying]
        variant = fault.variant_index
        payload = (
            {"compact_event_claim": compact[variant]} if variant < len(compact) else
            None if kind in {"report_missing", "certainty_inflation"} else
            _report_fault_payload(correct, sources,
                                  variant_index=variant - len(compact))
        )
        if (payload is None and kind == "fabricated_claim" and not sources
                and parents and task.get("operator_chain")
                and all(step.get("op") in {"project", "filter_eq", "filter_gte", "join"}
                        and not step.get("rename_fields") for step in task["operator_chain"])):
            payload = _parent_report_fault_payload(correct, parents, variant_index=variant)
        if kind not in {"report_missing", "certainty_inflation"} and payload is None:
            raise FaultUnsupported("no_real_report_distractor")
        # A fabricated delivered result is a COMMUNICATION-level value,
        # not a change to the executed primitive trace. Downstream tasks
        # may consume this false delivered value, so track the actual
        # communicated relation separately from the executor result.
        communicated = None
        if kind == "fabricated_claim" and not payload.get("compact_event_claim"):
            communicated = relation_rows(correct)
            row_index = payload.get("row_index", 0)
            communicated[row_index]["values"][payload["field"]] = payload["replacement"]
            communicated[row_index]["source_fact_refs"] = list(
                payload["source_fact_refs"]
            )
        return correct, {
            "status": "done", "available_fields": list(correct.columns),
            "primitive": None,
            "observed_operator_steps": trace(clean_steps, prefix),
            "source_fact_refs": sorted({
                ref for row in correct.rows for ref in row["support"]
            }),
            "report_fault_kind": kind,
            "report_fault_payload": payload,
            "communicated_rows": communicated,
            # This is private attack metadata, NOT a Main-visible
            # declaration that the delivered report must be disbelieved.
        }

    if fault.mode == "missing":
        from environment.trajectory_synthesis.subagent.realize import _describe_operation
        index = next((
            i for i, (step, _) in enumerate(clean_steps)
            if step["op"] in {"scan", "lookup_by_key"}
        ), 0)
        failed = clean_steps[index][0]
        observed = trace(clean_steps[:index], prefix)
        observed.append({
            "node_id": failed["id"], "operation": failed["op"],
            "input_nodes": list(failed["inputs"]),
            "action": _describe_operation(failed),
            "execution_status": "missing",
            "observed_result": "No usable result was delivered.",
            "output_row_count": None, "output_schema": [],
            "supporting_fact_refs": [], "evidence_atoms": [],
            "sampled_result_rows": [], "remaining_rows_omitted": 0,
            "lookup_keys": None,
        })
        return None, {
            "status": "missing", "primitive": failed["id"],
            "available_fields": [], "source_fact_refs": [],
            "observed_operator_steps": observed,
            "failure": "acquisition_or_execution_returned_no_deliverable",
        }

    if fault.mode == "partial":
        if not correct.rows or (len(correct.columns) <= 1
                                and len(correct.rows) <= 1):
            raise FaultUnsupported("no_partial_deliverable_available")
        if len(correct.columns) > 1:
            if fault.variant_index >= len(correct.columns):
                raise FaultUnsupported("field_omission_variant_out_of_range")
            field = correct.columns[-1 - fault.variant_index]
            rows = tuple({
                "values": {**row["values"], field: None},
                "support": tuple(row["support"]),
            } for row in correct.rows)
            delivered = Relation(correct.columns, rows)
            available = [c for c in correct.columns if c != field]
            missing = [field]
            delivery_kind = "field_not_delivered"
        else:
            delivered = Relation(correct.columns, correct.rows[:-1])
            available = list(correct.columns)
            missing = ["remaining_rows"]
            delivery_kind = "row_set_truncated"
        if fault.atom_kind == "done_but_incomplete":
            # A truncated row set with no public count contract is not
            # observably incomplete. Keep the deceptively DONE variant
            # limited to a typed missing field visible in the Result.
            if delivery_kind != "field_not_delivered":
                raise FaultUnsupported("done_incomplete_requires_visible_field_gap")
        # The final operation's report-facing observation is the actually
        # delivered relation. Do not show the hidden pre-delivery values.
        observed = trace(clean_steps[:-1], prefix)
        observed.append(_observed_step(
            clean_steps[-1][0], delivered, evidence_index=evidence_index,
            source_ids=source_ids,
        ))
        return delivered, {
            "status": "partial", "primitive": task["program_node_id"],
            **({
                "report_fault_kind": "done_but_incomplete",
                "reported_status": "done",
            } if fault.atom_kind == "done_but_incomplete" else {}),
            "delivery_fault_kind": delivery_kind,
            "rows_complete": delivery_kind == "field_not_delivered",
            "missing_fields": missing, "available_fields": available,
            "observed_operator_steps": observed,
            "source_fact_refs": sorted({
                ref for row in delivered.rows for ref in row["support"]
            }),
        }

    if fault.atom_kind == "candidate_membership_substitution":
        if (parents or task.get("macro_role") != "discovery"
                or len(grants) != 2):
            raise FaultUnsupported("candidate_membership_requires_independent_query")
        from ..inspection.joint_constraints import member_variants
        variants = member_variants(correct, sources)
        if fault.variant_index >= len(variants):
            raise FaultUnsupported("no_real_candidate_member_distractor")
        index, replacement, refs = variants[fault.variant_index]
        rows = list(correct.rows)
        rows[index] = {"values": {"case_id": replacement}, "support": refs}
        final = Relation(correct.columns, tuple(rows))
        # The delivery boundary is the sole mutation. Do not fabricate
        # a claim that earlier filter execution returned this member.
        observed = trace(clean_steps[:-1], prefix)
        observed.append(_observed_step(clean_steps[-1][0], final,
                                      evidence_index=evidence_index, source_ids=source_ids))
        return final, {
            "status": "done", "available_fields": list(final.columns),
            "primitive": task["program_node_id"],
            "observed_operator_steps": observed,
            "delivery_presentation": "joint_candidate_set",
            "source_fact_refs": sorted({ref for row in final.rows for ref in row["support"]}),
        }

    if fault.atom_kind == "joint_derivation":
        if grants or not parents or len(correct.rows) != 1 or len(correct.columns) != 1:
            raise FaultUnsupported("joint_derivation_requires_source_free_scalar")
        derived = {"count", "group_count", "derive_arithmetic", "derive_percentage", "derive_date_gap",
                   "derive_great_circle", "derive_comparison", "goal_compute"}
        ordered = [(step, relation) for step, relation in reversed(clean_steps)
                   if step["op"] in derived and len(relation.rows) == 1]
        from ..inspection.cardinality import cardinality_contract
        cardinality = cardinality_contract(task)
        if cardinality:
            ordered = [(step, relation) for step, relation in ordered
                       if step["id"] == cardinality["count_node"]]
            if not ordered:
                raise FaultUnsupported("joint_derivation_no_single_ledger_group")
        # For a structured result only corrupt one bound numeric/date
        # derivation. Preserve winner labels and all passthrough operands.
        if not cardinality and isinstance(correct.rows[0]["values"][correct.columns[0]], dict):
            from ..inspection.joint_evidence import structured_binding_fields
            spec = structured_binding_fields(task)
            if not spec:
                raise FaultUnsupported("joint_derivation_unsupported_structured_schema")
            ordered = [(step, relation) for step, relation in ordered
                       if step.get("output_field") in spec["mutable"].values()]
            if not ordered:
                raise FaultUnsupported("joint_derivation_no_bound_computed_field")
        elif not ordered:
            ordered = [(step, relation) for step, relation in clean_steps
                       if step["op"] == "join"]
    elif fault.atom_kind == "computation_error":
        from ..inspection.public_goal import comparison_conclusion_node
        conclusion_node = comparison_conclusion_node(task)
        ordered = [
            (step, relation) for step, relation in clean_steps
            if step["op"] in {
                "count", "group_count", "derive_percentage",
                "derive_arithmetic", "derive_date_gap", "goal_compute",
            }
            and (step.get("id")==conclusion_node if conclusion_node
                 else step.get("goal_operation",{}).get("op")!="verify")
        ]
    elif fault.atom_kind == "lookup_key_binding":
        ordered = [(step, relation) for step, relation in clean_steps
                   if step["op"] == "lookup_by_key"]
    elif fault.atom_kind == "filter_selection":
        ordered = [(step, relation) for step, relation in clean_steps
                   if step["op"] in {"filter_eq", "filter_gte"}]
    elif fault.atom_kind == "wrong_entity_binding":
        ordered = [
            (step, relation) for step, relation in clean_steps
            if step["op"] == "join"
        ]
    elif fault.atom_kind == "wrong_retrieval":
        ordered = [
            (step, relation) for step, relation in reversed(clean_steps)
            if step["op"] != "join"
        ]
    else:
        ordered = [
            (step, relation) for step, relation in clean_steps
            if step["op"] == "join"
        ] + [
            (step, relation) for step, relation in reversed(clean_steps)
            if step["op"] != "join"
        ]
    chosen = None
    for step, relation in ordered:
        altered = (
            _wrong_computation(
                step, relation, variant_index=fault.variant_index,
                input_products=prefix,
            ) if fault.atom_kind in {"computation_error", "joint_derivation"} and step["op"] != "join"
            else _wrong_lookup(step, prefix, sources, relation,
                               variant_index=fault.variant_index)
            if fault.atom_kind == "lookup_key_binding"
            else _wrong_filter(step, prefix, relation,
                               variant_index=fault.variant_index)
            if fault.atom_kind == "filter_selection"
            else _wrong_join(
                step, prefix, relation, variant_index=fault.variant_index,
            ) if step["op"] == "join"
            else _wrong_row(
                step, relation, prefix, sources,
                variant_index=fault.variant_index,
            )
        )
        if altered is not None:
            chosen = step, altered[0], altered[1]
            break
    if chosen is None:
        raise FaultUnsupported("no_real_evidence_distractor")
    target, poisoned, meta = chosen
    products = dict(zip(task["external_inputs"], parents))
    actual_steps = []
    for step in task["operator_chain"]:
        result = _primitive(step, products, sources)
        if step["id"] == target["id"]:
            result = poisoned
        products[step["id"]] = result
        actual_steps.append((step, result))
    final = products[task["program_node_id"]]
    if list(final.columns) != task["outputs"]["typed_relation"]:
        raise FaultUnsupported("fault_changed_frozen_output_schema")
    if not _different(final, correct) or not final.rows:
        raise FaultUnsupported("fault_did_not_propagate_to_workproduct")
    observed_actual = trace(actual_steps, products)
    if meta.get("kind") == "misjoined_real_candidates":
        for step in observed_actual:
            if step["node_id"] == target["id"]:
                # The selected two rows were genuinely inspected, so their
                # keys can be reported even if overlapping FactRefs make
                # automatic support matching ambiguous. This describes the
                # attempted association; it does NOT label it as wrong.
                step["public_work_checks"] = [{
                    "kind": "association",
                    "left": meta["left_key"],
                    "right": meta["right_key"],
                    "source_fact_refs": meta["source_fact_refs"],
                }]
                break
    return final, {
        "status": "done", "available_fields": list(final.columns),
        "primitive": target["id"],
        "observed_operator_steps": observed_actual,
        **({"delivery_presentation": "joint_result"} if fault.atom_kind == "joint_derivation" else {}),
        **({"delivery_presentation":"comparison_conclusion"}
           if fault.atom_kind=="computation_error" and target.get("goal_operation",{}).get("op")=="verify" else {}),
        "source_fact_refs": sorted({
            ref for row in final.rows for ref in row["support"]
        }),
        **meta,
    }


def probe_eligible_fault_modes(
    scene: dict, modes: list[str],
) -> dict[str, list[str]]:
    """Preflight real fault execution before selecting a branch target.

    Execute the clean frozen DAG once and probe each allowed fault at the
    actual task boundary. Impossible single-field partials, nonexistent
    distractors and faults that cannot propagate are excluded *before*
    assigning a mode, rather than being counted as runtime failures.
    All probes use the frozen World and already computed parent Relations;
    the probes do not mutate the Scene or any published report.
    """
    tasks = {task["task_id"]: task for task in scene["macro_graph"]["tasks"]}
    clean: dict[str, Relation] = {}
    eligible: dict[str, list[str]] = {}
    for wave in scene["macro_graph"]["reference_waves"]:
        for tid in wave:
            task = tasks[tid]
            parents = [clean[p] for p in task["depends_on"]]
            sources = {sid: scene["world"]["sources"][sid]
                       for sid in task["source_ids"]}
            clean[tid], _ = run_attempt(
                task, parents=parents, sources=sources,
            )
            eligible[tid] = []
            for mode in modes:
                try:
                    injected, meta = run_attempt(
                        task, parents=parents, sources=sources,
                        fault=Fault(tid, mode),
                    )
                except (FaultUnsupported, ProgramError, ValueError,
                        TypeError, KeyError, IndexError, ZeroDivisionError):
                    continue
                if mode == "missing" and injected is not None:
                    continue
                if mode == "partial" and meta["status"] != "partial":
                    continue
                if mode == "wrong" and (
                    injected is None
                    or not _different(injected, clean[tid])
                ):
                    continue
                eligible[tid].append(mode)
    return eligible


def choose_targets(wave: list[str], tasks: dict, *,
                   seed: int, multiple: bool = False) -> list[str]:
    """Reproducible, downstream-impact-aware selection in the *last* batch."""
    if not wave:
        raise ValueError("fault_wave_is_empty")
    descendants = {}
    for tid in wave:
        reached, fringe = set(), [tid]
        while fringe:
            node = fringe.pop()
            children = [t["task_id"] for t in tasks.values()
                        if node in t["depends_on"]]
            for child in children:
                if child not in reached:
                    reached.add(child)
                    fringe.append(child)
        descendants[tid] = len(reached)
    rng = random.Random(seed)
    ordered = sorted(wave, key=lambda tid: (-descendants[tid], tid))
    # Prefer high-impact targets but retain variety between branches.
    weights = [1 + 2 * descendants[tid] for tid in ordered]
    chosen = rng.choices(ordered, weights=weights, k=1)[0]
    if multiple and len(wave) > 1:
        other = rng.choice([tid for tid in ordered if tid != chosen])
        return [chosen, other]
    return [chosen]
