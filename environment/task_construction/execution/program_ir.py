"""Source-scoped, executable Reasoning Program IR.

Downstream operations consume typed upstream
results, never a complete Teacher World or rehydrated source observations.
"""
from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
import json


class ProgramError(ValueError):
    pass


class MissingSourceError(ProgramError):
    pass


@dataclass(frozen=True)
class Relation:
    columns: tuple[str, ...]
    rows: tuple[dict, ...]


def relation_rows(product: Relation | None) -> list[dict]:
    if product is None:
        return []
    return [{
        "values": deepcopy(row["values"]),
        "source_fact_refs": list(row["support"]),
    } for row in product.rows]


_ARITY = {
    "scan": 0, "filter_eq": 1, "filter_gte": 1,
    "project": 1, "unique": 1, "join": 2, "count": 1,
    "sort": 1, "take": 1, "group_count": 1,
    "compare_fields": 1, "claim_relation_filter": 1,
    "attach_evidence": 1,
    "lookup_by_key": 1,
    "derive_comparison": 1, "derive_percentage": 1,
    "derive_arithmetic": 1, "derive_date_gap": 1,
    "derive_great_circle": 1, "compose_typed_result": 1,
    "goal_compute": 1, "goal_format": 1,
}


def validate_program(program: dict) -> list[str]:
    if not isinstance(program, dict) or not isinstance(program.get("nodes"), list):
        return ["invalid_program_structure"]
    issues, seen = [], {}
    for node in program["nodes"]:
        if not isinstance(node, dict):
            issues.append("invalid_node")
            continue
        nid, op, parents = node.get("id"), node.get("op"), node.get("inputs")
        if not isinstance(nid, str) or not nid or nid in seen:
            issues.append("invalid_or_duplicate_node_id")
            continue
        if op not in _ARITY or not isinstance(parents, list):
            issues.append("unknown_op_or_inputs")
            continue
        if len(parents) != _ARITY[op] or any(
            not isinstance(parent, str) or parent not in seen for parent in parents
        ):
            issues.append("invalid_arity_or_non_topological_dependency")
        if op == "lookup_by_key" and (
            not isinstance(node.get("source_id"), str)
            or not isinstance(node.get("input_key_field"), str)
            or not isinstance(node.get("source_key_field"), str)
        ):
            issues.append("lookup_by_key_invalid_contract")
        if op == "scan" and not isinstance(node.get("source_id"), str):
            issues.append("scan_missing_source_id")
        if op in {"filter_eq", "filter_gte"} and not isinstance(node.get("field"), str):
            issues.append("filter_missing_field")
        if op == "filter_gte" and (
            isinstance(node.get("value"), bool) or
            not isinstance(node.get("value"), (float, int))
        ):
            issues.append("filter_gte_missing_numeric_value")
        if op == "project":
            fields = node.get("fields")
            if (not isinstance(fields, list) or not fields
                    or any(not isinstance(x, str) for x in fields)
                    or len(set(fields)) != len(fields)):
                issues.append("project_invalid_fields")
            renamed = node.get("rename_fields", {})
            if (not isinstance(renamed, dict)
                    or not isinstance(fields, list)
                    or any(k not in fields or not isinstance(v, str) or not v
                           for k, v in renamed.items())
                    or len(set(renamed.get(k, k) for k in fields))
                       != len(fields)):
                issues.append("project_invalid_renames")
        if op == "claim_relation_filter" and (
            node.get("relation") != "contradicts"
            or not all(isinstance(node.get(k), str) and node[k]
                       for k in (
                           "subject_field", "left_field", "right_field",
                           "left_source_id", "right_source_id", "attribute",
                           "valid_scope",
                       ))
            or node.get("left_source_id") == node.get("right_source_id")
        ):
            issues.append("claim_relation_filter_invalid_contract")
        if op == "compare_fields" and (
            not isinstance(node.get("left_field"), str)
            or not isinstance(node.get("right_field"), str)
            or node.get("comparison") not in {"eq", "ne", "gte", "lte"}
        ):
            issues.append("compare_fields_invalid")
        if op in {
            "derive_comparison", "derive_percentage",
            "derive_arithmetic", "derive_date_gap", "compose_typed_result",
        } and (
            not isinstance(node.get("left_field"), str)
            or not isinstance(node.get("right_field"), str)
            or not isinstance(node.get("output_field"), str)
        ):
            issues.append("derived_goal_invalid_fields")
        if op == "derive_arithmetic" and (
            node.get("operation") not in {"ratio", "absolute_difference"}
            or type(node.get("round_digits")) is not int
            or node["round_digits"] not in (0, 2)
        ):
            issues.append("derived_arithmetic_invalid_contract")
        if op == "derive_great_circle" and any(
            not isinstance(node.get(f), str) or not node[f]
            for f in ("lat_a", "lon_a", "lat_b", "lon_b", "output_field")
        ):
            issues.append("derived_geography_invalid_contract")
        if op == "compose_typed_result" and (
            not isinstance(node.get("entity_field"), str)
        ):
            issues.append("derived_structured_invalid_contract")
        if op == "goal_compute":
            spec = node.get("goal_operation")
            valid_ops = {
                "arithmetic", "temporal_difference",
                "temporal_midpoint", "geographic_distance",
                "compare_select", "verify",
            }
            if (not isinstance(spec, dict)
                    or spec.get("op") not in valid_ops
                    or spec.get("output") != node.get("output_field")
                    or not isinstance(node.get("input_fields"), list)
                    or len(node["input_fields"]) != len(spec.get("inputs", []))
                    or len(node["input_fields"]) not in (2, 3)
                    or not all(isinstance(field, str) and field
                               for field in node["input_fields"])):
                issues.append("v5_invalid_goal_compute")
        if op == "goal_format":
            valid_formats = {
                "single_entity", "single_number", "date_time",
                "structured_multi_field", "evidence_based_explanation",
            }
            types = node.get("field_types")
            binds = node.get("bindings")
            if (node.get("output_kind") not in valid_formats
                    or not isinstance(types, dict) or not types
                    or not isinstance(binds, dict)
                    or set(types) != set(binds)
                    or not all(isinstance(k, str) and k
                               and isinstance(v, str) and v
                               for k, v in binds.items())
                    or not all(v in {"str", "int", "float"}
                               for v in types.values())
                    or node.get("output_field") != "answer"):
                issues.append("v5_invalid_goal_format")
        if op == "group_count" and not isinstance(node.get("field"), str):
            issues.append("group_count_invalid_field")
        if op == "sort" and (not isinstance(node.get("field"), str) or
                not isinstance(node.get("descending", False), bool)):
            issues.append("sort_invalid_field_or_direction")
        if op == "take" and (isinstance(node.get("limit"), bool) or
                not isinstance(node.get("limit"), int) or node["limit"] < 1):
            issues.append("take_invalid_limit")
        if op == "join" and any(
            not isinstance(node.get(key), str)
            for key in ("left_on", "right_on")
        ):
            issues.append("join_missing_keys")
        seen[nid] = node
    output = program.get("output")
    if output not in seen:
        issues.append("missing_output")
    else:
        reachable = set()
        def visit(nid):
            if nid in reachable:
                return
            reachable.add(nid)
            for parent in seen[nid].get("inputs", []):
                if parent in seen:
                    visit(parent)
        visit(output)
        if reachable != set(seen):
            issues.append("unused_node_not_required_for_output")
    if not any(node.get("op") == "scan" for node in seen.values()):
        issues.append("program_has_no_sources")
    return sorted(set(issues))


def _check(relation: Relation, field: str):
    if field not in relation.columns:
        raise ProgramError("field_not_in_input_schema:" + field)


def _scan(sid: str, source: dict) -> Relation:
    if source.get("access_policy", {}).get("mode", "browse") != "browse":
        raise MissingSourceError("full_source_scan_forbidden:" + sid)
    columns, observations = source.get("schema"), source.get("observations")
    if not isinstance(columns, list) or not columns or not isinstance(observations, list):
        raise ProgramError("invalid_source_observation_schema:" + sid)
    if len(set(columns)) != len(columns):
        raise ProgramError("duplicate_source_columns:" + sid)
    rows = []
    for observation in observations:
        values, refs = observation.get("values"), observation.get("fact_refs")
        if not isinstance(values, dict) or set(values) != set(columns):
            raise ProgramError("invalid_source_row:" + sid)
        if not isinstance(refs, list) or not refs or any(
            not isinstance(ref, str) or not ref.startswith(sid + ":")
            for ref in refs
        ):
            raise ProgramError("invalid_source_fact_refs:" + sid)
        rows.append({"values": dict(values), "support": tuple(sorted(set(refs)))})
    return Relation(tuple(columns), tuple(rows))


def _lookup_by_key(node: dict, key_product: Relation,
                   source: dict) -> Relation:
    """Acquire ONLY rows addressed by proven upstream keys, with evidence.

    The caller cannot submit an arbitrary key literal: it must be carried
    by the upstream typed WorkProduct and fact references. No full table
    snapshot is ever returned to the running Main/Sub-Agent.
    """
    sid = node["source_id"]
    policy = source.get("access_policy", {})
    if (policy.get("mode") != "keyed_lookup"
            or policy.get("key_field") != node["source_key_field"]):
        raise MissingSourceError("unauthorized_keyed_source_access:" + sid)
    _check(key_product, node["input_key_field"])
    key_field = node["source_key_field"]
    source_columns = source.get("schema", [])
    if key_field not in source_columns:
        raise ProgramError("lookup_source_key_missing:" + sid)
    if (not isinstance(source.get("observations"), list)
            or not source_columns):
        raise ProgramError("invalid_lookup_source_schema:" + sid)
    result_columns = tuple(dict.fromkeys(
        (*key_product.columns, *source_columns)
    ))
    rows = []
    observed = source["observations"]
    source_keys = [item.get("values", {}).get(key_field) for item in observed]
    cardinality = policy.get("key_cardinality", "one")
    if cardinality not in {"one", "many"}:
        raise ProgramError("invalid_lookup_cardinality:" + sid)
    if any(key is None or isinstance(key, (dict, list))
           for key in source_keys):
        raise ProgramError("invalid_lookup_source_key:" + sid)
    if (cardinality == "one"
            and len(source_keys) != len(set(map(str, source_keys)))):
        raise ProgramError("ambiguous_lookup_source_key:" + sid)
    for upstream in key_product.rows:
        if not upstream.get("support"):
            raise ProgramError("lookup_key_missing_upstream_provenance:" + sid)
        key = upstream["values"][node["input_key_field"]]
        if key is None or isinstance(key, (dict, list)):
            raise ProgramError("invalid_lookup_key_value")
        for item in observed:
            if item["values"].get(key_field) != key:
                continue
            record = item["values"]
            if any(upstream["values"][field] != record[field]
                   for field in set(key_product.columns) & set(source_columns)):
                raise ProgramError("lookup_conflicting_shared_columns:" + sid)
            refs = item.get("fact_refs", [])
            if (not refs or any(not isinstance(ref, str)
                                or not ref.startswith(sid + ":")
                                for ref in refs)):
                raise ProgramError("invalid_lookup_evidence:" + sid)
            rows.append({
                "values": {**upstream["values"], **record},
                "support": tuple(sorted(set(upstream["support"]) | set(refs))),
            })
    return Relation(result_columns, tuple(rows))


def great_circle_km(lat_a, lon_a, lat_b, lon_b) -> float:
    """Haversine distance (km) between two source-observed coordinates."""
    import math
    coordinates = (lat_a, lon_a, lat_b, lon_b)
    if any(type(x) not in (int, float)
           or not math.isfinite(x) for x in coordinates):
        raise ProgramError("v4_invalid_geo_coordinate_type")
    if (not -90 <= lat_a <= 90 or not -90 <= lat_b <= 90
            or not -180 <= lon_a <= 180 or not -180 <= lon_b <= 180):
        raise ProgramError("v4_geo_coordinates_out_of_range")
    a, b = math.radians(lat_a), math.radians(lat_b)
    d_lat = b - a
    d_lon = math.radians(lon_b - lon_a)
    h = (math.sin(d_lat/2)**2
         + math.cos(a) * math.cos(b) * math.sin(d_lon/2)**2)
    return 6371.0088 * 2 * math.asin(math.sqrt(min(1.0, max(0.0, h))))


def _apply(node: dict, inputs: list[Relation]) -> Relation:
    op = node["op"]
    if op in {"filter_eq", "filter_gte"}:
        relation = inputs[0]
        field = node["field"]
        _check(relation, field)
        if op == "filter_eq":
            predicate = lambda x: x == node.get("value")
        else:
            threshold = node["value"]
            def predicate(x):
                if isinstance(x, bool) or not isinstance(x, (int, float)):
                    raise ProgramError("non_numeric_input:" + field)
                return x >= threshold
        return Relation(relation.columns, tuple(
            row for row in relation.rows if predicate(row["values"][field])
        ))
    if op == "join":
        left, right = inputs
        _check(left, node["left_on"])
        _check(right, node["right_on"])
        columns = tuple(dict.fromkeys((*left.columns, *right.columns)))
        rows = []
        for a in left.rows:
            for b in right.rows:
                if a["values"][node["left_on"]] != b["values"][node["right_on"]]:
                    continue
                if any(a["values"][col] != b["values"][col]
                       for col in set(left.columns) & set(right.columns)):
                    continue
                rows.append({
                    "values": {**a["values"], **b["values"]},
                    "support": tuple(sorted(set(a["support"]) | set(b["support"]))),
                })
        return Relation(columns, tuple(rows))
    if op == "claim_relation_filter":
        src = inputs[0]
        for field in ("subject_field", "left_field", "right_field"):
            _check(src, node[field])
        a_source, b_source = node["left_source_id"], node["right_source_id"]
        left, right = node["left_field"], node["right_field"]
        def provably_conflicting(row):
            refs = row["support"]
            if not any(x.startswith(a_source + ":") for x in refs):
                raise ProgramError("claim_relation_missing_left_provenance")
            if not any(x.startswith(b_source + ":") for x in refs):
                raise ProgramError("claim_relation_missing_right_provenance")
            values = row["values"]
            if (not isinstance(values[node["subject_field"]], str)
                    or type(values[left]) is not type(values[right])):
                raise ProgramError("claim_relation_incomparable_types")
            return values[left] != values[right]
        # Keep the original values and their union provenance for subsequent
        # projections. Without two independent source witnesses, fail closed
        # instead of turning a textual disagreement into truth.
        return Relation(src.columns, tuple(
            row for row in src.rows if provably_conflicting(row)
        ))
    if op == "compare_fields":
        src = inputs[0]
        left_name, right_name = node["left_field"], node["right_field"]
        _check(src, left_name)
        _check(src, right_name)
        comparison = node["comparison"]
        def matches(row):
            left, right = row["values"][left_name], row["values"][right_name]
            if comparison == "eq":
                return left == right
            if comparison == "ne":
                return left != right
            if (isinstance(left, bool) or isinstance(right, bool)
                    or not isinstance(left, (int, float))
                    or not isinstance(right, (int, float))):
                raise ProgramError("compare_fields_requires_numeric_values")
            return left >= right if comparison == "gte" else left <= right
        return Relation(src.columns, tuple(row for row in src.rows
                                           if matches(row)))
    if op in {"derive_comparison", "derive_percentage"}:
        from environment.task_construction.planning.goal_resolution import goal_values
        src = inputs[0]
        left_field, right_field = node["left_field"], node["right_field"]
        output_field = node["output_field"]
        _check(src, left_field)
        _check(src, right_field)
        kind = "comparison" if op == "derive_comparison" else "calculation"
        return Relation((output_field,), tuple({
            "values": {
                output_field: goal_values(
                    kind,
                    row["values"][left_field],
                    row["values"][right_field],
                )
            },
            "support": row["support"],
        } for row in src.rows))
    if op in {
        "derive_arithmetic", "derive_date_gap",
        "derive_great_circle", "compose_typed_result",
    }:
        import datetime
        src = inputs[0]
        output_field = node["output_field"]
        columns = (
            [node[k] for k in ("lat_a", "lon_a", "lat_b", "lon_b")]
            if op == "derive_great_circle" else
            [node[k] for k in ("left_field", "right_field")]
        )
        if op == "compose_typed_result":
            columns.append(node["entity_field"])
        for field in columns:
            _check(src, field)

        def materialize(row):
            values = row["values"]
            if op == "derive_great_circle":
                result = round(great_circle_km(
                    *(values[node[k]] for k in (
                        "lat_a", "lon_a", "lat_b", "lon_b"
                    ))
                ))
            elif op == "derive_date_gap":
                left = datetime.date.fromisoformat(values[node["left_field"]])
                right = datetime.date.fromisoformat(values[node["right_field"]])
                result = abs((right - left).days)
            else:
                left, right = (
                    values[node["left_field"]],
                    values[node["right_field"]],
                )
                if (type(left) not in (int, float)
                        or type(right) not in (int, float)):
                    raise ProgramError("v4_numeric_type_mismatch")
                if op == "compose_typed_result":
                    result = {
                        "entity": values[node["entity_field"]],
                        "higher_source": (
                            "first" if left > right
                            else "second" if left < right else "equal"
                        ),
                        "count_difference": abs(left - right),
                    }
                elif node["operation"] == "absolute_difference":
                    result = abs(left - right)
                else:
                    if right == 0:
                        raise ProgramError("v4_ratio_denominator_zero")
                    result = round(left / right, node["round_digits"])
            return {
                "values": {output_field: result},
                "support": row["support"],
            }

        return Relation((output_field,), tuple(
            materialize(row) for row in src.rows
        ))
    if op == "goal_compute":
        import datetime
        src = inputs[0]
        spec = node["goal_operation"]
        kind = spec["op"]
        refs = node["input_fields"]
        if kind != "geographic_distance":
            for field in refs:
                _check(src, field)
        else:
            for field in ("latitude_a", "longitude_a",
                          "latitude_b", "longitude_b"):
                _check(src, field)
        out = node["output_field"]
        if out in src.columns:
            raise ProgramError("v5_goal_output_field_collision:" + out)

        def apply_one(row):
            values = row["values"]
            if kind == "geographic_distance":
                result = round(great_circle_km(
                    values["latitude_a"], values["longitude_a"],
                    values["latitude_b"], values["longitude_b"],
                ))
            elif kind in {"temporal_difference", "temporal_midpoint"}:
                a, b = (datetime.date.fromisoformat(values[field])
                        for field in refs)
                if kind == "temporal_difference":
                    result = abs((b-a).days)
                else:
                    result = (min(a,b) + datetime.timedelta(
                        days=abs((b-a).days)//2
                    )).isoformat()
            else:
                # A verify operation may also consume an upstream winner.
                first, second = (values[field] for field in refs[-2:])
                if (type(first) not in (int, float)
                        or type(second) not in (int, float)):
                    raise ProgramError("v5_goal_numeric_type_mismatch")
                if kind == "arithmetic":
                    if spec["function"] == "absolute_difference":
                        result = abs(first-second)
                    elif spec["function"] == "ratio":
                        if second == 0:
                            raise ProgramError("v5_division_by_zero")
                        result = round(first/second, spec["round_digits"])
                    else:
                        raise ProgramError("v5_unknown_arithmetic")
                elif kind in {"compare_select", "verify"}:
                    result = ("first" if first > second else
                              "second" if second > first else "equal")
                    if kind == "verify" and len(refs) == 3:
                        if values[refs[0]] != result:
                            raise ProgramError("v5_verification_not_consistent")
                else:
                    raise ProgramError("v5_unsupported_goal_operation")
            return {
                "values": {**values, out: result},
                "support": row["support"],
            }

        return Relation((*src.columns, out), tuple(
            apply_one(row) for row in src.rows
        ))
    if op == "goal_format":
        src = inputs[0]
        fields = node["field_types"]
        binds = node["bindings"]
        for field in binds.values():
            _check(src, field)
        structured = node["output_kind"] in {
            "structured_multi_field", "evidence_based_explanation",
        }
        if not structured and set(fields) != {"answer"}:
            raise ProgramError("v5_single_output_has_multiple_fields")
        if structured and "answer" in fields:
            raise ProgramError("v5_structured_has_scalar_binding")
        results = []
        for row in src.rows:
            values = {}
            for field, column in binds.items():
                value = row["values"][column]
                typ = fields[field]
                if (typ == "str" and not isinstance(value, str)
                        or typ == "int" and type(value) is not int
                        or typ == "float" and type(value) is not float):
                    raise ProgramError("v5_goal_output_type_mismatch:" + field)
                values[field] = value
            results.append({
                "values": {"answer": values if structured else values["answer"]},
                "support": row["support"],
            })
        return Relation(("answer",), tuple(results))
    if op == "attach_evidence":
        src = inputs[0]
        if "evidence_refs" in src.columns:
            raise ProgramError("evidence_refs_already_present")
        return Relation((*src.columns, "evidence_refs"), tuple({
            "values": {**row["values"],
                       "evidence_refs": list(row["support"])},
            "support": row["support"],
        } for row in src.rows))
    if op == "project":
        src = inputs[0]
        for field in node["fields"]:
            _check(src, field)
        renamed = node.get("rename_fields", {})
        return Relation(
            tuple(renamed.get(field, field) for field in node["fields"]),
            tuple({
                "values": {
                    renamed.get(field, field): row["values"][field]
                    for field in node["fields"]
                },
                "support": row["support"],
            } for row in src.rows),
        )
    if op == "unique":
        src, grouped = inputs[0], {}
        for row in src.rows:
            key = json.dumps(row["values"], sort_keys=True, ensure_ascii=False)
            if key not in grouped:
                grouped[key] = {"values": dict(row["values"]), "support": set()}
            grouped[key]["support"].update(row["support"])
        return Relation(src.columns, tuple({
            "values": item["values"],
            "support": tuple(sorted(item["support"])),
        } for _, item in sorted(grouped.items())))
    if op == "group_count":
        src = inputs[0]
        field = node["field"]
        _check(src, field)
        counts = {}
        for row in src.rows:
            key = json.dumps(row["values"][field], sort_keys=True)
            if key not in counts:
                counts[key] = {
                    "value": row["values"][field], "count": 0, "support": set(),
                }
            counts[key]["count"] += 1
            counts[key]["support"].update(row["support"])
        return Relation((field, "count"), tuple({
            "values": {field: group["value"], "count": group["count"]},
            "support": tuple(sorted(group["support"])),
        } for _, group in sorted(counts.items())))
    if op == "sort":
        src = inputs[0]
        _check(src, node["field"])
        return Relation(src.columns, tuple(sorted(
            src.rows, key=lambda row: (row["values"][node["field"]],
                                        json.dumps(row["values"], sort_keys=True)),
            reverse=node.get("descending", False),
        )))
    if op == "take":
        src = inputs[0]
        return Relation(src.columns, src.rows[:node["limit"]])
    if op == "count":
        src = inputs[0]
        support = sorted({ref for row in src.rows for ref in row["support"]})
        return Relation(("count",), ({
            "values": {"count": len(src.rows)}, "support": tuple(support)
        },))
    raise ProgramError("unsupported_op:" + op)


def evaluate_program(program: dict, *, sources: dict) -> dict:
    problems = validate_program(program)
    if problems:
        raise ProgramError("invalid_program:" + ",".join(problems))
    products, trace = {}, []
    for node in program["nodes"]:
        if node["op"] in {"scan", "lookup_by_key"}:
            sid = node["source_id"]
            if sid not in sources:
                raise MissingSourceError("source_not_available:" + sid)
            product = (
                _scan(sid, sources[sid])
                if node["op"] == "scan" else
                _lookup_by_key(node, products[node["inputs"][0]], sources[sid])
            )
        else:
            product = _apply(node, [products[key] for key in node["inputs"]])
        products[node["id"]] = product
        trace.append({
            "node_id": node["id"],
            "operation": node["op"],
            "input_nodes": list(node["inputs"]),
            "row_count": len(product.rows),
            "schema": list(product.columns),
            "source_fact_refs": sorted({
                ref for row in product.rows for ref in row["support"]
            }),
        })
    result = products[program["output"]]
    answer = [{
        "values": dict(row["values"]),
        "source_fact_refs": list(row["support"]),
    } for row in result.rows]
    answer.sort(key=lambda row: json.dumps(row["values"], sort_keys=True))
    return {"answer": answer, "trace": trace, "products": products}


def answer_values(execution: dict) -> list[dict]:
    return [entry["values"] for entry in execution["answer"]]


def program_complexity(program: dict) -> dict:
    problems = validate_program(program)
    if problems:
        raise ProgramError("invalid_program:" + ",".join(problems))
    depth = {}
    for node in program["nodes"]:
        depth[node["id"]] = (
            0 if node["op"] == "scan"
            else 1 + max(depth[parent] for parent in node["inputs"])
        )
    result = {
        "reasoning_depth": depth[program["output"]],
        "operator_count": sum(node["op"] != "scan" for node in program["nodes"]),
        "join_count": sum(node["op"] == "join" for node in program["nodes"]),
        "source_count": len({
            node["source_id"] for node in program["nodes"]
            if node["op"] in {"scan", "lookup_by_key"}
        }),
        "operation_sequence": [
            node["op"] for node in program["nodes"] if node["op"] != "scan"
        ],
    }
    keyed = sum(node["op"] == "lookup_by_key" for node in program["nodes"])
    if keyed:
        result["keyed_lookup_count"] = keyed
    return result
