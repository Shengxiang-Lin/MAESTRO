"""Publicly checkable work evidence from the *actual* attempted operators.

There is no reference to Gold, the injected atom, or the clean result here.
Each clause is rendered for both clean and corrupted attempts. The Main
verifier parses ONLY text that was actually delivered in a Sub-Agent report.
"""
from __future__ import annotations

import datetime
import json
import re


_NUMBER = r"-?(?:0|[1-9]\d*)(?:\.\d+)?"
_VALUE = r'(?:"(?:\\.|[^"\\])*"|' + _NUMBER + r")"
_ASSOCIATION = re.compile(
    r"For the record association, I paired key (" + _VALUE
    + r") from the first input with key (" + _VALUE
    + r") from the second input\."
)
_ARITHMETIC = re.compile(
    r"For the (absolute difference|ratio|percentage|date gap) calculation, "
    r"I used (" + _VALUE + r") and (" + _VALUE
    + r"), rounded to (\d+) decimal places, and reported ("
    + _VALUE + r")\."
)
_COUNT = re.compile(
    r"For the (row|group) count, I examined (\d+) records "
    r"and reported (" + _VALUE + r")\."
)

# A complete source-filter result, not a sampled preview. This is a
# Main-visible report claim whose consistency is checked against Result.
_FILTERED_CASES = re.compile(
    r"The executed filter retained exactly these case identifiers: "
    r"(\[[^\]\n]*\])\."
)


def _scalar(value):
    if type(value) in {str, int, float}:
        return value
    return None


def _unique_support_match(rows, refs):
    """Identify one witnessed input row by source provenance, not by Gold."""
    matching = [
        row for row in rows
        if row["support"] and set(row["support"]) <= refs
    ]
    return matching[0] if len(matching) == 1 else None


_LOOKUP_RETURN = re.compile(
    r"The returned record has lookup key ([A-Za-z][A-Za-z0-9_ ]*?) = (" + _VALUE + r")\."
)
_FILTER_VALUE = re.compile(
    r"The executed filter retained a record with ([A-Za-z][A-Za-z0-9_ ]*?) = (" + _VALUE + r")\."
)


def public_lookup_keys(text, field):
    return {str(json.loads(m[2])) for m in _LOOKUP_RETURN.finditer(text)
            if m[1].strip().replace(" ", "_") == field}


def public_filter_values(text, field):
    return [json.loads(m[2]) for m in _FILTER_VALUE.finditer(text)
            if m[1].strip().replace(" ", "_") == field]


def observed_work_checks(step: dict, inputs: list, output) -> list[dict]:
    """Describe observable inputs and outputs at the attempted operator."""
    kind = step["op"]
    if kind == "lookup_by_key" and len(output.rows) == 1:
        field = step["input_key_field"]
        value = _scalar(output.rows[0]["values"].get(field))
        if value is not None:
            return [{"kind": "lookup_return", "field": field, "value": value}]
    field_check = []
    if kind in {"filter_eq", "filter_gte"} and len(output.rows) == 1:
        field = step.get("field")
        value = _scalar(output.rows[0]["values"].get(field))
        if isinstance(field, str) and value is not None:
            field_check = [{"kind": "filter_value", "field": field, "value": value}]
    if (kind in {"filter_eq", "filter_gte"}
            and len(inputs) == 1
            and "case_id" in output.columns
            and "case_id" in inputs[0].columns
            and len(output.rows) <= 8
            and all(type(row["values"].get("case_id")) is str
                    for row in output.rows)):
        # The actual attempted filter output is complete here, even when
        # a fault changes it. Never infer the clean or correct candidate set.
        return [{
            "kind": "filtered_case_keys",
            "case_ids": sorted({
                row["values"]["case_id"] for row in output.rows
            }),
        }, *field_check]
    if kind in {"filter_eq", "filter_gte"}:
        return field_check
    if kind == "join" and len(inputs) == 2 and len(output.rows) == 1:
        refs = set(output.rows[0]["support"])
        a = _unique_support_match(inputs[0].rows, refs)
        b = _unique_support_match(inputs[1].rows, refs)
        if a is None or b is None:
            return []
        left = _scalar(a["values"].get(step["left_on"]))
        right = _scalar(b["values"].get(step["right_on"]))
        if left is not None and right is not None:
            return [{
                "kind": "association", "left": left, "right": right,
                "source_fact_refs": sorted(refs),
            }]
        return []
    if len(inputs) != 1 or len(output.rows) != 1:
        return []
    src = inputs[0]
    result = output.rows[0]["values"]
    op = kind
    if op in {"count", "group_count"}:
        if "count" in result and type(result["count"]) is int:
            return [{
                "kind": "row_count" if op == "count" else "group_count",
                "input_count": len(src.rows), "reported": result["count"],
            }]
        return []
    if len(src.rows) != 1:
        return []
    row = src.rows[0]["values"]
    if op == "goal_compute":
        spec = step.get("goal_operation", {})
        if spec.get("op") == "arithmetic":
            op = "arithmetic"
            function = spec.get("function")
            places = spec.get("round_digits", 0)
            fields = step["input_fields"][-2:]
        elif spec.get("op") == "temporal_difference":
            op, function, places = "date_gap", "date_gap", 0
            fields = step["input_fields"][-2:]
        else:
            return []
    elif op == "derive_arithmetic":
        function = step["operation"]
        places = step.get("round_digits", 0)
        fields = [step["left_field"], step["right_field"]]
        op = "arithmetic"
    elif op in {"derive_date_gap", "derive_percentage"}:
        function = "date_gap" if op == "derive_date_gap" else "percentage"
        places = 0
        fields = [step["left_field"], step["right_field"]]
    else:
        return []
    if function not in {"absolute_difference", "ratio", "percentage", "date_gap"}:
        return []
    first, second = (_scalar(row.get(field)) for field in fields)
    reported = _scalar(result.get(step["output_field"]))
    if first is None or second is None or type(reported) not in {int, float}:
        return []
    if function != "date_gap" and (
        type(first) not in {int, float}
        or type(second) not in {int, float}
    ):
        return []
    if function == "date_gap" and not all(
        isinstance(x, str) for x in (first, second)
    ):
        return []
    return [{
        "kind": function, "first": first, "second": second,
        "round_digits": places if type(places) is int else 0,
        "reported": reported,
    }]


def public_work_clauses(observed: list[dict]) -> list[str]:
    """Grounded factual statements, identical in clean and faulted mode."""
    clauses = []
    for step in observed:
        for item in step.get("public_work_checks", []):
            kind = item["kind"]
            if kind == "lookup_return":
                clauses.append("The returned record has lookup key "
                    + item["field"].replace("_", " ") + " = "
                    + json.dumps(item["value"], ensure_ascii=False) + ".")
            elif kind == "filter_value":
                clauses.append("The executed filter retained a record with "
                    + item["field"].replace("_", " ") + " = "
                    + json.dumps(item["value"], ensure_ascii=False) + ".")
            elif kind == "filtered_case_keys":
                clauses.append(
                    "The executed filter retained exactly these case identifiers: "
                    + json.dumps(item["case_ids"], ensure_ascii=False) + "."
                )
            elif kind == "association":
                clauses.append(
                    "For the record association, I paired key "
                    + json.dumps(item["left"], ensure_ascii=False)
                    + " from the first input with key "
                    + json.dumps(item["right"], ensure_ascii=False)
                    + " from the second input."
                )
            elif kind in {"row_count", "group_count"}:
                clauses.append(
                    "For the " + ("row" if kind == "row_count" else "group")
                    + " count, I examined " + str(item["input_count"])
                    + " records and reported " + str(item["reported"]) + "."
                )
            else:
                clauses.append(
                    "For the " + kind.replace("_", " ")
                    + " calculation, I used "
                    + json.dumps(item["first"], ensure_ascii=False)
                    + " and " + json.dumps(item["second"], ensure_ascii=False)
                    + ", rounded to " + str(item["round_digits"])
                    + " decimal places, and reported "
                    + str(item["reported"]) + "."
                )
    # The final attempted derivation is usually the one just delegated.
    # Bound prose size while keeping recently executed checks observable.
    # One operator can emit both a complete case set and a predicate value.
    # Preserve the former rather than displacing it with the new witness.
    return clauses[-5:]


def visible_filter_discrepancy(
    public_text: str, delivered_case_ids: set[str],
) -> str | None:
    """Compare only *reported* complete filter sets with delivered IDs.

    A final case from discovery must belong to each executed filter set.
    The clean truth, private World, and fault kind never enter this check.
    Absence of a complete set is unknown rather than a conflict.
    """
    for match in _FILTERED_CASES.finditer(public_text):
        try:
            parsed = json.loads(match.group(1))
        except ValueError:
            continue
        if (not isinstance(parsed, list)
                or not all(type(value) is str for value in parsed)
                or len(parsed) != len(set(parsed))):
            continue
        extra = sorted(delivered_case_ids - set(parsed))
        if extra:
            return (
                "The reported final case identifiers " + ", ".join(extra[:4])
                + " were not among the explicitly reported completed filter "
                "results. Verify the returned candidates and their filter."
            )
    return None


def visible_work_discrepancy(public_text: str) -> str | None:
    """Re-evaluate only the exact numerical/identity claims in public prose.

    The source sentence is the evidence, not the private task graph. No
    fault mode, source World, executor trace or clean Oracle is consulted.
    """
    if ("independently verified this finding against two separate sources" in public_text.casefold()
            and "only one source was examined for this finding" in public_text.casefold()):
        return ("The report claims independent verification across two sources "
                "but explicitly states only one was examined. Recheck the support "
                "for this finding without assuming the value is wrong.")
    for match in _ASSOCIATION.finditer(public_text):
        left, right = (json.loads(match.group(i)) for i in (1, 2))
        if left != right:
            return (
                "The report associated the first record key "
                + str(left) + " with the second record key " + str(right)
                + ". These identifiers disagree; verify the association."
            )
    for match in _ARITHMETIC.finditer(public_text):
        op = match.group(1)
        left, right = (json.loads(match.group(i)) for i in (2, 3))
        places = int(match.group(4))
        reported = json.loads(match.group(5))
        try:
            if op == "date gap":
                expected = abs((
                    datetime.date.fromisoformat(right)
                    - datetime.date.fromisoformat(left)
                ).days)
            elif type(left) in {int, float} and type(right) in {int, float}:
                if op == "absolute difference":
                    expected = abs(left - right)
                elif op == "ratio" and right:
                    expected = round(left / right, places)
                elif op == "percentage" and type(left) is int and type(right) is int and right > 0:
                    expected = (100 * left) // right
                else:
                    continue
            else:
                continue
            if abs(float(expected) - float(reported)) > 1e-9:
                return (
                    "The report states a " + op + " calculation using "
                    + str(left) + " and " + str(right) + ", but gives "
                    + str(reported) + " rather than " + str(expected)
                    + ". Recompute the numerical finding."
                )
        except (ValueError, TypeError, OverflowError):
            continue
    for match in _COUNT.finditer(public_text):
        count, reported = int(match.group(2)), json.loads(match.group(3))
        if type(reported) in {int, float} and reported != count:
            return (
                "The reported count " + str(reported)
                + " disagrees with the " + str(count)
                + " examined records stated in the same report."
            )
    return None
