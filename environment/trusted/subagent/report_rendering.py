"""Deterministic public answer and trace rendering without new evidence."""
from __future__ import annotations

import json
import re

from environment.generate_question.authoring.surface_quality import SCHEMA_LABELS
from .report_contract import _canonical


def _readable_value(value) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    if value is None:
        return "not specified"
    return str(value)


def _public_field_text(text: str, fields) -> str:
    names = sorted({field for field in fields if "_" in field})
    if not names:
        return text
    pattern = r"\b(?:" + "|".join(map(re.escape, names)) + r")\b"
    return re.sub(
        pattern, lambda match: SCHEMA_LABELS.get(
            match[0].lower(), match[0].lower().replace("_", " ")
        ), text, flags=re.I,
    )


def _readable_verified_answer(rows: list[dict]) -> str:
    """Summarize an exact relation. The full verified rows travel separately."""
    if not rows:
        return "No records matched the assigned task."
    if len(rows) == 1 and set(rows[0]) == {"count"}:
        return f"The count is {_readable_value(rows[0]['count'])}."
    if all(set(row) == {"entry_label"} for row in rows):
        return "Entries: " + ", ".join(_readable_value(row["entry_label"]) for row in rows) + "."
    if all(set(row) == {"category_name", "count"} for row in rows):
        return "Counts by category: " + ", ".join(
            f"{row['category_name']} ({row['count']})" for row in rows
        ) + "."
    count = len(rows)
    unit = "record" if count == 1 else "records"
    labels = list(dict.fromkeys(str(row["entry_label"]) for row in rows if "entry_label" in row))
    if labels and len(labels) <= 3:
        return f"The handoff contains {count} {unit} for " + ", ".join(labels) + "."
    if labels:
        return f"The handoff contains {count} {unit}, including " + ", ".join(labels[:3]) + "."
    return f"The handoff contains {count} {unit} from the assigned task."


_PAST_ACTION = {
    "Read": "Read", "Keep": "Kept", "Align": "Aligned", "Check": "Checked",
    "Order": "Ordered", "Select": "Selected", "Remove": "Removed",
    "Count": "Counted", "Attach": "Attached",
}


def trace_narrative(trace: dict) -> str:
    """Describe the actual operator events independently of finish prose."""
    events = []
    for step in trace["steps"]:
        action = step["action"]
        first, _, rest = action.partition(" ")
        action = (
            _PAST_ACTION[first] + " " + rest if first in _PAST_ACTION
            else "Executed " + step["operation"].replace("_", " ")
        )
        fields = set(step["output_schema"]) | set(SCHEMA_LABELS)
        action = _public_field_text(action, fields)
        action = action.replace("row(s)", "records")
        action = action.replace("Checked that", "Checked whether")
        action = action.replace("Kept only the output field(s): ", "Kept only ")
        join = re.fullmatch(r"Aligned the two input workproducts by (.+) = (.+)", action)
        if join:
            left, right = join.groups()
            action = (f"Aligned the inputs by their shared {left}" if left == right
                      else f"Matched {left} in the first input to {right} in the second")
        count = step["output_row_count"]
        unit = "record" if count == 1 else "records"
        events.append(f"{action}. This produced {count} {unit}.")
    return " ".join(events)


def _normalize_author_result(value, exact_rows: list[dict],
                             output_schema: list[str]) -> tuple[str | None, list[str]]:
    """Accept the natural real-world variation of Sub-Agent result payloads.

    The model can write prose OR provide exact structured records. Any
    structured payload MUST be an exact multiset match to the frozen Oracle.
    A filtered subset, reordered field meaning, or fabricated rows FAIL.
    """
    if isinstance(value, str):
        if not 1 <= len(value.strip()) <= 1600:
            return None, ["result_invalid_length_or_type"]
        return value.strip(), []
    if isinstance(value, dict):
        proposed = [value]
    elif isinstance(value, list):
        proposed = value
    elif (type(value) in {int, float, bool}
          and output_schema == ["count"]):
        proposed = [{"count": value}]
    else:
        return None, ["result_invalid_type"]
    if (len(output_schema) == 1 and proposed
            and all(not isinstance(row, dict) for row in proposed)):
        proposed = [{output_schema[0]: row} for row in proposed]
    if not all(isinstance(row, dict) for row in proposed):
        return None, ["structured_result_invalid_rows"]
    if sorted(map(_canonical, proposed)) != sorted(map(_canonical, exact_rows)):
        return None, ["structured_result_not_equal_to_oracle"]
    return _readable_verified_answer(exact_rows), []


def code_owned_result(record: dict) -> str:
    """Render all delivered Macro rows as neutral, stage-local observations.

    Never replace a context candidate with a claimed year disagreement.
    Fail rather than truncate an oversized relation: hiding rows would
    corrupt downstream Main handoffs.
    """
    rows, fields = record["answer"], record["output_schema"]
    if record.get("result_encoding") == "typed_evidence_json_v1":
        # Main must receive the same complete typed rows and provenance that
        # Stage 4 later parses. The Summary remains natural-language prose.
        cited = record.get("answer_with_provenance")
        if (not isinstance(cited, list) or len(cited) != len(rows)
                or any(item.get("values") != row
                       for item, row in zip(cited, rows))):
            raise ValueError("code_owned_provenance_does_not_match_rows")
        result = json.dumps([{
            "values": item["values"],
            "source_fact_refs": list(item["source_fact_refs"]),
        } for item in cited], ensure_ascii=False, separators=(",", ":"))
        # Keep full typed evidence even for one-to-many observation logs.
        # Size is a separate prompt-budget concern, not a license to drop rows.
        return result
    if not isinstance(rows, list) or not fields:
        raise ValueError("code_owned_invalid_oracle_relation")
    if any(not isinstance(row, dict) or set(row) != set(fields)
           for row in rows):
        raise ValueError("code_owned_oracle_schema_mismatch")
    if not rows:
        return "No records matched the assigned task."
    if fields == ["case_id"]:
        text = (
            f"The current task returned {len(rows)} case identifiers: "
            + ", ".join(str(row["case_id"]) for row in rows) + "."
        )
    elif fields == ["entry_label"]:
        text = "Entries returned by this task: " + ", ".join(
            str(row["entry_label"]) for row in rows
        ) + "."
    else:
        def label(field: str) -> str:
            return SCHEMA_LABELS.get(field, field.replace("_", " "))
        def render(row: dict) -> str:
            return ", ".join(
                f"{label(field)}: {_readable_value(row[field])}"
                for field in fields
            )
        text = (
            f"The current task returned {len(rows)} record(s): "
            + "; ".join(render(row) for row in rows) + "."
        )
    if len(text) > 1600:
        raise ValueError("code_owned_result_exceeds_finish_budget")
    return text

