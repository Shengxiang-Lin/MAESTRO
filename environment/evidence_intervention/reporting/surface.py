"""Lossless, cited public record prose shared by rendering and visibility checks."""
from __future__ import annotations

from copy import deepcopy
import json
import re

_HEADER = "The returned records are:\n"
# Executor-owned observation about coverage, not a correctness verdict.
COMPLETE_ROW_PARTIAL_FIELDS = "All matching records were returned; only some fields are missing."
_RECORD = re.compile(r"Record (\d+) contains ")
_FIELD = re.compile(r"([a-zA-Z][a-zA-Z0-9_ ]*) = ")


def render_records(rows: list[dict]) -> str:
    """Keep every delivered value and citation in Main-visible record sentences."""
    if not rows:
        return "No records matched the assigned task."
    lines = []
    for index, row in enumerate(rows, 1):
        fields = "; ".join(
            key.replace("_", " ") + " = " + json.dumps(value, ensure_ascii=False)
            for key, value in row["values"].items()
        )
        refs = ", ".join(row.get("source_fact_refs", [])) or "none"
        lines.append(f"Record {index} contains {fields}. Evidence: {refs}.")
    return _HEADER + "\n".join(lines)


def parse_records(text: str) -> list[dict] | None:
    """Parse only explicit public records, including nested final answers and nulls."""
    if text == "No records matched the assigned task.":
        return []
    if not isinstance(text, str) or not text.startswith(_HEADER):
        return None
    decoder = json.JSONDecoder()
    rows = []
    for index, line in enumerate(text[len(_HEADER):].splitlines(), 1):
        match = _RECORD.match(line)
        if match is None or int(match[1]) != index:
            return None
        position = match.end()
        values = {}
        while True:
            field = _FIELD.match(line, position)
            if field is None:
                return None
            name = field[1].replace(" ", "_")
            if name in values:
                return None
            try:
                value, length = decoder.raw_decode(line[field.end():])
            except ValueError:
                return None
            values[name] = value
            position = field.end() + length
            if line.startswith("; ", position):
                position += 2
                continue
            if not line.startswith(". Evidence: ", position) or not line.endswith("."):
                return None
            refs = line[position + len(". Evidence: "):-1]
            refs = [] if refs == "none" else refs.split(", ")
            if any(not re.fullmatch(r"[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+", ref)
                   for ref in refs):
                return None
            rows.append({"values": values, "source_fact_refs": refs})
            break
    return rows or None


def delivered_records(result: str) -> list[dict] | None:
    """Read cited record prose or existing JSON deliveries without consulting the World."""
    parsed = parse_records(result)
    if parsed is not None:
        return parsed
    try:
        rows = json.loads(result)
    except (TypeError, ValueError):
        return None
    if isinstance(rows, dict):
        rows = [rows]
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        return None
    return [
        row if isinstance(row.get("values"), dict) else
        {"values": row, "source_fact_refs": []}
        for row in rows
    ]


def delivered_values(result: str) -> list[dict] | None:
    """Read values from the normalized delivery, preserving empty vs unknown."""
    records = delivered_records(result)
    return None if records is None else [record["values"] for record in records]


# Public narration sanitation: operate on text, never on private evidence.
_INTERNAL = re.compile(r"\b(?:work_M\d+|m\d+_op\d+)\b", re.I)
_SUBTASK = re.compile(r"\bwork_M\d+\b", re.I)
_PRIMITIVE = re.compile(r"\bm\d+_op\d+\b", re.I)


def sanitize_public_prose(value: str) -> str:
    """Replace private labels, not evidence identities or measurements."""
    return _PRIMITIVE.sub(
        "the recorded execution step",
        _SUBTASK.sub("an upstream Sub-Agent result", value),
    )


def sanitize_report_narration(value: str) -> str:
    """Normalize framework prose, preserving all Result values and citations."""
    value = sanitize_public_prose(value)
    value = re.sub(r"\bWorkProduct\b", "returned findings", value, flags=re.I)
    return re.sub(r"\bSet of evidence\b", "evidence", value, flags=re.I)


def sanitize_public_report(report: dict) -> dict:
    """Return a copy with only Main-facing prose fields normalized."""
    result = deepcopy(report)
    for field in ("trace_summary", "task_instruction"):
        if isinstance(result.get(field), str):
            result[field] = (sanitize_report_narration(result[field])
                             if field == "trace_summary"
                             else sanitize_public_prose(result[field]))
    finish = result.get("finish_result")
    if isinstance(finish, dict):
        for field in ("result", "summary"):
            if isinstance(finish.get(field), str):
                finish[field] = (sanitize_report_narration(finish[field])
                                 if field == "summary"
                                 else sanitize_public_prose(finish[field]))
    return result


def copy_reviewed_delivery(base: dict, reviewed: dict) -> dict:
    """Reuse a reviewed public surface before a controlled evidence mutation.

    Keep the original assignment and metadata, copy the vetted finish result,
    and retain its trace narrative (or the original summary as fallback).
    Neither input is modified. This is not an admission or mutation rule:
    callers must independently establish and validate the permitted change.
    """
    from environment.trajectory_synthesis.subagent.report.surface import reviewed_public_view

    public = reviewed_public_view(reviewed)
    result = deepcopy(base)
    result.pop("_report_mode", None)
    result["finish_result"] = deepcopy(public["finish_result"])
    result["trace_summary"] = (
        public.get("trace_summary", {}).get("narrative")
        or result["finish_result"]["summary"]
    )
    return result


def internal_labels_in_text(value: str) -> list[str]:
    return sorted(set(_INTERNAL.findall(value))) if isinstance(value, str) else []
