"""Shared Main-visible report extraction for online reliability baselines.

Only delivered O1 task_entries are exposed; no private simulator or oracle state.
"""
from __future__ import annotations


def public_reports(task_entries: list[dict]) -> list[dict]:
    """Extract visible reports with stable IDs; never infer hidden DAG edges."""
    out = []
    for position, entry in enumerate(task_entries, 1):
        attempt = entry.get("attempt", position)
        members = (entry.get("subtask_results", [])
                   if entry.get("is_parallel_batch") else [entry])
        for index, report in enumerate(members, 1):
            if not isinstance(report, dict):
                continue
            out.append({
                "id": f"r{attempt}.{index}", "attempt": attempt,
                "agent": str(report.get("model", "unknown")),
                "task": str(report.get("instruction", "")),
                "status": str(report.get("status", "unknown")),
                "result": str(report.get("result", "")),
                "summary": str(report.get("summary", "")),
                "trace_summary": str(report.get("trace_summary", "")),
                "depends_on": list(report.get("depends_on") or []),
                "confidence": report.get("confidence"),
            })
    return out
