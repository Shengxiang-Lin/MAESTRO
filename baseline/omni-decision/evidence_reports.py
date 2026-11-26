"""Delivered O1 tool observations as transient critic input, without oracle state."""
from copy import deepcopy
import re

OBSERVATION_CHARS = 8000


def render_output(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return "\n".join(f"{k}: {render_output(v)}" for k, v in value.items())
    if isinstance(value, list):
        return "\n".join(render_output(v) for v in value)
    return str(value)


def tool_observations(sub_result, report_id):
    observations = []
    previous = {}
    for step in sub_result.get("trace", []):
        observation = step.get("observation") or {}
        if isinstance(observation, dict) and observation.get("action"):
            text = render_output(observation.get("output", ""))
            if observation.get("error"):
                text += "\nerror: " + render_output(observation["error"])
            sequence = len(observations) + 1
            for offset in range(0, max(1, len(text)), OBSERVATION_CHARS):
                observations.append({
                    "id": f"{report_id}:o{sequence}:{offset // OBSERVATION_CHARS + 1}",
                    "kind": "tool_observation", "tool": observation["action"],
                    "params": deepcopy(previous.get("params", {})),
                    "success": observation.get("success") is True,
                    "text": text[offset:offset + OBSERVATION_CHARS],
                })
        previous = step.get("action") or {}
    return observations


def review_batches(reports):
    """Jointly review each delivered round, splitting only on token budget."""
    prepared = []
    for report in reports:
        report = {k: v for k, v in report.items() if k != "trace_summary"}
        if report.get("observations"):
            report = {k: v for k, v in report.items() if k not in ("result", "summary")}
        prepared.append(report)
    if prepared:
        yield prepared


def source_spans(text):
    """Source-local span IDs; concatenation reproduces every source character."""
    cuts = [0, *(m.end() for m in re.finditer(r"\n+|(?<=[.!?])\s+", text)), len(text)]
    spans = []
    for left, right in zip(cuts, cuts[1:]):
        for offset in range(left, right, 800):
            spans.append(text[offset:min(offset + 800, right)])
    return {f"s{i}": value for i, value in enumerate(spans, 1)}


def numbered_reports(reports):
    out = []
    for report in reports:
        item = deepcopy(report)
        for observation in item.get("observations", []):
            observation["spans"] = source_spans(observation.pop("text", ""))
        if not item.get("observations"):
            text = str(item.pop("result", "")) + " " + str(item.pop("summary", ""))
            item["report_spans"] = source_spans(text)
        out.append(item)
    return out


def planner_report_metadata(report):
    return {k: report[k] for k in ("id", "task", "status") if k in report}


def split_reports(reports):
    """Partition transport data without losing text or changing source IDs."""
    if len(reports) > 1:
        mid = len(reports) // 2
        return [reports[:mid], reports[mid:]]
    report = reports[0]
    obs = report.get("observations", [])
    if len(obs) > 1:
        mid = len(obs) // 2
        return [[{**report, "observations": obs[:mid]}],
                [{**report, "observations": obs[mid:]}]]
    if obs:
        text = obs[0]["text"]
        if len(text) < 2:
            return []
        mid = len(text) // 2
        return [[{**report, "observations": [{**obs[0], "text": part}]}]
                for part in (text[:mid], text[mid:])]
    text = str(report.get("result", "")) + "\n" + str(report.get("summary", ""))
    if len(text) < 2:
        return []
    mid = len(text) // 2
    return [[{**report, "result": part, "summary": ""}]
            for part in (text[:mid], text[mid:])]


def empty_report_text(reports):
    return [{**r, "result": "", "summary": "", "observations": [
        {**o, "text": ""} for o in r.get("observations", [])]} for r in reports]
