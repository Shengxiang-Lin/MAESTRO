"""Delivered O1 tool observations as transient critic input, without oracle state."""
from copy import deepcopy

OBSERVATION_CHARS = 8000
WINDOW_CHARS = 16000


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


def review_windows(reports):
    """Split rather than truncate long observations; no source text is discarded."""
    for report in reports:
        report = {k: v for k, v in report.items() if k != "trace_summary"}
        observations = report.get("observations", [])
        if not observations:
            yield [report]
            continue
        # Conclusions are redundant claims when the actual observations are present.
        report = {k: v for k, v in report.items() if k not in ("result", "summary")}
        window, size = [], 0
        for observation in observations:
            if window and size + len(observation["text"]) > WINDOW_CHARS:
                yield [{**report, "observations": window}]
                window, size = [], 0
            window.append(observation)
            size += len(observation["text"])
        if window:
            yield [{**report, "observations": window}]


def planner_report(report):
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
