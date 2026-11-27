"""Filter-only, non-semantic counts from completed worker trajectories."""
from collections import Counter
import json


def count_steps(value):
    return value if type(value) is int and value >= 0 else 0


def execution_stats(result):
    trace = result.get("trace")
    trace = trace if isinstance(trace, list) else []
    repeats = Counter()
    tools = failures = invalid = consecutive = max_failure_run = 0
    for index, step in enumerate(trace):
        if not isinstance(step, dict):
            consecutive = 0
            continue
        action = step.get("action")
        action = action if isinstance(action, dict) else {}
        name = action.get("action")
        info = step.get("info")
        info = info if isinstance(info, dict) else {}
        if name == "finish":
            continue
        # A StepRecord contains the INPUT observation; the next record
        # contains the outcome of this action, when available.
        following = trace[index+1] if index+1 < len(trace) else {}
        following = following if isinstance(following, dict) else {}
        obs = following.get("observation")
        obs = obs if isinstance(obs, dict) else {}
        same_action = obs.get("action") == name and bool(name)
        invalid_action = (not isinstance(name, str) or not name
                          or name.casefold() in ("invalid","no_action","error")
                          or info.get("error") == "unknown_action")
        failed = invalid_action or bool(info.get("error")) or (
            same_action and (obs.get("success") is False or bool(obs.get("error"))))
        if invalid_action:
            invalid += 1
        else:
            tools += 1
            key = (name, json.dumps(action.get("params", {}), ensure_ascii=False,
                                    sort_keys=True, default=str))
            repeats[key] += 1
            if failed:
                failures += 1
        consecutive = consecutive + 1 if failed else 0
        max_failure_run = max(max_failure_run, consecutive)
    metadata = result.get("statistics")
    metadata = metadata if isinstance(metadata, dict) else {}
    return {
        "steps_taken": max(count_steps(result.get("steps_taken")),
                           count_steps(metadata.get("total_steps")), len(trace)),
        "max_steps": count_steps(metadata.get("max_steps")),
        "tool_calls": tools,
        "failed_tool_calls": failures,
        "invalid_actions": invalid,
        "max_consecutive_failures": max_failure_run,
        "max_repeated_action": max(repeats.values(), default=0),
        "trace_available": bool(trace),
    }


def batch_stats(result, attempt):
    members = result.get("subtask_results") or [result]
    return {f"r{attempt}.{i}": execution_stats(member)
            for i, member in enumerate(members, 1) if isinstance(member, dict)}
