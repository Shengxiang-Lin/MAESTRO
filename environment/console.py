"""Compact, consistent console summaries for the three Environment phases.

Persisted JSON summaries remain authoritative. A capacity-only run never
claims to have published training decisions. No paths, schema IDs, counters
or validation policies are changed by this presentation layer.
"""
from __future__ import annotations

from pathlib import Path
from tqdm.auto import tqdm

TASK = "Task Construction"
TRAJECTORY = "Trajectory Synthesis"
INTERVENTION = "Evidence Intervention"
SCENARIOS = ("I1", "I2", "I3", "II1", "II2", "II3")


def _line(label, values):
    parts = [f"{k}={v:,}" if type(v) is int else f"{k}={v}"
             for k,v in values.items() if v is not None]
    if parts:
        tqdm.write(f"  {label:<12} " + " | ".join(parts))


def announce(phase, *, config, output=None, mode=None):
    tqdm.write(f"\n[MAESTRO | {phase}]" + (f" ({mode})" if mode else ""))
    _line("Config", {"file": config})
    if output is not None:
        _line("Output", {"dir": output})


def summarize(phase, result, location):
    """Use optional keys only when present; avoid misleading default zeros."""
    status = str(result.get("status", "unknown")).upper()
    capacity_only = result.get("mode") == "capacity_only"
    tqdm.write(f"[MAESTRO | {phase}] {status}" +
               (" | CAPACITY ONLY — NOT PUBLISHED" if capacity_only else ""))
    if phase == TASK:
        _line("Tasks", {k: result.get(k) for k in ("requested","accepted","rejected")})
        quality = result.get("quality") or {}
        _line("Replay", {"pass":quality.get("replay_pass"),"fail":quality.get("replay_fail")})
    elif phase == TRAJECTORY:
        _line("Scenes", {"subagent":result.get("subagent_accepted_scenes"),
                         "canonical":result.get("main_accepted_scenes")})
        thinking = result.get("thinking") or {}
        _line("Reasoning", {"constructed":thinking.get("constructed"),
                            "requires_review":thinking.get("requires_review")})
    elif phase.startswith(INTERVENTION):
        cap = result.get("capacity") or {}
        _line("Inputs", {"scenes":result.get("input_scenes"),
                         "feedback_rounds":result.get("rounds_extracted_from_base"),
                         "trials":result.get("candidate_trials")})
        _line("Capacity", {"unique":cap.get("unique_visible_candidates"),
                           "capped":cap.get("capped_capacity"),"target":cap.get("target"),
                           "structural_gap":cap.get("structural_target_gap")})
        coverage = cap.get("eligible_by_scenario") or {}
        _line("Eligible", {s:coverage.get(s,0) for s in SCENARIOS} if coverage else {})
        if not capacity_only:
            _line("Publication", {"decisions":result.get("main_training_turns"),
                                  "review_attempts":cap.get("review_attempts"),
                                  "target_gap":cap.get("target_gap")})
            published = result.get("published_scenario_types") or {}
            if isinstance(published,dict):
                _line("Published", {s:published.get(s,0) for s in SCENARIOS} if published else {})
    _line("Summary", {"file":Path(location)})
