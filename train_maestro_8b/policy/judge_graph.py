"""Judge-only graph projection; retain operator semantics and exact wiring."""
from __future__ import annotations

from copy import deepcopy
import re

from train_maestro_8b.policy.judge_context_wire import compact_json

_VERSIONS = {"maestro.evidence_acquisition.o1.v1", "maestro.evidence_acquisition.o1.v2"}


def _compact_chain(chain):
    if not isinstance(chain, list) or not chain or not all(isinstance(n, dict) for n in chain):
        return chain
    result = deepcopy(chain)
    for node in result:
        acquisition = node.get("evidence_acquisition")
        if not isinstance(acquisition, dict):
            continue
        if acquisition.get("version") in _VERSIONS:
            acquisition.pop("version")
        if acquisition.get("execution_mode") == "simulated_no_tool_execution":
            acquisition.pop("execution_mode")
        for name, parent in (("source_id", "source_id"), ("operator", "op"),
                             ("upstream_key_field", "input_key_field"),
                             ("source_key_field", "source_key_field")):
            if name in acquisition and parent in node and acquisition[name] == node[parent]:
                acquisition.pop(name)
        steps = acquisition.get("tool_steps")
        if isinstance(steps, list) and steps and isinstance(steps[-1], dict):
            for name in ("tool", "input_binding"):
                if name in acquisition and name in steps[-1] and acquisition[name] == steps[-1][name]:
                    acquisition.pop(name)
    # A compact column table is optional; retain ordering, null and absent
    # distinctions. Unknown node arguments are never discarded.
    columns = sorted({k for n in result for k in n})
    table = {"columns": columns, "rows": [[n.get(k) for k in columns] for n in result]}
    absent = [[i, j] for i, n in enumerate(result) for j, k in enumerate(columns) if k not in n]
    if absent:
        table["omitted"] = absent
    return table if len(compact_json(table)) < len(compact_json(result)) else result


def compact_task_graph(graph: dict) -> dict:
    """Keep all Macro edges, outputs and primitive constraints, no slicing."""
    result = deepcopy(graph)
    for task in result.get("tasks", []):
        if isinstance(task, dict) and "operator_chain" in task:
            task["operator_chain"] = _compact_chain(task["operator_chain"])
    return result if len(compact_json(result)) < len(compact_json(graph)) else graph


def compact_reference_ids(context: dict) -> dict:
    """Omit only exactly reconstructible duplicate observation IDs.

    The original fact refs, values and origin IDs are retained. No other
    record selection is performed here.
    """
    result = deepcopy(context)
    for source in result.get("evaluator_only_reference", {}).get("reference_source_facts_for_available_sources", []):
        rows = source.get("reference_observations", [])
        sid = source.get("source_id")
        if not isinstance(sid, str) or len(rows) < 2:
            continue
        valid = True
        for row in rows:
            refs = row.get("fact_refs")
            if not isinstance(refs, list) or len(refs) != 1 or not isinstance(refs[0], str):
                valid = False
                break
            match = re.fullmatch(re.escape(sid) + r":F(\d+)", refs[0])
            if not match or row.get("observation_id") != sid + ".OBS" + match[1]:
                valid = False
                break
        if not valid:
            continue
        packed = deepcopy(source)
        packed["observation_id_rule"] = "source_id.OBS<digits> from source_id:F<digits>"
        for row in packed["reference_observations"]:
            row.pop("observation_id")
        if len(compact_json(packed)) < len(compact_json(source)):
            source.clear()
            source.update(packed)
    return result
