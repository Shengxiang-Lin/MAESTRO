"""Source-scoped evidence fixtures for current Intervention tests."""
from __future__ import annotations

from copy import deepcopy

from environment.tests.task_fixtures import current_scene, canonical_reviewed_rows


def expanded_context_scene(i=0):
    """Compile a typed contextual catalog without modifying executable handoffs."""
    from environment.schema import digest
    from environment.task_construction.planning.task_plan import SALT
    from environment.task_construction.planning.contextual_evidence import typed_contextual_evidence_plan
    from environment.task_construction.auditing.quality import compile_and_validate

    old = current_scene(i)
    spec = deepcopy(old["problem_spec"])
    spec["macro_plan"]["contextual_evidence_plan"] = typed_contextual_evidence_plan(
        spec["macro_plan"], spec["seed"], spec["ordinal"])
    spec["knowledge_contract_hash"] = digest(
        spec["macro_plan"], spec["knowledge_witness"], spec["seed"], spec["ordinal"], SALT)
    return compile_and_validate(spec, old["question"])


def contextual_reviewed_rows(scene, *, event_field=None):
    """Preserve cited result rows and publish the selected public context."""
    from environment.trajectory_synthesis.subagent.catalog_context import render_catalog
    from environment.trajectory_synthesis.subagent.visible_evidence import compact_event_clause

    rows = canonical_reviewed_rows(scene)
    for row in rows:
        records = row.get("catalog_records", [])
        summary = "Returned the requested source records."
        if records:
            if event_field is not None:
                for record in records:
                    ref = record["source_fact_ref"]
                    if (record["subject_field"] == "event_id"
                            and event_field in record["values"]
                            and ref.split(":")[0] in {"event_ledger", "event_ref"}):
                        summary += "\n" + compact_event_clause({
                            "subject": record["subject"],
                            "attribute": event_field,
                            "value": record["values"][event_field],
                            "fact_refs": [ref],
                        })
            summary += "\n" + render_catalog(records)
            row["report_authoring"]["catalog_records_published"] = len(records)
        row["finish_result"]["summary"] = summary
    return rows


def source_pair_scene():
    scene = current_scene(0)
    source_a = {
        "source_id": "parent_src", "access_policy": {"mode": "browse"},
        "schema": ["case_id", "entity_final"],
        "observations": [{
            "values": {"case_id": "Case-001",
                       "entity_final": "Lakehurst District"},
            "fact_refs": ["parent_src:F001"],
            "observation_id": "parent_src.OBS001",
            "evidence_origin_id": "synthetic:parent001",
        }],
    }
    source_b = {
        "source_id": "lookup_src",
        "access_policy": {"mode": "keyed_lookup",
                          "key_field": "entity_final"},
        "schema": ["entity_final", "observation_year"],
        "observations": [{
            "values": {"entity_final": "Lakehurst District",
                       "observation_year": 2025},
            "fact_refs": ["lookup_src:F001"],
            "observation_id": "lookup_src.OBS001",
            "evidence_origin_id": "synthetic:lookup001",
        }, {
            "values": {"entity_final": "Dunhaven District",
                       "observation_year": 2024},
            "fact_refs": ["lookup_src:F002"],
            "observation_id": "lookup_src.OBS002",
            "evidence_origin_id": "synthetic:lookup002",
        }],
    }
    parent = {
        "task_id": "parent", "source_ids": ["parent_src"],
        "depends_on": [], "external_inputs": [], "input_schema": {},
        "operator_chain": [
            {"id": "parent_scan", "op": "scan", "inputs": [],
             "source_id": "parent_src"},
            {"id": "parent_project", "op": "project",
             "inputs": ["parent_scan"], "fields": ["entity_final"]},
        ],
        "program_node_id": "parent_project",
        "outputs": {"typed_relation": ["entity_final"]},
    }
    child = {
        "task_id": "child", "source_ids": ["lookup_src"],
        "depends_on": ["parent"], "external_inputs": ["parent_project"],
        "input_schema": {"input_0": ["entity_final"]},
        "operator_chain": [
            {"id": "child_lookup", "op": "lookup_by_key",
             "inputs": ["parent_project"], "source_id": "lookup_src",
             "input_key_field": "entity_final",
             "source_key_field": "entity_final"},
            {"id": "child_project", "op": "project",
             "inputs": ["child_lookup"],
             "fields": ["entity_final", "observation_year"]},
        ],
        "program_node_id": "child_project",
        "outputs": {"typed_relation": ["entity_final", "observation_year"]},
    }
    scene["world"]["sources"] = {
        "parent_src": source_a, "lookup_src": source_b,
    }
    scene["macro_graph"] = {
        **scene["macro_graph"],
        "tasks": [parent, child],
        "reference_waves": [["parent"], ["child"]],
        "terminal_task_id": "child",
    }
    scene["gold_answer"] = [{
        "entity_final": "Lakehurst District",
        "observation_year": 2025,
    }]
    return scene, parent, child


def verification_focus_state(*, disputed=True):
    """Minimal received-report state with actual typed source acquisition contracts.

    This isolates public claim verification from World execution. Each peer
    has a frozen source/primitive/Macro tool contract, rather than relying on
    a version-dependent planner bypass.
    """
    from types import SimpleNamespace
    from environment.evidence_intervention.state_machine import ExecutionState
    from environment.evidence_intervention.reporting.surface import render_records
    from environment.task_construction.execution.evidence_tools import (
        EXECUTION_TOOL_CONTRACT_VERSION, bind_source_tools,
        acquisition_for_operator, tools_from_primitive_steps,
    )

    roles, tasks = [], {}
    schemas = {}
    for tid, sid in (("M1", "src"), ("M2", "peer_src")):
        role = bind_source_tools(
            {"source_id": sid, "modality": "image", "access_mode": "browse"},
            seed=17, ordinal=0, record_id="0",
        )
        roles.append(role)
        schemas[sid] = {"entity_final": "str", "metric_count": "int"}
        step = {"id": tid + "_scan", "op": "scan", "source_id": sid, "inputs": []}
        step["evidence_acquisition"] = acquisition_for_operator(step, role)
        tasks[tid] = {
            "task_id": tid, "depends_on": [], "operator_chain": [step],
            "source_ids": [sid], "external_inputs": [], "input_schema": {},
            "outputs": {"typed_relation": ["entity_final", "metric_count"]},
            "required_tools": tools_from_primitive_steps([step]),
            "program_node_id": step["id"],
        }
    state = ExecutionState.__new__(ExecutionState)
    state.scene = {
        "problem_spec": {
            "seed": 17, "ordinal": 0, "sources": roles,
            "evidence_tool_contract_version": EXECUTION_TOOL_CONTRACT_VERSION,
            "macro_plan": {"source_schemas": schemas},
        },
        "macro_graph": {"terminal_task_id": "M1", "tasks": list(tasks.values())},
    }
    state.tasks = tasks
    state.current = {"M1": SimpleNamespace(version=1, status="done", runtime={}, product=object())}
    state.public_reports = {"M1": {"finish_result": {
        "status": "done",
        "result": render_records([{
            "values": {"entity_final": "PRJ-A", "metric_count": 20},
            "source_fact_refs": ["src:F001"],
        }]),
        "summary": "The summary records metric count = " + ("21" if disputed else "20") + ".",
    }}}
    state.public_report_rounds = {"M1": 1}
    state.cross_source_checks_enabled = False
    state._public_conflict_cache = None
    state.detected_conflicts = []
    return state
