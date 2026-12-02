"""Versioned WorkProducts and O1-visible feedback in a branched episode.

This runtime never modifies Scene/World/Gold. It executes actual Macro
operator chains with the *latest parent Relations*. An upstream correction
invalidates all already-executed descendants and keeps their older reports
in history for causal audit.
"""
from __future__ import annotations

from copy import deepcopy
from environment.trajectory_synthesis.subagent.public_surface import reviewed_public_view
from dataclasses import dataclass

from environment.task_construction.execution.program_ir import Relation
from environment.evidence_intervention.runtime.faults import Fault, relation_rows, run_attempt
from .inspection.state_evidence import PublicEvidenceInspection
from .inspection.state_conflicts import PublicConflictInspection
from environment.trajectory_synthesis.subagent.realize import _fact_index


@dataclass
class Attempt:
    task_id: str
    version: int
    status: str
    product: Relation | None
    available_fields: tuple[str, ...]
    used_parent_versions: dict[str, int]
    runtime: dict
    cost: int = 0


class ExecutionState(PublicEvidenceInspection, PublicConflictInspection):
    def __init__(self, scene: dict, reviewed_reports: dict[str, dict]):
        self.scene = scene
        self.fact_index = _fact_index(scene["world"])
        # Source origins are *metadata only*: only FactRefs literally cited
        # in returned Main-visible Result rows may be mapped to these roots.
        from environment.task_construction.execution.alternative_access import evidence_sources
        self.origin_by_ref = {
            ref: observation["evidence_origin_id"]
            for source in evidence_sources(scene["world"]).values()
            for observation in source.get("observations", [])
            if isinstance(observation.get("evidence_origin_id"), str)
            for ref in observation.get("fact_refs", [])
            if isinstance(ref, str)
        }
        self.tasks = {
            task["task_id"]: task for task in scene["macro_graph"]["tasks"]
        }
        self.reports = reviewed_reports
        self.current: dict[str, Attempt] = {}
        self.attempts: dict[str, list[Attempt]] = {
            tid: [] for tid in self.tasks
        }
        self.public_reports: dict[str, dict] = {}
        self.public_report_rounds: dict[str, int] = {}
        self.cross_source_checks_enabled = False
        self.detected_conflicts: list[dict] = []
        self.total_cost = 0
        self.invalidations: list[dict] = []
        self.revalidations: list[dict] = []
        self._public_conflict_cache = None

    def _dependents(self, task_id: str) -> set[str]:
        affected, queue = set(), [task_id]
        while queue:
            parent = queue.pop(0)
            for task in self.tasks.values():
                tid = task["task_id"]
                if parent in task["depends_on"] and tid not in affected:
                    affected.add(tid)
                    queue.append(tid)
        return affected

    @staticmethod
    def required_parent_fields(task: dict, parent: str) -> set[str]:
        """Back-propagate field liveness through the operator chain.

        A downstream take/project of an *already sorted* relation may need
        only the projected label, not the parent's no-longer-used sort key.
        In contrast, join, filter, sort and aggregation consume additional
        fields even when those fields are absent from the final output.
        """
        parent_idx = task["depends_on"].index(parent)
        # In the frozen Macro IR, external_inputs contains the *actual*
        # upstream program node ID (e.g. "ordered" or "m3_op02").
        # input_schema uses "input_0" only as the typed contract label.
        external = task["external_inputs"][parent_idx]
        declared = set(task["input_schema"]["input_" + str(parent_idx)])
        steps = task["operator_chain"]
        needed = {task["program_node_id"]:
                  set(task["outputs"]["typed_relation"])}
        def add(node, fields):
            needed.setdefault(node, set()).update(fields)
        for step in reversed(steps):
            output_need = needed.get(step["id"], set())
            op = step["op"]
            inputs = step["inputs"]
            if not inputs:
                continue
            if op in {"project", "take", "sort", "filter_eq", "filter_gte",
                      "unique", "compare_fields", "lookup_by_key",
                      "attach_evidence", "derive_comparison",
                      "derive_percentage", "group_count", "count"}:
                used = set(output_need)
                used.update(
                    step[k] for k in ("field", "left_field", "right_field",
                                      "input_key_field")
                    if isinstance(step.get(k), str)
                )
                if op == "sort":
                    used.add(step["field"])
                if op in {"derive_comparison", "derive_percentage"}:
                    used.update((step["left_field"], step["right_field"]))
                if op == "group_count":
                    used.add(step["field"])
                if op == "unique":
                    # A unique operation following project deduplicates
                    # only projected columns, not every original input field.
                    # If unique reads the full external relation directly,
                    # all its columns are semantically relevant.
                    if inputs[0] == external:
                        used.update(declared)
                    else:
                        producer = next(
                            (prior for prior in steps
                             if prior["id"] == inputs[0]),
                            None,
                        )
                        if producer and producer["op"] == "project":
                            used.update(producer["fields"])
                if op == "count":
                    # Count depends on row-set completeness, NOT values of
                    # unrelated columns. rows_complete is checked in usable().
                    used.clear()
                if op == "project":
                    used &= set(step["fields"])
                if op == "lookup_by_key":
                    # New source columns are not inputs; preserve only
                    # existing upstream fields plus the key.
                    used = {step["input_key_field"]} | output_need
                if op == "attach_evidence":
                    used.discard("evidence_refs")
                add(inputs[0], used)
            elif op == "join":
                # Both inputs are needed for the equality predicate; each
                # passes through only its own fields.
                add(inputs[0], output_need | {step["left_on"]})
                add(inputs[1], output_need | {step["right_on"]})
            else:
                # Fail closed for future operators we cannot analyze.
                for dep in inputs:
                    add(dep, declared)
        return needed.get(external, declared) & declared

    def usable(self, task_id: str, *, required: set[str] | None = None) -> bool:
        current = self.current.get(task_id)
        if current is None or current.product is None:
            return False
        if task_id in self.contested_dependents():
            return False
        if current.status in {"missing", "disputed", "stale"} or (
            current.runtime.get("report_fault_kind") == "report_missing"
        ):
            return False
        if current.status == "partial":
            return (
                bool(current.runtime.get("rows_complete", True))
                and required is not None
                and required <= set(current.available_fields)
            )
        return True

    def repair_required(self, task_id: str) -> bool:
        """A partial handoff is repaired only when needed downstream."""
        item = self.current[task_id]
        if item.runtime.get("report_fault_kind") == "report_missing":
            return True
        if item.status != "partial":
            return item.status in {"missing", "disputed", "stale"}
        if task_id == self.scene["macro_graph"]["terminal_task_id"]:
            return not self.usable(
                task_id,
                required=set(self.tasks[task_id]["outputs"]["typed_relation"]),
            )
        for dependent in self.tasks.values():
            if task_id in dependent["depends_on"] and (
                dependent["task_id"] not in self.current
                or self.current[dependent["task_id"]].status == "stale"
            ):
                if not self.usable(
                    task_id,
                    required=self.required_parent_fields(dependent, task_id),
                ):
                    return True
        return False

    def ready(self, task_id: str) -> bool:
        if task_id in self.contested_dependents():
            return False
        task = self.tasks[task_id]
        return all(
            self.usable(parent, required=self.required_parent_fields(
                task, parent,
            )) for parent in task["depends_on"]
        )

    def communicated_product(self, task_id: str) -> Relation | None:
        """Relation actually passed to a downstream Sub-Agent.

        An intentionally fabricated Sub-Agent result can disagree with
        what its own tool really executed. Downstream consumers use the
        communicated value, NEVER a hidden clean executor result.
        """
        item = self.current[task_id]
        if item.runtime.get("report_fault_kind") == "report_missing":
            return None
        delivered = item.runtime.get("communicated_rows")
        if delivered is None:
            return item.product
        if item.product is None:
            raise ValueError("communicated_rows_without_execution")
        return Relation(
            item.product.columns,
            tuple({
                "values": deepcopy(row["values"]),
                "support": tuple(row["source_fact_refs"]),
            } for row in delivered),
        )

    def register(
        self, task_id: str, *, fault: Fault | None = None,
        public_report: dict | None = None,
        acquisition_route: str = "primary",
    ) -> Attempt:
        if task_id not in self.tasks:
            raise KeyError("unknown_runtime_macro")
        task = self.tasks[task_id]
        self._public_conflict_cache = None
        if not self.ready(task_id):
            raise ValueError("execution_requires_valid_parent_fields:" + task_id)
        parents = [self.communicated_product(parent)
                   for parent in task["depends_on"]]
        versions = {
            parent: self.current[parent].version
            for parent in task["depends_on"]
        }
        # Privately read only sources within this task's frozen scope.
        from environment.task_construction.execution.alternative_access import (
            task_for_route, source_bank_for_route, PRIMARY,
        )
        selected_task = task_for_route(self.scene, task, acquisition_route)
        sources = source_bank_for_route(self.scene, task, acquisition_route)
        product, metadata = run_attempt(
            selected_task, parents=parents, sources=sources, fault=fault,
            evidence_index=self.fact_index,
            **({"contextual_report": self.reports.get(task_id)}
               if fault is not None and (fault.atom_kind or "").startswith("contextual_") else {}),
        )
        if acquisition_route != PRIMARY:
            metadata["acquisition_route"] = acquisition_route
            metadata["acquisition_endpoint"] = sources[selected_task["source_ids"][0]]["resource_url"]
        previous = self.current.get(task_id)
        previous_delivered = (
            self.communicated_product(task_id)
            if previous is not None else None
        )
        version = (previous.version + 1 if previous else 1)
        cost = 1 + 2 * len(task["source_ids"])
        attempt = Attempt(
            task_id=task_id, version=version,
            status=metadata["status"], product=product,
            available_fields=tuple(metadata["available_fields"]),
            used_parent_versions=versions, runtime=metadata,
            cost=cost,
        )
        self.current[task_id] = attempt
        self.attempts[task_id].append(attempt)
        self.total_cost += cost
        if previous is not None:
            current_delivered = self.communicated_product(task_id)
            previous_rows = relation_rows(previous_delivered)
            current_rows = relation_rows(current_delivered)
            changed = previous_rows != current_rows
            affected = sorted(self._dependents(task_id))
            if not changed:
                # A disputed but reconfirmed value should NOT cause a
                # cascade of redundant lookups. Preserve prior executed
                # attempts and record semantic equivalence privately.
                self.revalidations.append({
                    "task_id": task_id,
                    "old_version": previous.version,
                    "new_version": version,
                    "downstream_preserved": [
                        child for child in affected
                        if child in self.current
                        and self.current[child].status != "stale"
                    ],
                })
            else:
                for child in affected:
                    existing = self.current.get(child)
                    if existing is not None and existing.status != "stale":
                        existing.status = "stale"
                        self.invalidations.append({
                            "replaced_task": task_id,
                            "stale_task": child,
                            "old_parent_version": previous.version,
                            "new_parent_version": version,
                        })
        if public_report is not None:
            self.public_reports[task_id] = public_report
        return attempt

    def set_public_report(self, task_id: str, report: dict, *,
                          round_number: int | None = None) -> None:
        if task_id not in self.current:
            raise ValueError("report_for_unexecuted_task")
        self._public_conflict_cache = None
        self.public_reports[task_id] = report
        self.public_report_rounds[task_id] = (
            round_number if round_number is not None
            else len(self.public_reports)
        )

    def public_status(self, task_id: str) -> str:
        """The *delivered report* can be partial even when outer done=true."""
        report = self.public_reports.get(task_id)
        if report is None:
            return "not_returned"
        finish = report.get("finish_result")
        if not isinstance(finish, dict):
            return "missing"
        return str(finish.get("status", "unknown"))

    def scheduling_state(self) -> dict:
        self._public_conflict_cache = None
        self._detect_explicit_cross_report_disagreements()
        self._public_conflict_cache = None
        disputed = []
        for tid, item in self.current.items():
            discrepancy = self.visible_discrepancy(tid)
            from .inspection.goal_assessment import nonblocking_report_impact
            nonblocking = nonblocking_report_impact(self, tid) if discrepancy else None
            if discrepancy and item.status == "done" and nonblocking is None:
                # Only goal-relevant or unproven observable contradictions block descendants.
                item.status = "disputed"
                item.runtime["visible_issue"] = discrepancy
            if self.repair_required(tid):
                disputed.append(tid)
        # Include the independent peer as a legal verification alternative
        # instead of serializing every conflict around a single old report.
        for event in self.active_public_conflicts():
            for tid in event["compared_parent_tasks"]:
                if (tid not in disputed and self._conflict_recheck_eligible(event, tid)
                        and self.ready(tid)):
                    disputed.append(tid)
        ready, blocked = [], []
        for tid in self.tasks:
            if tid in self.current:
                continue
            if self.ready(tid):
                ready.append(tid)
            else:
                blocked.append(tid)
        return {
            "repair": disputed,
            "ready": ready,
            "blocked": blocked,
        }

    def effective_answer(self) -> list[dict] | None:
        tid = self.scene["macro_graph"]["terminal_task_id"]
        attempt = self.current.get(tid)
        if attempt is None or attempt.product is None or (
            not self.usable(tid, required=set(
                self.tasks[tid]["outputs"]["typed_relation"]
            ))
        ):
            return None
        return [row["values"] for row in attempt.product.rows]

    def audit(self) -> dict:
        return {
            "attempt_versions": {
                tid: [{
                    "version": a.version,
                    "status": a.status,
                    "used_parent_versions": a.used_parent_versions,
                    "runtime": a.runtime, "cost": a.cost,
                    "rows": relation_rows(a.product),
                } for a in attempts]
                for tid, attempts in self.attempts.items() if attempts
            },
            "invalidations": list(self.invalidations),
            "revalidations": list(self.revalidations),
            "detected_conflicts": list(self.detected_conflicts),
            "public_report_rounds": dict(self.public_report_rounds),
            "total_cost": self.total_cost,
        }


def deterministic_report(
    task: dict, attempt: Attempt, *,
    instruction: str, model_alias: str,
    reviewed: dict | None = None,
) -> dict:
    """Sub-Agent feedback from THIS attempt, never future/clean replay."""
    actual_rows = relation_rows(attempt.product)
    original_rows = (reviewed or {}).get("answer_with_provenance")
    if (reviewed is not None and attempt.status == "done"
            and actual_rows == original_rows):
        # Shared Trusted/Untrusted clean presentation; never sanitize a
        # faulted or adversarially altered report here.
        view = reviewed_public_view(reviewed)
        finish = deepcopy(view["finish_result"])
        narrative = view.get("trace_summary", {}).get("narrative") or (
            finish["summary"]
        )
        mode = "reviewed_clean"
    elif attempt.status == "missing":
        finish = None
        narrative = "The assigned evidence acquisition did not return an inspectable deliverable."
        mode = "executed_missing"
    else:
        from .reporting.surface import render_records, COMPLETE_ROW_PARTIAL_FIELDS
        result = render_records(actual_rows)
        available = ", ".join(attempt.available_fields) or "(none)"
        unresolved = ", ".join(attempt.runtime.get("missing_fields", []))
        summary = (
            "The current investigation returned " +
            str(len(actual_rows)) + " record(s) for " +
            available + "."
        )
        from .reporting.work_evidence import public_work_clauses
        clauses = public_work_clauses(
            attempt.runtime.get("observed_operator_steps", [])
        )
        if clauses:
            summary += " " + " ".join(clauses)
        if (attempt.status == "partial"
                and attempt.runtime.get("delivery_fault_kind") == "field_not_delivered"
                and attempt.runtime.get("rows_complete") is True):
            summary += " " + COMPLETE_ROW_PARTIAL_FIELDS
        if unresolved:
            summary += " Still unresolved: " + unresolved + "."
        finish = {
            "status": attempt.status,
            "result": result,
            "summary": summary,
        }
        narrative = (
            "Inspected assigned source/preceding records and produced "
            "the above field values with the attached evidence references."
        )
        mode = "deterministic_executed"
    return {
        "subtask_index": 0,
        "task_instruction": instruction,
        "model": model_alias,
        "done": True,         # execution terminated, not evidence correctness
        "steps_taken": len(task["operator_chain"]),
        "statistics": {"max_steps": 30},
        "finish_result": finish,
        "trace_summary": narrative,
        "cost": 0.0,          # offline model/tool costs unknown
        "_report_mode": mode, # stripped before Main-visible publication
    }


def public_history_item(result: dict, index: int) -> dict:
    finish = result.get("finish_result") or {}
    return {
        "status": finish.get("status", "missing"),
        "instruction": result["task_instruction"],
        "model": result["model"], "steps_taken": result["steps_taken"],
        "max_steps": result.get("statistics", {}).get("max_steps", 30),
        "cost": result.get("cost", 0.0),
        "result": finish.get("result", ""),
        "summary": finish.get("summary", ""),
        "trace_summary": result.get("trace_summary", ""),
    }
