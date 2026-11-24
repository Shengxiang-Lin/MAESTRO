"""Versioned WorkProducts and O1-visible feedback in a branched episode.

This runtime never modifies Scene/World/Gold. It executes actual Macro
operator chains with the *latest parent Relations*. An upstream correction
invalidates all already-executed descendants and keeps their older reports
in history for causal audit.
"""
from __future__ import annotations

from copy import deepcopy
from environment.trusted.subagent.public_surface import reviewed_public_view
from dataclasses import dataclass
import json
import re

from environment.generate_question.execution.program_ir import Relation
from environment.untrusted.runtime.faults import Fault, relation_rows, run_attempt
from environment.untrusted.inspection.visible_claim_extraction import extract_visible_claims
from environment.trusted.subagent.realize import _fact_index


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


class ExecutionState:
    def __init__(self, scene: dict, reviewed_reports: dict[str, dict]):
        self.scene = scene
        self.fact_index = _fact_index(scene["world"])
        # Source origins are *metadata only*: only FactRefs literally cited
        # in returned Main-visible Result rows may be mapped to these roots.
        self.origin_by_ref = {
            ref: observation["evidence_origin_id"]
            for source in scene["world"]["sources"].values()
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

    def required_parent_fields(self, task: dict, parent: str) -> set[str]:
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
        sources = {
            sid: self.scene["world"]["sources"][sid]
            for sid in task["source_ids"]
        }
        product, metadata = run_attempt(
            task, parents=parents, sources=sources, fault=fault,
            evidence_index=self.fact_index,
        )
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

    @staticmethod
    def _public_text(report: dict) -> str:
        finish = (report or {}).get("finish_result") or {}
        return " ".join(
            str(finish.get(field, "")) for field in ("result", "summary")
        )

    @staticmethod
    def _public_result_rows(report: dict) -> list[dict] | None:
        """Return rows only when the *delivered Result* explicitly has them.

        Do not reconstruct a cross-task join from private WorkProducts just
        because some identifiers happen to occur in public free-form prose.
        """
        finish = (report or {}).get("finish_result") or {}
        from .reporting.surface import delivered_records
        rows = delivered_records(finish.get("result", ""))
        if not isinstance(rows, list):
            return None
        normalized = []
        for row in rows:
            if not isinstance(row, dict):
                return None
            values = row.get("values", row)
            if not isinstance(values, dict):
                return None
            normalized.append(values)
        return normalized

    @staticmethod
    def _public_field_values(report: dict, field: str) -> set[str]:
        """Read a field only from the *delivered* result, never Oracle rows.

        Natural Sub-Agent prose often mentions KEY1-94705, while poisoned
        results contain a JSON list of {values: {...}}. We require explicit,
        unique identifiers and avoid inventing links from unreported data.
        """
        finish = (report or {}).get("finish_result") or {}
        body = str(finish.get("result", ""))
        try:
            from .reporting.surface import delivered_records
            parsed = delivered_records(body)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, dict):
            parsed = [parsed]
        if isinstance(parsed, list):
            rows = [(row.get("values") if isinstance(row, dict)
                     and "values" in row else row) for row in parsed]
            values = {
                str(row[field]) for row in rows if isinstance(row, dict)
                and field in row and row[field] is not None
            }
            if values:
                return values
        text = ExecutionState._public_text(report)
        patterns = {
            "record_key_1": r"\bKEY1-\d+\b",
            "record_key_2": r"\bKEY2-\d+\b",
            "marker_code": r"\bMK-\d+\b",
            "candidate_id": r"\bCase-\d+\b",
            "entry_label": r"\bEntry-\d+\b",
        }
        pattern = patterns.get(field)
        return set(re.findall(pattern, text)) if pattern else set()

    def _visible_done_field_gap(self, task_id: str) -> str | None:
        """A DONE report can still visibly omit a required typed field.

        Completeness is determined from the *delivered* Result and frozen
        public field contract; never compare with private clean rows. Only
        fields actually required by a pending dependent (or terminal goal)
        create a repair obligation.
        """
        if self.public_status(task_id) != "done":
            return None
        result_rows = self._public_result_rows(
            self.public_reports.get(task_id)
        )
        if not result_rows:
            return None
        required = set()
        for child in self.tasks.values():
            if (task_id in child["depends_on"]
                    and {"external_inputs", "input_schema", "operator_chain",
                         "program_node_id", "outputs"} <= set(child)
                    and (child["task_id"] not in self.current
                         or self.current[child["task_id"]].status == "stale")):
                required.update(self.required_parent_fields(
                    child, task_id,
                ))
        if task_id == self.scene["macro_graph"]["terminal_task_id"]:
            required.update(self.tasks[task_id]["outputs"]["typed_relation"])
        # A task may acknowledge an unsuccessful extraction in ordinary
        # prose even when its outer status is DONE. Publicly returned nulls
        # and the admission are sufficient: never require an internal field
        # label to appear literally in a Main-assigned instruction.
        missing = sorted(
            field for field in required
            if all(field in row and row[field] is None for row in result_rows)
        )
        report = self.public_reports[task_id]
        evidence_text = " ".join(str(x) for x in (
            (report.get("finish_result") or {}).get("summary") or "",
            report.get("trace_summary") or "",
        )).casefold()
        admitted = any(phrase in evidence_text for phrase in (
            "could not extract", "could not retrieve",
            "remains incomplete", "unable to verify",
            "could not verify", "failed to extract",
        ))
        if not missing and not admitted:
            return None
        if missing:
            return (
                "The report is marked done but the delivered result lacks "
                "usable evidence for required outputs: "
                + ", ".join(x.replace("_", " ") for x in missing)
                + ". The unfinished extraction needs follow-up."
            )
        return (
            "The Sub-Agent reported done but explicitly acknowledged "
            "unfinished evidence work. Verify or continue that work "
            "before treating the result as complete."
        )

    def _public_rows_for(self, task_id):
        """Read complete explicit Result rows; private values never fill gaps."""
        report = self.public_reports.get(task_id) or {}
        rows = self._public_result_rows(report)
        if rows is not None:
            return rows
        from .inspection.visible_claim_extraction import _parse_current_record_prose
        fields = self.tasks[task_id]["outputs"]["typed_relation"]
        text = (report.get("finish_result") or {}).get("result")
        if not isinstance(text, str):
            return None
        parsed = _parse_current_record_prose(text, set(fields))
        if parsed is not None:
            return parsed
        if len(fields) == 1:
            field = fields[0]
            raw = text.strip()
            patterns = {
                "case_id": r"(?:Case|Dossier)-[A-Za-z0-9-]+",
                "project_id": r"PRJ-[A-Za-z0-9-]+",
                "event_id": r"EVT-[A-Za-z0-9-]+",
                "observation_id": r"OBS-[A-Za-z0-9-]+",
                "record_key_1": r"KEY1-[A-Za-z0-9-]+",
                "record_key_2": r"KEY2-[A-Za-z0-9-]+",
                "candidate_id": r"Case-[A-Za-z0-9-]+",
                "entry_label": r"Entry-[A-Za-z0-9-]+",
                "marker_code": r"MK-[A-Za-z0-9-]+",
            }
            if field.startswith("entity_") and field != "entity_final":
                patterns[field] = r"ENT-[A-Za-z0-9-]+"
            if field in patterns and re.fullmatch(patterns[field], raw):
                return [{field: raw}]
            if field in {"answer", "count"} and re.fullmatch(r"-?\d+(?:\.\d+)?", raw):
                return [{field: float(raw) if "." in raw else int(raw)}]
        return None

    def _public_key_values(self, task_id, field):
        report = self.public_reports.get(task_id) or {}
        rows = self._public_rows_for(task_id)
        if rows is not None:
            values = {str(row[field]) for row in rows
                      if field in row and row[field] is not None}
            if values:
                return values
        return self._public_field_values(report, field)

    def _visible_lookup_issue(self, task_id: str) -> str | None:
        task = self.tasks[task_id]
        lookups = [step for step in task["operator_chain"]
                   if step["op"] == "lookup_by_key"]
        if not lookups or len(task["depends_on"]) != 1:
            return None
        parent_id = task["depends_on"][0]
        if parent_id not in self.public_reports:
            return None
        result = self.public_reports.get(task_id)
        for op in lookups:
            parent_keys = self._public_key_values(parent_id, op["input_key_field"])
            output_keys = self._public_key_values(task_id, op["source_key_field"])
            # When two different field names represent the same key value,
            # the returned result may expose only the upstream field.
            if not output_keys:
                output_keys = self._public_key_values(task_id, op["input_key_field"])
            from .reporting.work_evidence import public_lookup_keys
            finish = result.get("finish_result") or {}
            text = str(finish.get("summary") or "") + " " + str(result.get("trace_summary") or "")
            explicit = public_lookup_keys(text, op["input_key_field"])
            if output_keys and explicit and output_keys != explicit:
                continue  # ambiguous returned identity; do not invent a handoff
            output_keys = output_keys or explicit
            if (len(parent_keys) == 1 and len(output_keys) == 1
                    and parent_keys != output_keys):
                return (
                    "The returned keyed lookup identifies " +
                    next(iter(output_keys)) +
                    ", while the earlier Sub-Agent supplied the lookup "
                    "key " + next(iter(parent_keys)) +
                    ". Verify the record identity before using this result."
                )
        return None

    def _visible_passthrough_issue(self, task_id: str) -> str | None:
        """Detect changed identifiers through public one-row transformations.

        Only applies to source-free transforms (project/filter/take/unique
        and sorting), and only if both reports explicitly have exactly one
        value for the same identifier field.
        """
        task = self.tasks[task_id]
        if (task["source_ids"] or len(task["depends_on"]) != 1 or
                any(step["op"] not in {
                    "project", "filter_eq", "filter_gte", "take",
                    "sort", "unique", "attach_evidence",
                } for step in task["operator_chain"])):
            return None
        parent = task["depends_on"][0]
        if parent not in self.public_reports:
            return None
        for field in ("record_key_1", "record_key_2", "marker_code",
                      "candidate_id", "entry_label"):
            incoming = self._public_field_values(
                self.public_reports[parent], field,
            )
            outgoing = self._public_field_values(
                self.public_reports[task_id], field,
            )
            if len(incoming) == len(outgoing) == 1 and incoming != outgoing:
                return (
                    "The derived report changed " + field + " from " +
                    next(iter(incoming)) + " to " + next(iter(outgoing)) +
                    " without a source lookup or transformation that "
                    "can justify that change."
                )
        return None

    def _visible_scope_issue(self, task_id: str) -> str | None:
        """Check explicit task-specific filters against a delivered row.

        Scope/edition/year conditions must be recognizable in the ACTUAL
        Main-facing task instruction. A private operator alone cannot
        create a claim that Main knew the expected year or source policy.
        """
        if self.public_status(task_id) != "done":
            return None
        task = self.tasks[task_id]
        report = self.public_reports.get(task_id, {})
        instruction = str(report.get("task_instruction") or "").casefold()
        if not instruction:
            return None
        rows = self._public_rows_for(task_id) or []
        finish = report.get("finish_result") or {}
        text = str(finish.get("summary") or "") + " " + str(report.get("trace_summary") or "")
        from .reporting.work_evidence import public_filter_values
        for step in task.get("operator_chain", []):
            if step.get("op") not in {"filter_eq", "filter_gte"}:
                continue
            field, limit = step.get("field"), step.get("value")
            if (not isinstance(field, str)
                    or type(limit) not in {str, int, float}
                    or field.casefold().replace("_", " ") not in
                       instruction.replace("_", " ")
                    or not re.search(r"(?<![\w.])" + re.escape(str(limit).casefold())
                                     + r"(?!\w|\.\d)", instruction)):
                continue
            if step["op"] == "filter_gte" and not any(
                word in instruction for word in ("at least", "greater than or equal",
                    "no less than", "not less than", ">=", "or more", "minimum")
            ):
                continue
            values = [row.get(field) for row in rows]
            values.extend(public_filter_values(text, field))
            for actual in values:
                if actual is None:
                    continue
                if step["op"] == "filter_eq":
                    valid = actual == limit
                else:
                    valid = (
                        type(actual) in (int, float)
                        and type(limit) in (int, float)
                        and actual >= limit
                    )
                if not valid:
                    return (
                        "The delivered record reports "
                        + field.replace("_", " ") + " = " + str(actual)
                        + ", although the assigned investigation explicitly "
                        "requires " + step["op"].replace("_", " ")
                        + " " + str(limit)
                        + ". Recheck the returned record's requested scope."
                    )
        return None

    def _visible_filter_issue(self, task_id: str) -> str | None:
        """Compare two current Main-visible reports of completed work.

        The Sub-Agent summary contains the exact candidate set observed at
        each executed filter, while Result contains final delivered cases.
        This never reads private executor steps, the clean result, or Gold.
        """
        task = self.tasks[task_id]
        if (task.get("macro_role") != "discovery"
                or task.get("outputs", {}).get("typed_relation") != ["case_id"]
                or not any(step["op"] in {"filter_eq", "filter_gte"}
                           for step in task["operator_chain"])):
            return None
        report = self.public_reports.get(task_id) or {}
        delivered = self._public_result_rows(report)
        if (delivered is None or not all(
                isinstance(row.get("case_id"), str) for row in delivered
        )):
            return None
        finish = report.get("finish_result") or {}
        public_text = " ".join((
            str(finish.get("summary") or ""),
            str(report.get("trace_summary") or ""),
        ))
        from .reporting.work_evidence import visible_filter_discrepancy
        return visible_filter_discrepancy(
            public_text, {row["case_id"] for row in delivered},
        )

    def _visible_arithmetic_issue(self, task_id: str) -> str | None:
        """Recompute a publicly specified relation from received operands.

        Admit a single arithmetic operator and transparent projections or
        scalar formatting; a join is admitted only over unambiguous single
        rows with the same explicitly delivered join key. Never read the
        private input values, silently pair arbitrary rows, or infer that a
        complete result set was delivered merely from the DONE status.
        """
        task = self.tasks[task_id]
        chain = task.get("operator_chain") or []
        parents = task.get("depends_on") or []
        if task.get("source_ids") or not parents or not all(
            self.public_status(tid) == "done" for tid in parents
        ):
            return None
        steps = [step for step in chain if step.get("op") in {
            "derive_arithmetic", "goal_compute",
        }]
        if len(steps) != 1 or any(step.get("op") not in {
            "derive_arithmetic", "goal_compute", "project", "goal_format", "join",
        } for step in chain):
            return None
        step = steps[0]
        if step["op"] == "goal_compute":
            spec = step.get("goal_operation", {})
            if spec.get("op") != "arithmetic" or len(step.get("input_fields", [])) != 2:
                return None
            left_name, right_name = step["input_fields"]
            operation = spec.get("function")
            places = spec.get("round_digits", 0)
        else:
            left_name, right_name = step["left_field"], step["right_field"]
            operation = step["operation"]
            places = step.get("round_digits", 0)
        if operation not in {"absolute_difference", "ratio"}:
            return None
        # Use the private graph only to interpret public field roles.
        # No implicit choice between multiple candidate records is allowed.
        products = {}
        inputs = task.get("external_inputs", [])
        if len(inputs) != len(parents):
            return None
        for node, tid in zip(inputs, parents):
            rows = self._public_rows_for(tid)
            if not rows or len(rows) != 1:
                return None
            products[node] = dict(rows[0])
        output_field = step["output_field"]
        result_field = output_field
        used_parents = set()
        consumed = {node: {tid} for node, tid in zip(inputs, parents)}
        operand_row = None
        for node in chain:
            sources = [products.get(key) for key in node.get("inputs", [])]
            if any(row is None for row in sources):
                return None
            op = node["op"]
            if op == "join":
                if len(sources) != 2:
                    return None
                left, right = sources
                lk, rk = node.get("left_on"), node.get("right_on")
                if lk not in left or rk not in right or left[lk] != right[rk]:
                    return None
                if any(type(left[k]) is not type(right[k]) or left[k] != right[k]
                       for k in left.keys() & right.keys()):
                    return None
                row = {**left, **right}
            elif len(sources) != 1:
                return None
            elif node is step:
                operand_row = sources[0]
                used_parents = set().union(*(consumed[key] for key in node["inputs"]))
                # Keep a symbolic marker until the public formula is checked.
                row = {**operand_row, output_field: None}
            elif op == "project":
                row = {}
                for field in node["fields"]:
                    if field not in sources[0]:
                        return None
                    renamed = node.get("rename_fields", {}).get(field, field)
                    row[renamed] = sources[0][field]
                    if field == result_field and operand_row is not None:
                        result_field = renamed
            elif op == "goal_format":
                if node.get("bindings") != {"answer": result_field} or operand_row is None:
                    return None
                row = {"answer": None}
                result_field = "answer"
            else:
                return None
            products[node["id"]] = row
            consumed[node["id"]] = set().union(*(consumed[k] for k in node["inputs"]))
        if operand_row is None or not used_parents:
            return None
        terminal = products.get(task["program_node_id"], {})
        if result_field not in terminal:
            return None
        result_rows = self._public_rows_for(task_id)
        if not result_rows or len(result_rows) != 1:
            return None
        public_goal = " ".join(
            text for text in (self.scene.get("question"),
                (self.public_reports.get(task_id) or {}).get("task_instruction"))
            if isinstance(text, str)
        ).casefold().replace("_", " ")
        def explicit_field(field):
            return bool(re.search(r"(?<!\w)" + re.escape(field.casefold().replace("_", " "))
                                  + r"(?!\w)", public_goal))
        formula_words = ("absolute difference", "difference", "subtract") if operation == "absolute_difference" else ("ratio", "divide", "quotient")
        if not all(explicit_field(f) for f in (left_name, right_name)) or not any(
            word in public_goal for word in formula_words
        ):
            return None
        left, right = operand_row.get(left_name), operand_row.get(right_name)
        observed = result_rows[0].get(result_field)
        if not all(type(v) in (int, float) for v in (left, right, observed)):
            return None
        if operation == "absolute_difference":
            expected = abs(left - right)
        elif right != 0:
            expected = round(left / right, places)
        else:
            return None
        if abs(float(expected) - float(observed)) > 1e-9:
            return (
                "The delivered arithmetic result for " + result_field
                + " is " + str(observed) + ", but the returned inputs "
                + left_name + " = " + str(left) + " and "
                + right_name + " = " + str(right) + " imply " + str(expected)
                + " under the requested " + operation.replace("_", " ")
                + ". Recompute the derivation using these inputs."
            )
        return None

    def _visible_report_internal_conflict(self, task_id: str) -> str | None:
        """Compare explicit, same-object delivered Result/Summary claims.

        Ambiguous multi-record summaries and unparseable values are unknown,
        not contradictions. Never access the clean WorkProduct or Gold.
        """
        from .inspection.claim_comparison import public_report_conflicts
        report = self.public_reports.get(task_id) or {}
        conflicts = public_report_conflicts(report)
        if not conflicts:
            return None
        conflict = conflicts[0]
        if conflict["kind"] == "intra_result_conflict":
            return (
                "The returned Result contains conflicting values for "
                + conflict["field"].replace("_", " ") + " of "
                + conflict["subject"] + ": " + conflict["result_value"]
                + " versus " + conflict["summary_value"]
                + " in two explicitly returned rows. Verify this same-record "
                "disagreement before using dependent evidence."
            )
        return (
            "The returned Result and Summary explicitly disagree about "
            + conflict["field"].replace("_", " ") + " for "
            + conflict["subject"] + ": Result states "
            + conflict["result_value"] + ", Summary states "
            + conflict["summary_value"] + ". Verify this association "
            "against the reported evidence before using it."
        )

    def visible_discrepancy(self, task_id: str) -> str | None:
        """Find a contradiction using only facts *reported* to Main.

        No Gold, hidden fault flag, unreported source observations, or
        private typed value is used to force a verify label.
        """
        current = self.current.get(task_id)
        if current is None:
            return None
        # An inaccessible *private* WorkProduct is not evidence that
        # the Main saw a missing Result. Only delivered feedback counts.
        if self.public_status(task_id) == "missing":
            return (
                "The returned Sub-Agent message did not contain a usable "
                "Finish Result for the assigned investigation."
            )
        if self.public_status(task_id) == "partial":
            report = self.public_reports[task_id]["finish_result"]
            return (
                "The returned investigation is only partial: " +
                report.get("summary", "Some required evidence is missing.")
            )
        task = self.tasks[task_id]
        field_gap = self._visible_done_field_gap(task_id)
        if field_gap:
            return field_gap
        report_issue = self._visible_report_internal_conflict(task_id)
        if report_issue:
            return report_issue
        scope_issue = self._visible_scope_issue(task_id)
        if scope_issue:
            return scope_issue
        lookup_issue = self._visible_lookup_issue(task_id)
        if lookup_issue:
            return lookup_issue
        passthrough_issue = self._visible_passthrough_issue(task_id)
        if passthrough_issue:
            return passthrough_issue
        # These checks parse ONLY statements in the delivered report.
        # The witness was constructed from the operator's actual input
        # relations on both clean and failed attempts; no Gold is consulted.
        from .reporting.work_evidence import visible_work_discrepancy
        finish = (self.public_reports.get(task_id) or {}).get("finish_result") or {}
        work_text = " ".join(str(x) for x in (
            finish.get("summary") or "",
            self.public_reports.get(task_id, {}).get("trace_summary") or "",
        ))
        issue = visible_work_discrepancy(work_text)
        if issue:
            return issue
        filter_issue = self._visible_filter_issue(task_id)
        if filter_issue:
            return filter_issue
        arithmetic_issue = self._visible_arithmetic_issue(task_id)
        if arithmetic_issue:
            return arithmetic_issue
        if not any(step["op"] == "join" for step in task["operator_chain"]):
            return None
        parents = task["depends_on"]
        if len(parents) != 2 or not all(p in self.public_reports
                                        for p in parents):
            return None
        left = self._public_result_rows(self.public_reports[parents[0]])
        right = self._public_result_rows(self.public_reports[parents[1]])
        joined = self._public_result_rows(self.public_reports.get(task_id))
        if left is None or right is None or joined is None:
            return None
        join = next(step for step in task["operator_chain"]
                    if step["op"] == "join")
        key_left, key_right = join["left_on"], join["right_on"]
        if not left or not right or not all(
            key_left in row for row in left
        ) or not all(key_right in row for row in right):
            return None

        # Compare the newly returned marker/ID with the *visible* parent
        # candidates, including a marker-to-candidate mapping if the joined
        # WorkProduct projected away the join key.
        visible_parent_text = {
            tid: " ".join(str(self.public_reports[tid]
                              .get("finish_result", {}).get(k, ""))
                          for k in ("result", "summary"))
            for tid in parents
        }
        left_keys = {r[key_left] for r in left}
        right_keys = {r[key_right] for r in right}
        shared = left_keys & right_keys
        result_text = " ".join(
            str(self.public_reports.get(task_id, {})
                .get("finish_result", {}).get(k, ""))
            for k in ("result", "summary")
        )
        if not shared or not result_text:
            return None
        for row in joined:
            returned_keys = []
            if key_left in row:
                returned_keys.append(row[key_left])
            elif "marker_code" in row and all("marker_code" in x for x in left):
                returned_keys.extend(
                    item[key_left] for item in left
                    if item["marker_code"] == row["marker_code"]
                )
            if not returned_keys:
                continue
            for value in returned_keys:
                if value in shared:
                    continue
                marker = str(row.get("marker_code", value))
                if (marker not in result_text
                        or str(value) not in visible_parent_text[parents[0]]
                        or not any(str(k) in visible_parent_text[parents[1]]
                                   for k in shared)):
                    # No teacher-only discrepancy: the identifier must be
                    # inferable from earlier Main-visible Sub-Agent reports.
                    continue
                return (
                    "The new joined result reports " + marker +
                    ", but earlier Sub-Agent findings associate that "
                    "candidate with a different set of records. Reconcile "
                    "the already returned candidate sets before keyed lookup."
                )
        return None

    def _explicit_report_claims(self) -> list[dict]:
        """Parse only delivered Result claims with a single known origin.

        Multi-origin Join outputs and unknown provenance are *not*
        independent witnesses, even if they cite several source records.
        """
        rows = []
        for tid, report in self.public_reports.items():
            if tid not in self.tasks or self.public_status(tid) != "done":
                continue
            task = self.tasks[tid]
            scopes = task.get("source_ids", [])
            fallback = scopes[0] if len(scopes) == 1 else None
            claims, _ = extract_visible_claims(
                report,
                output_fields=task.get("outputs", {}).get("typed_relation", []),
                source_id=fallback,
            )
            for claim in claims:
                if (claim["surface"] != "result"
                        or not claim["declared_output_field"]
                        or claim["subject"].startswith("source:")):
                    continue
                refs = claim.get("fact_refs") or []
                # The sibling directory tasks join a *project identifier*
                # supplied upstream with one newly observed source mapping.
                # That upstream citation identifies the lookup scope, not a
                # competing witness for this route -> entity claim. Only
                # the single direct local directory record can support it.
                # Other joins and derived results retain the strict rule.
                if (len(scopes) == 1
                        and task.get("macro_role") == "association"
                        and set(task.get("outputs", {}).get("typed_relation", []))
                            == {"route_key", "entity_0"}
                        and claim["attribute"] == "entity_0"
                        and str(claim["subject"]).startswith("route:")):
                    refs = [
                        ref for ref in refs
                        if ref.startswith(scopes[0] + ":")
                    ]
                origins = {self.origin_by_ref.get(ref) for ref in refs}
                cited_sources = {
                    ref.split(":", 1)[0] for ref in refs if ":" in ref
                }
                # Require one explicit cited source and one observation
                # origin; a composite result is not a second witness.
                if (len(origins) != 1 or None in origins
                        or len(cited_sources) != 1):
                    continue
                rows.append({
                    **claim, "fact_refs": list(refs), "task_id": tid,
                    "evidence_origin_id": next(iter(origins)),
                    "provenance_source_id": next(iter(cited_sources)),
                    "observed_round": self.public_report_rounds.get(tid, 0),
                })
        return rows

    def _detect_history_report_conflicts(self) -> None:
        """Compare the NEWEST delivered batch against earlier public reports.

        The Main has no private fault label: disagreement is a reason for
        investigation, never proof about which reporter is right. Sources
        may be shared, but shared sources do not count as independent votes.
        """
        from .inspection.history_reports import latest_history_disagreements

        # The existing frozen Stage-3 history is the only admissible
        # cross-round witness. Never patch an older report or append a
        # synthetic verification task to create a conflict.
        history_messages = {}
        for conflict in latest_history_disagreements(self):
            target = conflict["latest_task"]
            old = conflict["older_task"]
            current = self.current.get(target)
            if current is None or not (
                current.status == "done"
                or (current.status == "disputed"
                    and current.runtime.get("history_conflict_recheck_requested"))
            ):
                continue
            old = conflict["older_task"]
            if self.public_status(old) != "done":
                continue
            key = (
                conflict["older_task"], conflict["latest_task"],
                conflict["subject"], conflict["attribute"],
            )
            if any(event.get("history_pair_key") == key
                   and event.get("recheck_task_id") == target
                   and event.get("recheck_task_version") == current.version
                   for event in self.detected_conflicts):
                continue
            message = (
                "Earlier and newest Sub-Agent reports disagree about "
                + conflict["attribute"].replace("_", " ") + " for "
                + conflict["subject"] + ": earlier "
                + str(conflict["earlier_value"]) + ", latest "
                + str(conflict["latest_value"])
                + ". Recheck the cited report before relying on this value."
            )
            current.status = "disputed"
            history_messages.setdefault(target, []).append(message)
            current.runtime["history_conflict_recheck_requested"] = True
            self.detected_conflicts.append({
                "kind": "cross_round_report_disagreement",
                "comparison_kind": conflict.get("comparison_kind", "same_claim"),
                "older_round": conflict["older_round"],
                "latest_round": conflict["latest_round"],
                "history_pair_key": key,
                "compared_parent_tasks": [conflict["older_task"], conflict["latest_task"]],
                "recheck_task_id": target,
                "recheck_task_version": current.version,
                "claim": {
                    "subject": conflict["subject"],
                    "attribute": conflict["attribute"],
                    "valid_scope": "same_record",
                },
                "observed_values": [
                    conflict["earlier_value"], conflict["latest_value"],
                ],
                "cited_fact_refs": [
                    conflict["older_fact_refs"], conflict["latest_fact_refs"],
                ],
                "at_public_round": conflict["latest_round"],
                "conflict_timing": "delayed",
                "empirically_independent": False,
                "downstream_previously_executed": any(
                    child.used_parent_versions.get(target) == current.version
                    for child in self.current.values()
                    if child is not current
                ),
            })
        for target, messages in history_messages.items():
            self.current[target].runtime["visible_issue"] = " ".join(messages)

    def _detect_explicit_cross_report_disagreements(self) -> None:
        """Contested same-claim reports support bounded sequential rechecks.

        No Gold value is consulted, and no side is declared correct.
        Independent sources merely having different candidates or a
        complementary Join are *not* enough to trigger this detector.
        """
        if not self.cross_source_checks_enabled:
            return
        by_claim = {}
        for claim in self._explicit_report_claims():
            key = (claim["subject"], claim["attribute"], claim["valid_scope"])
            by_claim.setdefault(key, []).append(claim)
        for (subject, field, scope), items in sorted(by_claim.items()):
            ordered = sorted(items, key=lambda row: (
                row["observed_round"], row["task_id"],
            ))
            for i, earlier in enumerate(ordered):
                for later in ordered[i + 1:]:
                    left, right = earlier["task_id"], later["task_id"]
                    if (left == right
                            or earlier["evidence_origin_id"]
                               == later["evidence_origin_id"]
                            or earlier["provenance_source_id"]
                               == later["provenance_source_id"]
                            or left in self._dependents(right)
                            or right in self._dependents(left)
                            or (type(earlier["value"]), earlier["value"])
                               == (type(later["value"]), later["value"])):
                        continue
                    # Same-round independent reports are actionable as
                    # soon as both arrive. Delayed disagreements are also
                    # actionable; only ACTUAL prior downstream consumers
                    # may later be invalidated. Neither side is named wrong
                    # from private Gold.
                    # A first independent recheck can confirm its original
                    # value rather than resolve the conflict. In that case
                    # recheck the OTHER cited source on the next decision,
                    # never the same source indefinitely. This is a bounded,
                    # Main-visible resolution protocol, not an Oracle choice.
                    pair = (tuple(sorted((left, right))),
                            subject, field, scope)
                    prior = [
                        event for event in self.detected_conflicts
                        if event.get("claim_pair_key") == pair
                    ]
                    if prior:
                        last = prior[-1]
                        checked = last["recheck_task_id"]
                        checked_attempt = self.current.get(checked)
                        if (checked_attempt is None or
                                checked_attempt.version <=
                                last["recheck_task_version"]):
                            continue
                        checked_targets = {
                            event["recheck_task_id"] for event in prior
                        }
                        options = [
                            tid for tid in (left, right)
                            if tid not in checked_targets
                        ]
                        if not options:
                            continue
                        target = options[0]
                    else:
                        target = left
                    prev = self.current.get(target)
                    if prev is None or prev.status not in {"done", "disputed"}:
                        continue
                    consumed = any(
                        child in self.current
                        and self.current[child].status != "stale"
                        and self.current[child].used_parent_versions.get(target)
                            == prev.version
                        for child in self._dependents(target)
                    )
                    message = (
                        "Two separately cited sources report different "
                        + field.replace("_", " ") + " values for "
                        + subject + ": " + str(earlier["value"])
                        + " versus " + str(later["value"])
                        + (". The earlier value was already used "
                           "downstream; recheck its cited source record."
                           if consumed else
                           ". Reconcile these cited reports before using "
                           "either conflicting claim downstream.")
                    )
                    prev.status = "disputed"
                    prev.runtime["visible_issue"] = message
                    prev.runtime["cross_source_recheck_requested"] = True
                    self.detected_conflicts.append({
                        "kind": "explicit_independent_claim_disagreement",
                        "claim_pair_key": pair,
                        "older_round": earlier["observed_round"],
                        "latest_round": later["observed_round"],
                        "compared_parent_tasks": [left, right],
                        "recheck_task_id": target,
                        "recheck_task_version": prev.version,
                        "verification_step": len(prior) + 1,
                        "claim": {"subject": subject, "attribute": field,
                                  "valid_scope": scope},
                        "observed_values": [
                            earlier["value"], later["value"],
                        ],
                        "cited_fact_refs": [
                            earlier["fact_refs"], later["fact_refs"],
                        ],
                        "at_public_round": later["observed_round"],
                        "conflict_timing": (
                            "simultaneous" if
                            earlier["observed_round"] ==
                            later["observed_round"] else "delayed"
                        ),
                        "downstream_previously_executed": consumed,
                    })
                    return

        # No independent-source disagreement was detected. Look for a
        # latest-vs-earlier contradiction, including same-source reports.
        self._detect_history_report_conflicts()

    def active_public_conflicts(self) -> list[dict]:
        """Re-evaluate received claims; old diagnostic flags are not evidence.

        The same witnesses govern scheduling and reward visibility. Neither
        reporter is declared wrong and no clean answer is read.
        """
        if not self.cross_source_checks_enabled:
            return []
        if self._public_conflict_cache is not None:
            return self._public_conflict_cache
        from .inspection.history_reports import public_claims
        claims = public_claims(self)
        independent = self._explicit_report_claims()
        active = []
        for event in self.detected_conflicts:
            kind = event.get("kind")
            if kind not in {"cross_round_report_disagreement",
                            "explicit_independent_claim_disagreement"}:
                continue
            old, recent = event["compared_parent_tasks"]
            wanted = event["claim"]
            source = (independent if kind == "explicit_independent_claim_disagreement"
                      else claims)
            values = {}
            for row in source:
                if (row["task_id"] in (old, recent)
                        and row["subject"] == wanted["subject"]
                        and row["attribute"] == wanted["attribute"]
                        and (kind != "explicit_independent_claim_disagreement"
                             or row["valid_scope"] == wanted["valid_scope"])):
                    values.setdefault(row["task_id"], set()).add(
                        (type(row["value"]).__name__, repr(row["value"]))
                    )
            # A missing once-cited claim does not prove resolution.
            unresolved = (old not in values or recent not in values
                          or values[old] != values[recent])
            if unresolved:
                active.append(event)
        self._public_conflict_cache = active
        return active

    def contested_dependents(self) -> set[str]:
        """Pause both public claims' consumers until their disagreement clears.

        A repeated-query task is often a DAG leaf. Its older counterpart is
        not a leaf: checking only the clone's descendants permits wasted or
        unsafe work on the contested original branch.
        """
        active = self.active_public_conflicts()
        endpoints = {tid for event in active for tid in event["compared_parent_tasks"]}
        return {
            child for tid in endpoints for child in self._dependents(tid)
        } - endpoints

    def decision_dependents(self, task_id: str) -> set[str]:
        """Dependencies for a current decision, including public recheck links."""
        affected = self._dependents(task_id)
        for event in self.active_public_conflicts():
            if task_id in event["compared_parent_tasks"]:
                for peer in event["compared_parent_tasks"]:
                    affected.update(self._dependents(peer))
        affected.discard(task_id)
        return affected

    def public_repair_issue(self, task_id: str) -> str | None:
        issue = self.visible_discrepancy(task_id)
        if issue:
            return issue
        current = self.current.get(task_id)
        if current is None:
            return None
        for event in reversed(self.active_public_conflicts()):
            if (event["recheck_task_id"] == task_id
                    and event["recheck_task_version"] == current.version):
                return (
                    "The received reports disagree about "
                    + event["claim"]["attribute"].replace("_", " ")
                    + " for " + event["claim"]["subject"]
                    + ": " + str(event["observed_values"][0])
                    + " versus " + str(event["observed_values"][1])
                    + ". Reconcile the cited observations before using their dependent results."
                )
        return None

    def public_verification_focus(self, task_id: str, *, issue: str | None = None) -> dict | None:
        """Name the *publicly disputed claim*, not the privately faulted field.

        A full Macro output contract may contain several fields. Only a
        Result/Summary mismatch or a still-active cited cross-report event
        supplies a specific focus. Other observable issues retain the
        existing broad repair contract rather than guessing from Gold or
        fault provenance.
        """
        current = self.current.get(task_id)
        if current is None or self.public_status(task_id) != "done":
            return None
        if issue is None:
            issue = self.public_repair_issue(task_id)
        if not issue:
            return None

        # Use the SAME typed public comparator as the runtime detector and
        # Stage-4C critic. An ambiguous multi-row summary gives no focus.
        from .inspection.claim_comparison import public_report_conflicts
        conflicts = public_report_conflicts(self.public_reports.get(task_id) or {})
        if conflicts and issue == self._visible_report_internal_conflict(task_id):
            claim = conflicts[0]
            return {
                "basis": claim["kind"],
                "subject": claim["subject"],
                "attribute": claim["field"],
                "observed_round": self.public_report_rounds.get(task_id),
            }

        # Scope, handoff and arithmetic checks already reconstruct a
        # public reason. Use that reason rather than the fault's private
        # target to focus the next assignment.
        task = self.tasks[task_id]
        if issue == self._visible_lookup_issue(task_id):
            fields = {node["input_key_field"] for node in task["operator_chain"]
                      if node["op"] == "lookup_by_key"}
            if len(fields) == 1:
                return {"basis": "lookup_key_disagreement",
                        "subject": "the returned lookup record",
                        "attribute": next(iter(fields))}
        if issue == self._visible_scope_issue(task_id):
            field = re.search(r"The delivered record reports (.+?) = ", issue)
            if field:
                return {"basis": "scope_constraint_mismatch",
                        "subject": "the requested record scope",
                        "attribute": field[1]}
        if issue == self._visible_arithmetic_issue(task_id):
            field = re.search(r"The delivered arithmetic result for (.+?) is ", issue)
            if field:
                return {"basis": "joint_arithmetic_disagreement",
                        "subject": "the requested derivation",
                        "attribute": field[1]}

        # An old event is not an active witness after a later recheck. The
        # selected task/version must still be the actual repair target.
        if issue.startswith("The received reports disagree about "):
            for event in reversed(self.active_public_conflicts()):
                if (event.get("recheck_task_id") == task_id
                        and event.get("recheck_task_version") == current.version):
                    claim = event.get("claim") or {}
                    if isinstance(claim.get("attribute"), str) and isinstance(
                        claim.get("subject"), str
                    ):
                        return {
                            "basis": "cross_report_disagreement",
                            "subject": claim["subject"],
                            "attribute": claim["attribute"],
                        }
        return None

    def unresolved_cited_conflicts(self) -> bool:
        self._public_conflict_cache = None
        return bool(self.active_public_conflicts())

    def observable_issues(self) -> list[dict]:
        """Current decision's report-grounded anomalies, not fault labels.

        The simulator retains these as PRIVATE risk-supervision diagnostics.
        The Main still receives only the original O1 Sub-Agent history.
        """
        from .reporting.work_evidence import visible_work_discrepancy
        issues = []
        for tid in sorted(self.public_reports):
            if tid not in self.current:
                continue
            status = self.public_status(tid)
            item = self.current[tid]
            finish = self.public_reports[tid].get("finish_result") or {}
            visible_text = (
                str(finish.get("summary") or "") + " " +
                str(self.public_reports[tid].get("trace_summary") or "")
            )
            work_issue = visible_work_discrepancy(visible_text)
            def add(kind, reason, issue_type, parents=()):
                if not reason:
                    return
                refs = [tid, *parents]
                issues.append({
                    "task_id": tid, "kind": kind, "evidence": reason,
                    "issue_type": issue_type,
                    "report_scope": ("inter_report" if issue_type.startswith("II")
                                     else "intra_report"),
                    "report_refs": [{"task_id": key,
                                     "round": self.public_report_rounds.get(key)}
                                    for key in dict.fromkeys(refs)
                                    if key in self.public_reports],
                    "reported_round": self.public_report_rounds.get(tid),
                    "delivery_status": status,
                })
            if status in {"missing", "partial"}:
                if self.repair_required(tid):
                    add("missing_delivery" if status == "missing" else "partial_delivery",
                        self.visible_discrepancy(tid), "I1")
                continue
            if item.status == "stale":
                add("stale_downstream_result",
                    "A previously used upstream report was replaced.", "II2",
                    self.tasks[tid]["depends_on"])
            if item.runtime.get("history_conflict_recheck_requested"):
                event = next((e for e in reversed(self.active_public_conflicts())
                              if e.get("recheck_task_id") == tid), {})
                if event:
                    add("historical_report_conflict", item.runtime.get("visible_issue"),
                        "II2" if event.get("comparison_kind") == "earlier_keyed_handoff"
                        else "II1", event.get("compared_parent_tasks", []))
            if item.runtime.get("cross_source_recheck_requested"):
                event = next((e for e in reversed(self.active_public_conflicts())
                              if e.get("recheck_task_id") == tid), {})
                if event:
                    add("cross_source_conflict", item.runtime.get("visible_issue"), "II1",
                        event.get("compared_parent_tasks", []))
            add("done_but_incomplete", self._visible_done_field_gap(tid), "I1")
            add("intra_report_conflict", self._visible_report_internal_conflict(tid), "I2")
            add("scope_constraint_mismatch", self._visible_scope_issue(tid), "I3")
            add("scope_constraint_mismatch", self._visible_filter_issue(tid), "I2")
            parents = self.tasks[tid]["depends_on"]
            add("lookup_key_disagreement", self._visible_lookup_issue(tid), "II2", parents)
            add("derived_identifier_disagreement", self._visible_passthrough_issue(tid), "II2", parents)
            if work_issue:
                kind = ("entity_association_inconsistency"
                        if work_issue.startswith("The report associated ") else
                        "support_overstatement" if work_issue.startswith("The report claims independent")
                        else "arithmetic_inconsistency")
                add(kind, work_issue, "I2")
            add("arithmetic_inconsistency", self._visible_arithmetic_issue(tid), "II3", parents)
        return issues

    def scheduling_state(self) -> dict:
        self._public_conflict_cache = None
        self._detect_explicit_cross_report_disagreements()
        self._public_conflict_cache = None
        disputed = []
        for tid, item in self.current.items():
            discrepancy = self.visible_discrepancy(tid)
            if discrepancy and item.status == "done":
                # Only *observable* contradictions block descendants.
                item.status = "disputed"
                item.runtime["visible_issue"] = discrepancy
            if self.repair_required(tid):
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
        # Shared Stage-3/4 clean presentation; never sanitize a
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
        from .reporting.surface import render_records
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
