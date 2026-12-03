"""Inspect only delivered evidence against current execution contracts.

Methods share ExecutionState's live state; no WorkProduct reconstruction or
new state ownership is introduced by this separation.
"""
from __future__ import annotations

import re


class PublicEvidenceInspection:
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
        from ..reporting.surface import delivered_records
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
            from ..reporting.surface import delivered_records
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
        text = PublicEvidenceInspection._public_text(report)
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
        from .joint_evidence import public_rows
        rows = public_rows(report, self.tasks[task_id]["outputs"]["typed_relation"])
        if rows is not None:
            return rows
        from .visible_claim_extraction import _parse_current_record_prose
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
            from ..reporting.work_evidence import public_lookup_keys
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
        from ..reporting.work_evidence import public_filter_values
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
        from ..reporting.work_evidence import visible_filter_discrepancy
        return visible_filter_discrepancy(
            public_text, {row["case_id"] for row in delivered},
        )

    def _joint_witness(self, task_id):
        from .joint_evidence import joint_witness
        from .joint_constraints import constraint_witness
        from .public_goal import public_comparison_witness
        from environment.evidence_semantics.support import terminal_witness
        return (constraint_witness(self.scene, task_id, self.tasks, self.public_reports)
                or joint_witness(self.tasks[task_id], self.tasks, self.public_reports)
                or public_comparison_witness(self.scene, task_id, self.public_reports)
                or terminal_witness(self.scene, task_id, self.public_reports))

    def _visible_arithmetic_issue(self, task_id: str) -> str | None:
        # Compatibility name; the public check now covers joint set and
        # numerical relations through one public-only replay.
        witness = self._joint_witness(task_id)
        return witness["evidence"] if witness else None

    def _visible_report_internal_conflict(self, task_id: str) -> str | None:
        """Compare explicit, same-object delivered Result/Summary claims.

        Ambiguous multi-record summaries and unparseable values are unknown,
        not contradictions. Never access the clean WorkProduct or Gold.
        """
        from .claim_comparison import public_report_conflicts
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
        primary = self._goal_visible_discrepancy(task_id)
        if primary:
            return primary
        from .contextual_issues import contextual_issues, issue_text
        issues = contextual_issues(self.public_reports, self.tasks, task_id)
        return issue_text(issues[0]) if issues else None

    def _goal_visible_discrepancy(self, task_id: str) -> str | None:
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
        from ..reporting.work_evidence import visible_work_discrepancy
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
        from .joint_evidence import public_projection_witness
        projection = public_projection_witness(task, self.tasks, self.public_reports)
        if projection:
            return projection["evidence"]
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

