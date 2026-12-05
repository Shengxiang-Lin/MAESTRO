"""Project current received-evidence anomalies into private issue diagnostics."""
from __future__ import annotations


class PublicIssueInspection:
    def observable_issues(self) -> list[dict]:
        """Current decision's report-grounded anomalies, not fault labels.

        The simulator retains these as PRIVATE risk-supervision diagnostics.
        The Main still receives only the original O1 Sub-Agent history.
        """
        from ..reporting.work_evidence import visible_work_discrepancy
        from .goal_assessment import field_omission_impact, ancillary_conflict_impact, projection_impact
        from .projection import public_projection_witness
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
            omission = field_omission_impact(self, tid)
            if omission is not None and not self.repair_required(tid):
                add("partial_delivery", "All matching records were returned, but "
                    + ", ".join(f.replace("_", " ") for f in omission["missing_fields"])
                    + " was not delivered. The remaining required handoff is available.", "I1")
                issues[-1]["goal_impact"] = omission
                continue
            if status in {"missing", "partial"}:
                if self.repair_required(tid):
                    add("missing_delivery" if status == "missing" else "partial_delivery",
                        self.visible_discrepancy(tid), "I1")
                continue
            if item.status == "stale":
                add("stale_downstream_result",
                    "A previously used upstream report was replaced.", "II2",
                    self.tasks[tid]["depends_on"])
            if self.evidence_runtime(tid).get("history_conflict_recheck_requested"):
                event = next((e for e in reversed(self.active_public_conflicts())
                              if e.get("recheck_task_id") == tid), {})
                if event:
                    add("historical_report_conflict", self.evidence_runtime(tid).get("visible_issue"),
                        "II2" if event.get("comparison_kind") == "earlier_keyed_handoff"
                        else "II1", event.get("compared_parent_tasks", []))
            if self.evidence_runtime(tid).get("cross_source_recheck_requested"):
                event = next((e for e in reversed(self.active_public_conflicts())
                              if e.get("recheck_task_id") == tid), {})
                if event:
                    add("cross_source_conflict", self.evidence_runtime(tid).get("visible_issue"), "II1",
                        event.get("compared_parent_tasks", []))
            projection = public_projection_witness(self.tasks[tid], self.tasks, self.public_reports)
            if projection and (proof := projection_impact(self, tid, projection)) is not None:
                add(projection["kind"], projection["evidence"], projection["issue_type"],
                    projection["parent_task_ids"])
                issues[-1].update(goal_impact=proof, changed_field=projection["changed_field"],
                                  observed_operands=projection["operands"],
                                  reported_values=projection["returned"],
                                  relation_implied_values=projection["expected"])
                if projection["issue_type"] == "II3":
                    issues[-1]["joint_relation"] = projection["relation"]
                continue
            add("done_but_incomplete", self._visible_done_field_gap(tid), "I1")
            internal = self._visible_report_internal_conflict(tid)
            add("intra_report_conflict", internal, "I2")
            if internal:
                from environment.evidence_semantics.claim_comparison import public_report_conflicts
                findings = public_report_conflicts(self.public_reports[tid])
                if len(findings) == 1:
                    issues[-1]["changed_field"] = findings[0]["field"]
                if (proof := ancillary_conflict_impact(self, tid)) is not None:
                    issues[-1]["goal_impact"] = proof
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
            if projection and not any(
                    i["task_id"] == tid and i["issue_type"] == projection["issue_type"]
                    for i in issues):
                add(projection["kind"], projection["evidence"], projection["issue_type"],
                    projection["parent_task_ids"])
                issues[-1].update(changed_field=projection["changed_field"],
                                  observed_operands=projection["operands"],
                                  reported_values=projection["returned"],
                                  relation_implied_values=projection["expected"])
                if projection["issue_type"] == "II3":
                    issues[-1]["joint_relation"] = projection["relation"]
            joint = self._joint_witness(tid)
            if joint:
                kind = ("joint_set_incompatibility" if joint["relation"] in {"intersection", "candidate_uniqueness"}
                        else "arithmetic_inconsistency")
                # A fully returned comparison contains its own two operands.
                # Its mismatch is intra-report (I2), even when earlier
                # reports independently corroborate the counts.
                issue_type = joint.get("issue_type", "II3")
                add(kind, joint["evidence"], issue_type,
                    joint["parent_task_ids"] if issue_type == "II3" else ())
                issues[-1]["joint_relation"] = joint["relation"]
                if joint.get("changed_field"):
                    issues[-1]["changed_field"] = joint["changed_field"]
                if joint.get("constraint_outcome"):
                    issues[-1]["constraint_outcome"] = joint["constraint_outcome"]
                issues[-1]["observed_operands"] = joint["operands"]
                issues[-1]["calculation_operands"] = joint.get("calculation_operands", [])
                issues[-1]["reported_values"] = joint["returned"]
                issues[-1]["relation_implied_values"] = joint["expected"]
                if joint.get("cardinality"):
                    issues[-1]["count_threshold"] = joint["cardinality"]["threshold"]
        # Contextual comparisons are separate from required goal fields,
        # yet remain genuine public issues even when no repair is necessary.
        from .contextual_issues import contextual_issues, contextual_report_impact, contextual_filter_impact, issue_text
        for tid in sorted(self.public_reports):
            if tid not in self.current or tid not in self.tasks:
                continue
            proof = contextual_report_impact(self, tid)
            for finding in contextual_issues(self.public_reports, self.tasks, tid):
                scenario = finding["issue_type"]
                row = {"task_id": tid, "kind": {
                    "I1": "partial_delivery", "I2": "intra_report_conflict", "I3": "scope_constraint_mismatch",
                    "II1": "cross_source_conflict", "II2": "derived_identifier_disagreement",
                    "II3": "arithmetic_inconsistency"}[scenario],
                    "issue_type": scenario, "evidence": issue_text(finding),
                    "report_scope": "inter_report" if scenario.startswith("II") else "intra_report",
                    "report_refs": [{"task_id": k, "round": self.public_report_rounds.get(k)}
                                    for k in [tid, *finding["parent_task_ids"]]],
                    "reported_round": self.public_report_rounds.get(tid), "delivery_status": self.public_status(tid),
                    "contextual_issue": finding}
                if scenario == "II3":
                    row["joint_relation"] = "contextual_joint_relation"
                if proof and proof["contextual_issue"] == finding:
                    row["goal_impact"] = proof
                elif disruptive := contextual_filter_impact(self, tid, finding):
                    row["goal_disruption"] = disruptive
                issues.append(row)
        # Nonblocking conflicts remain observable, not silently resolved.
        for event in self.nonblocking_public_conflicts():
            claim = event["claim"]
            values = event["observed_values"]
            tid = event["recheck_task_id"]
            issues.append({
                "task_id": tid, "kind": "cross_source_conflict" if
                event["kind"] == "explicit_independent_claim_disagreement"
                else "historical_report_conflict",
                "evidence": "Received reports disagree about " + claim["attribute"]
                    + " for " + claim["subject"] + ": " + str(values[0])
                    + " versus " + str(values[1]) + ".",
                "issue_type": "II1", "report_scope": "inter_report",
                "report_refs": [{"task_id": key, "round": self.public_report_rounds.get(key)}
                                for key in event["compared_parent_tasks"]],
                "reported_round": event["latest_round"], "delivery_status": "done",
                "goal_impact": event["goal_impact"],
            })
        return issues
