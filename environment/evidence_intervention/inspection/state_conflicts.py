"""Cross-report conflict tracking, public verification scope and repair focus.

Conflict history remains owned by ExecutionState, alongside the actual
execution versions and invalidations.
"""
from __future__ import annotations

import re

from .conflict_detection import PublicConflictDetection


class PublicConflictInspection(PublicConflictDetection):
    def active_public_conflicts(self, *, include_nonblocking=False) -> list[dict]:
        """Re-evaluate received claims; old diagnostic flags are not evidence.

        The same witnesses govern scheduling and reward visibility. Neither
        reporter is declared wrong and no clean answer is read.
        """
        if not self.cross_source_checks_enabled:
            return []
        if self._public_conflict_cache is not None:
            return self._filter_conflicts(self._public_conflict_cache, include_nonblocking)
        from .history_reports import public_claims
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
                        and row["valid_scope"] == wanted["valid_scope"]):
                    values.setdefault(row["task_id"], set()).add(
                        (type(row["value"]).__name__, repr(row["value"]))
                    )
            # A missing once-cited claim does not prove resolution.
            unresolved = (old not in values or recent not in values
                          or values[old] != values[recent])
            if unresolved:
                # A changed or missing public value cannot inherit an older
                # nonblocking proof. Retain the conflict as blocking.
                observed = event.get("observed_values", [])
                matches = (len(observed) == 2 and all(
                    values.get(tid) == {(type(value).__name__, repr(value))}
                    for tid, value in zip((old, recent), observed)))
                if event.get("goal_impact") and not matches:
                    event = {k: v for k, v in event.items() if k != "goal_impact"}
                active.append(event)
        self._public_conflict_cache = active
        return self._filter_conflicts(active, include_nonblocking)

    def _filter_conflicts(self, active, include_nonblocking):
        if include_nonblocking:
            return active
        return [event for event in active if not self._nonblocking_conflict(event)]

    def _nonblocking_conflict(self, event):
        proof = event.get("goal_impact")
        if not proof:
            return False
        from .goal_assessment import cross_report_impact
        return proof == cross_report_impact(
            self, event["compared_parent_tasks"], event["claim"],
            event["observed_values"])

    def nonblocking_public_conflicts(self):
        return [event for event in self.active_public_conflicts(include_nonblocking=True)
                if self._nonblocking_conflict(event)]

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

    def _conflict_recheck_eligible(self, event, task_id):
        """Both cited peers are options only if their reruns are independent.

        The existing primary target remains available. In compact scenes a
        second source can be checked in the same round, but a keyed child
        must wait for its disputed parent. Neither side is presumed false.
        """
        current = self.current.get(task_id)
        if current is None:
            return False
        primary = event["recheck_task_id"]
        if task_id == primary:
            return event["recheck_task_version"] == current.version
        if self.scene.get("problem_spec", {}).get("macro_plan", {}).get(
                "claim_policy") != "compact_claims_v1":
            return False
        if (event.get("kind") != "explicit_independent_claim_disagreement"
                or task_id not in event["compared_parent_tasks"]
                or self.public_status(task_id) != "done"
                or event.get("verification_step") != 1):
            return False
        anchor = self.current.get(primary)
        return (anchor is not None
                and anchor.version == event["recheck_task_version"]
                and task_id not in self._dependents(primary)
                and primary not in self._dependents(task_id))

    def public_repair_issue(self, task_id: str) -> str | None:
        issue = self.visible_discrepancy(task_id)
        if issue:
            return issue
        current = self.current.get(task_id)
        if current is None:
            return None
        for event in reversed(self.active_public_conflicts()):
            if self._conflict_recheck_eligible(event, task_id):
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
        # Untrusted Main review critic. An ambiguous multi-row summary gives no focus.
        from environment.evidence_semantics.claim_comparison import public_report_conflicts
        conflicts = public_report_conflicts(self.public_reports.get(task_id) or {})
        if conflicts and issue == self._visible_report_internal_conflict(task_id):
            claim = conflicts[0]
            return {
                "basis": claim["kind"],
                "subject": claim["subject"],
                "attribute": claim["field"],
                "observed_round": self.public_report_rounds.get(task_id),
            }

        from .contextual_issues import contextual_issues, contextual_filter_impact, issue_text
        for finding in contextual_issues(self.public_reports, self.tasks, task_id):
            if issue == issue_text(finding) and contextual_filter_impact(self, task_id, finding):
                return {"basis": "contextual_filter_boundary_conflict",
                        "subject": finding["subject"], "attribute": finding["field"],
                        "observed_round": self.public_report_rounds.get(task_id)}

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
        joint = self._joint_witness(task_id)
        if joint and issue == joint["evidence"]:
            return {"basis": ("joint_candidate_uniqueness" if joint["relation"] == "candidate_uniqueness"
                              else "joint_set_disagreement" if joint["relation"] == "intersection"
                              else "joint_arithmetic_disagreement"),
                    "subject": "the requested " + joint["relation"].replace("_", " "),
                    "attribute": joint["field"]}

        # An old event is not an active witness after a later recheck. The
        # selected task/version must still be the actual repair target.
        if issue.startswith("The received reports disagree about "):
            for event in reversed(self.active_public_conflicts()):
                if self._conflict_recheck_eligible(event, task_id):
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
