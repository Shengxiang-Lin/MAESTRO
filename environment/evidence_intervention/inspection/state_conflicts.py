"""Cross-report conflict tracking, public verification scope and repair focus.

Conflict history remains owned by ExecutionState, alongside the actual
execution versions and invalidations.
"""
from __future__ import annotations

import re

from .visible_claim_extraction import extract_visible_claims


class PublicConflictInspection:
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
                compact = (claim["valid_scope"] == "event_eligibility"
                           and claim["surface"] == "summary")
                if ((not compact and (claim["surface"] != "result"
                                      or not claim["declared_output_field"]))
                        or claim["subject"].startswith("source:")):
                    continue
                refs = claim.get("fact_refs") or []
                if compact and (len(scopes) != 1 or len(refs) != 1
                                or not refs[0].startswith(scopes[0] + ":")):
                    continue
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
        from .history_reports import latest_history_disagreements

        # The existing frozen Trusted Main history is the only admissible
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
                conflict["valid_scope"],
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
            from .goal_assessment import cross_report_impact
            proof = (cross_report_impact(self, [old, target],
                        {"subject": conflict["subject"], "attribute": conflict["attribute"],
                         "valid_scope": conflict["valid_scope"]},
                        [conflict["earlier_value"], conflict["latest_value"]])
                     if conflict.get("comparison_kind", "same_claim") == "same_claim" else None)
            if proof is None:
                current.status = "disputed"
                history_messages.setdefault(target, []).append(message)
                current.runtime["history_conflict_recheck_requested"] = True
            self.detected_conflicts.append({
                **({"goal_impact": proof} if proof else {}),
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
                    "valid_scope": conflict["valid_scope"],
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
                            or (scope != "event_eligibility" and (
                                left in self._dependents(right)
                                or right in self._dependents(left)))
                            or type(earlier["value"]) is not type(later["value"])
                            or (type(earlier["value"]), earlier["value"])
                               == (type(later["value"]), later["value"])):
                        continue
                    # A compact clause and the linked typed record may
                    # describe exactly the same public contradiction. Let
                    # the contextual inspector own that relation once;
                    # its ordinary scheduling/repair path still applies.
                    if scope=="event_eligibility":
                        from .contextual_issues import same_contextual_event_conflict
                        if same_contextual_event_conflict(self.scene,self.tasks,self.public_reports,earlier,later):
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
                        if last.get("goal_impact"):
                            continue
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
                    from .goal_assessment import cross_report_impact
                    proof = cross_report_impact(self, [left, right],
                        {"subject": subject, "attribute": field, "valid_scope": scope},
                        [earlier["value"], later["value"]])
                    if proof is None:
                        prev.status = "disputed"
                        prev.runtime["visible_issue"] = message
                        prev.runtime["cross_source_recheck_requested"] = True
                    self.detected_conflicts.append({
                        **({"goal_impact": proof} if proof else {}),
                        "kind": "explicit_independent_claim_disagreement",
                        # Independence is certified offline by source-origin metadata.
                        # The Main-visible conflict is only the cited value disagreement.
                        "source_independence_certification": "private_origin_metadata",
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
                    if proof is None:
                        return

        # No blocking independent-source disagreement was detected. Look for a
        # latest-vs-earlier contradiction, including same-source reports.
        self._detect_history_report_conflicts()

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
        from .claim_comparison import public_report_conflicts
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

    def observable_issues(self) -> list[dict]:
        """Current decision's report-grounded anomalies, not fault labels.

        The simulator retains these as PRIVATE risk-supervision diagnostics.
        The Main still receives only the original O1 Sub-Agent history.
        """
        from ..reporting.work_evidence import visible_work_discrepancy
        from .goal_assessment import field_omission_impact, ancillary_conflict_impact, projection_impact
        from .joint_evidence import public_projection_witness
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
                from .claim_comparison import public_report_conflicts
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

