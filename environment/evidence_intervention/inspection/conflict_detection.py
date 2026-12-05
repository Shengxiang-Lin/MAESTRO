"""Discover cross-report disagreements from received, source-bound observations."""
from __future__ import annotations

from .visible_claim_extraction import extract_visible_claims


class PublicConflictDetection:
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
                history_messages.setdefault(target, []).append(message)
                self.mark_disputed(target, history_conflict_recheck_requested=True)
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
            self.mark_disputed(target, visible_issue=" ".join(messages))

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
                        self.mark_disputed(target, visible_issue=message,
                                           cross_source_recheck_requested=True)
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
