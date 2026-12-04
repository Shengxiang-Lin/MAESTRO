"""Realistic Sub-Agent finish reporting over frozen Oracle Macro evidence."""
from __future__ import annotations

from copy import deepcopy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from environment.streaming import StreamingError

from environment.tests.task_fixtures import current_scene
from environment.trajectory_synthesis.config import DEFAULT_CONFIG, load_config
from environment.trajectory_synthesis.subagent.realize import realize_scene
from environment.trajectory_synthesis.subagent.naturalize import naturalize_subtasks
from environment.trajectory_synthesis.subagent.report.author import author_critic_report
from environment.trajectory_synthesis.subagent.report.rendering import trace_narrative, code_owned_result


def scene(i, difficulty="medium"):
    result = current_scene(i, difficulty=difficulty)
    result["question_authoring"] = {"status": "accepted"}
    result["question_origin"] = "llm_accepted_frozen_spec"
    return result


def _mock_o1_draft(contract):
    """A complete, schema-independent human answer for typed task-plan tests."""
    rows = contract["exact_oracle_answer"]
    details = "; ".join(
        ", ".join(str(value) for value in row.values())
        for row in rows
    ) or "no matching observations"
    return {
        "answer": (
            f"The assigned investigation returned {len(rows)} records: "
            f"{details}. Further qualification has not been assessed."
        ),
        "summary": (
            "Reviewed the supplied evidence and established "
            f"{len(rows)} returned records for this delegated task. "
            "Later qualification remains unchecked."
        ),
        "trace_summary": (
            "- Reviewed the supplied source annotations to identify "
            "the evidence relevant to the delegated task.\n"
            "- Compared the documented observations using only "
            "the local task's established checks.\n"
            "- Returned the matching records for subsequent review "
            "without claiming unperformed eligibility checks."
        ),
    }


class ReportAuthor:
    """Current Task-Plan mock: Author owns only public answer and narrative."""
    def __init__(self, *, fail_signature=None, forged_tool=False):
        self.calls = []
        self.fail_signature = fail_signature
        self.forged_tool = forged_tool

    def complete_json(self, system_prompt, user_prompt):
        contract = json.loads(user_prompt)["frozen_task_and_evidence"]
        self.calls.append(contract)
        signature = json.dumps(contract["exact_oracle_answer"], sort_keys=True)
        if self.fail_signature == signature:
            return {"answer": "", "summary": "", "trace_summary": ""}
        result = _mock_o1_draft(contract)
        if self.forged_tool:
            result["trace_summary"] += " Used GoogleSearchAction."
        return result


class ReportCritic:
    def __init__(self, *, reject_first=False):
        self.calls = []
        self.reject_first = reject_first

    def complete_json(self, system_prompt, user_prompt):
        payload = json.loads(user_prompt)
        self.calls.append(payload)
        passed = not (self.reject_first and len(self.calls) == 1)
        return {
            "verdict": "pass" if passed else "fail",
            "grounded": passed,
            "answer_scope_preserved": True,
            "evidence_scope_respected": True,
            "natural": True,
            "reason": "Supported by frozen evidence." if passed
                      else "Explain source comparison more precisely.",
            "repair_hint": "Mention the actual matching workproduct.",
        }


class StructuredResultAuthor:
    """Mock the exact JSON-array pattern observed in the user's Qwen logs."""
    def __init__(self, *, wrong_subset=False, collapse_labels=False):
        self.calls = []
        self.wrong_subset = wrong_subset
        self.collapse_labels = collapse_labels

    def complete_json(self, system_prompt, user_prompt):
        request = json.loads(user_prompt)
        contract = request["frozen_task_and_evidence"]
        self.calls.append(contract)
        rows = deepcopy(contract["exact_oracle_answer"])
        if self.wrong_subset:
            rows = rows[:-1] if rows else [{"entry_label": "Invented"}]
        if self.collapse_labels and rows and all(
            set(item) == {"entry_label"} for item in rows
        ):
            rows = [item["entry_label"] for item in rows]
        return {
            "result": rows,
            "summary": (
                "Checked the assigned source observations against the "
                "provided upstream workproducts and returned the exact "
                "matching records without adding unrelated filters."
            ),
            "status": "done",
        }


class StageLocalScopeRegressions(unittest.TestCase):
    """Examples from the user's 30/31 Qwen trial: do not claim later work."""

    def _contract(self, rows, operations, fields, *, parents=None,
                  terminal=False):
        return {
            "exact_oracle_answer": rows,
            "terminal_output_schema_of_this_macro": fields,
            "executed_operations_in_this_macro": operations,
            "upstream_handoffs": parents or [],
            "macro_is_terminal": terminal,
        }

    def test_join_must_not_pretend_inactive_rows_are_filtered(self):
        from environment.trajectory_synthesis.subagent.report.validation import _macro_scope_issues
        contract = self._contract(
            [{"entry_label": "Entry-03", "active": False,
              "measured_value": 58, "group_id": "Collection group D"},
             {"entry_label": "Entry-04", "active": True,
              "measured_value": 0, "group_id": "Collection group C"}],
            ["join"],
            ["entry_label", "active", "measured_value", "group_id"],
            parents=["work_register_rows", "work_codebook_rows"],
        )
        self.assertEqual(_macro_scope_issues(
            "Joined register and codebook candidates, preserving both "
            "active and inactive entries for subsequent checks.", contract), [])
        self.assertIn(
            "claims_all_active_with_inactive_rows",
            _macro_scope_issues(
                "The join confirmed all retrieved rows are active.", contract,
            ),
        )

    def test_annotation_join_cannot_claim_register_disagreement(self):
        from environment.trajectory_synthesis.subagent.report.validation import _macro_scope_issues
        contract = self._contract(
            [{"route_code": "R-01", "observed_status": True}],
            ["join"], ["route_code", "observed_status"],
        )
        contract["available_provenance_sources"] = ["annotations", "glossary"]
        self.assertIn(
            "claims_comparison_without_register_evidence",
            _macro_scope_issues(
                "The result contains four rows where the observed status differs "
                "from the master register.", contract,
            ),
        )
        self.assertEqual(
            _macro_scope_issues(
                "I aligned the codes with the observed group statuses for the "
                "next comparison.", contract,
            ), [],
        )

    def test_glossary_scan_does_not_approve_or_filter(self):
        from environment.trajectory_synthesis.subagent.report.validation import _macro_scope_issues
        contract = self._contract(
            [{"route_code": "R-01", "group_id": "Collection group A"}],
            ["scan"], ["route_code", "group_id"],
        )
        for summary, name in (
            ("Scanned the glossary for active entries with matching codes.",
             "scan_claims_unobserved_active_status"),
            ("Scanned the glossary source for approved translated category labels.",
             "scan_claims_unobserved_approval"),
            ("Scanned the glossary and filtered rows to retain only approvals.",
             "scan_claims_unexecuted_filter"),
            ("The retrieved rows satisfied clearance conditions.",
             "scan_claims_unchecked_clearance"),
        ):
            with self.subTest(summary=summary):
                self.assertIn(name, _macro_scope_issues(summary, contract))
        self.assertEqual(
            _macro_scope_issues(
                "Read the glossary and returned its route-to-group mappings. "
                "Approval and clearance still need separate checks.", contract
            ),
            [],
        )

    def test_scan_can_truthfully_say_filtering_was_not_performed(self):
        from environment.trajectory_synthesis.subagent.report.validation import _scan_claims_completed_filter, _macro_scope_issues
        contract = self._contract(
            [{"group_id": "Collection group C", "minimum_required": 68},
             {"group_id": "Collection group B", "minimum_required": 71}],
            ["scan"], ["group_id", "minimum_required"],
        )
        valid_summaries = [
            "Scanned the policy source and returned all thresholds without "
            "filtering any records; subsequent checks belong to downstream Macros.",
            "Read both policy rows without excluding any categories.",
            "No rows were filtered or removed during the source scan.",
            "The returned policy thresholds are for downstream filtering.",
            "Rows to be filtered in the next stage were preserved here.",
            "The source was scanned before any filtering took place.",
            "Retrieved the policy relation with all records retained; "
            "no eligibility decisions were made.",
        ]
        for summary in valid_summaries:
            with self.subTest(summary=summary):
                self.assertFalse(_scan_claims_completed_filter(summary))
                self.assertNotIn(
                    "scan_claims_unexecuted_filter",
                    _macro_scope_issues(summary, contract),
                )

    def test_scan_still_rejects_positive_unexecuted_filter_claim(self):
        from environment.trajectory_synthesis.subagent.report.validation import _scan_claims_completed_filter, _macro_scope_issues
        contract = self._contract(
            [{"group_id": "Collection group C", "minimum_required": 68}],
            ["scan"], ["group_id", "minimum_required"],
        )
        impossible = [
            "Scanned the policy table and filtered rows by approval status.",
            "Excluded rows without authorization after reading the policy table.",
            "The policy scan retained only eligible records.",
            "The source scan removed all rows below the required threshold.",
            "Filtered the policy table and did not change any other fields.",
        ]
        for summary in impossible:
            with self.subTest(summary=summary):
                self.assertTrue(_scan_claims_completed_filter(summary))
                self.assertIn(
                    "scan_claims_unexecuted_filter",
                    _macro_scope_issues(summary, contract),
                )

    def test_intermediate_join_does_not_claim_unexecuted_time_check(self):
        from environment.trajectory_synthesis.subagent.report.validation import _macro_scope_issues
        contract = self._contract(
            [{"entry_label": "Entry-02", "event_step": 68,
              "group_id": "Collection group B"}],
            ["join"], ["entry_label", "event_step", "group_id"],
            parents=["work_active_events", "work_codebook_rows"],
        )
        self.assertIn(
            "claims_unexecuted_temporal_verification",
            _macro_scope_issues(
                "The mapped records were verified against event step "
                "constraints and satisfy the session matching rules.",
                contract,
            ),
        )
        self.assertEqual(
            _macro_scope_issues(
                "Joined the codebook and register by route code, "
                "producing one mapped candidate for the next time-window check.",
                contract,
            ), [],
        )

    def test_wrong_fact_ref_is_not_accepted_as_an_entry_status(self):
        from environment.trajectory_synthesis.subagent.report.grounding import (
            critic_oracle_contradiction, mismatched_entry_refs,
        )
        facts = {
            "register:F005": {"entry_label": "Entry-06", "active": False},
            "register:F007": {"entry_label": "Entry-01", "active": True},
        }
        error = critic_oracle_contradiction(
            {"verdict": "fail",
             "reason": "Entry-01 (register:F005) has active=false according to the evidence"},
            "Entries: Entry-01, Entry-02.",
            [{"entry_label": "Entry-01"}, {"entry_label": "Entry-02"}],
            facts,
        )
        self.assertEqual(error["type"], "critic_entry_fact_ref_mismatch")
        self.assertEqual(error["mismatches"][0]["actual_entry"], "Entry-06")
        self.assertTrue(mismatched_entry_refs(
            "Entry-01 (register:F005)", facts
        ))
        self.assertFalse(mismatched_entry_refs(
            "Entry-01 (register:F007)", facts
        ))

    def test_wrong_author_entry_fact_ref_is_rejected_by_guard(self):
        from environment.trajectory_synthesis.subagent.report.validation import _guard
        from environment.trajectory_synthesis.subagent.report.contract import _teacher_contract
        from environment.trajectory_synthesis.subagent.report.grounding import (
            positive_entry_provenance,
        )
        frozen = scene(25, "easy")
        realized = realize_scene(frozen)
        teacher = next(
            r for r in realized["macro_tasks"]
            if r["macro_task_id"] == realized["terminal_macro_task_id"]
        )
        positive = positive_entry_provenance(teacher)
        if not positive:
            self.skipTest("no register provenance in sampled teacher")
        label, refs = next((k, v) for k, v in positive.items() if v)
        wrong = "register:F999"
        text = (
            "Checked the register entries and validated the output "
            f"with the incorrectly attributed {label} ({wrong})."
        )
        from environment.trajectory_synthesis.subagent.report.rendering import _normalize_author_result
        rows = teacher["answer"]
        contract = _teacher_contract(teacher, question=frozen["question"],
                                     is_terminal=True)
        contract["all_evidence_refs"] = {
            wrong, *(
                ref for step in teacher["trace_summary"]["steps"]
                for ref in step["supporting_fact_refs"]
            ),
        }
        candidate = {
            "status": "done", "result": rows, "summary": text,
        }
        self.assertIn(
            "summary_entry_fact_ref_mismatch",
            _guard(candidate, contract),
        )

    def test_real_oracle_facts_map_to_correct_entries(self):
        from environment.trajectory_synthesis.subagent.report.grounding import entry_fact_index
        frozen = scene(25, "easy")
        realized = realize_scene(frozen)
        teacher = next(
            record for record in realized["macro_tasks"]
            if record["macro_task_id"] == realized["terminal_macro_task_id"]
        )
        fact_index = entry_fact_index(teacher)
        for row in teacher["answer_with_provenance"]:
            label = row["values"].get("entry_label")
            if label:
                self.assertTrue(any(
                    fact_index.get(ref, {}).get("entry_label") == label
                    for ref in row["source_fact_refs"]
                ))


class ActiveStatusPrecisionRegressions(unittest.TestCase):
    """Examples sampled from 42 false-positive 'all...active' rejections."""

    def test_scan_field_descriptions_are_not_all_active_assertions(self):
        from environment.trajectory_synthesis.subagent.report.validation import _macro_scope_issues
        contract = {
            "exact_oracle_answer": [
                {"entry_label": "Entry-03", "active": False},
                {"entry_label": "Entry-04", "active": True},
            ],
            "terminal_output_schema_of_this_macro": [
                "entry_label", "active",
            ],
            "executed_operations_in_this_macro": ["scan"],
            "upstream_handoffs": [],
            "macro_is_terminal": False,
        }
        true_descriptions = [
            "Scanned all 11 rows containing entry_label, route_code, active and measured_value.",
            "Returned all candidates regardless of active status.",
            "The register scan retrieved all 9 records containing entry_label, "
            "route_code, active status, and event_step fields.",
            "Returned all rows including those with varying active states.",
            "Preserved all 10 rows, including those with active=false.",
            "Returned all records preserving both active and inactive entries.",
            "Retrieved all rows without applying eligibility filters such as active.",
            "The output contains both active and inactive entries.",
        ]
        for description in true_descriptions:
            with self.subTest(description=description):
                self.assertNotIn(
                    "claims_all_active_with_inactive_rows",
                    _macro_scope_issues(description, contract),
                )

    def test_explicit_claim_all_records_active_is_still_rejected(self):
        from environment.trajectory_synthesis.subagent.report.validation import _macro_scope_issues
        contract = {
            "exact_oracle_answer": [
                {"entry_label": "Entry-03", "active": False},
                {"entry_label": "Entry-04", "active": True},
            ],
            "terminal_output_schema_of_this_macro": [
                "entry_label", "active",
            ],
            "executed_operations_in_this_macro": ["scan"],
            "upstream_handoffs": [],
            "macro_is_terminal": False,
        }
        false_assertions = [
            "All ten rows are active.",
            "Every record is active.",
            "Only active entries were returned.",
            "The scan returned exclusively active rows.",
            "All returned entries were marked as active.",
            "The records were all active.",
        ]
        for description in false_assertions:
            with self.subTest(description=description):
                self.assertIn(
                    "claims_all_active_with_inactive_rows",
                    _macro_scope_issues(description, contract),
                )


class ReportingUnitTests(unittest.TestCase):
    def test_report_package_owns_each_responsibility(self):
        from environment.trajectory_synthesis.subagent.report import (
            author, contract, rendering, validation, prompts,
        )
        self.assertEqual(author.author_critic_report.__module__, author.__name__)
        self.assertEqual(contract._teacher_contract.__module__, contract.__name__)
        self.assertEqual(rendering.code_owned_result.__module__, rendering.__name__)
        self.assertEqual(validation._guard.__module__, validation.__name__)
        self.assertTrue(prompts.SUBAGENT_REPORT_AUTHOR_SYSTEM)

    def test_empty_structured_answer_still_done(self):
        from environment.trajectory_synthesis.subagent.report.rendering import _normalize_author_result
        text, errors = _normalize_author_result([], [], ["entry_label"])
        self.assertEqual(errors, [])
        self.assertEqual(text, "No records matched the assigned task.")

    def test_current_task_plan_publishes_complete_cited_handoff(self):
        record = realize_scene(scene(42, "medium"))["macro_tasks"][0]
        class O1Author:
            def complete_json(self, system_prompt, user_prompt):
                self.contract = json.loads(user_prompt)[
                    "frozen_task_and_evidence"
                ]
                return _mock_o1_draft(self.contract)
        author, critic = O1Author(), ReportCritic()
        reviewed, info = author_critic_report(
            record, question=None, author=author, critic=critic,
            max_revisions=0,
        )
        self.assertEqual(info["status"], "accepted", info)
        self.assertEqual(info["public_result_format"], "typed_cited_result")
        self.assertEqual(reviewed["answer_text"], code_owned_result(record))
        from environment.evidence_intervention.reporting.surface import delivered_records
        self.assertEqual(delivered_records(reviewed["finish_result"]["result"]),
                         record["answer_with_provenance"])
        self.assertTrue(info["result_is_code_owned"])
        self.assertEqual(critic.calls[0]["candidate_finish"]["result"], code_owned_result(record))
        self.assertEqual(reviewed["finish_result"]["result"], code_owned_result(record))
        self.assertEqual(
            reviewed["trace_summary"]["steps"],
            record["trace_summary"]["steps"],
        )
        self.assertIn(
            "- Reviewed the supplied source annotations",
            reviewed["trace_summary"]["narrative"],
        )
        self.assertIn(
            "trace_summary", critic.calls[0]["candidate_finish"]
        )

    def test_cited_result_is_not_regenerated_by_model(self):
        sibling = next(
            item for item in realize_scene(scene(1, "hard"))["macro_tasks"]
            if item["authorized_source_ids"] == ["link_a"]
            and set(item["output_schema"]) == {"route_key", "entity_0"}
        )
        class NarrativeAuthor:
            def __init__(self, extra):
                self.extra = extra
            def complete_json(self, system_prompt, user_prompt):
                contract = json.loads(user_prompt)["frozen_task_and_evidence"]
                self.system_prompt = system_prompt
                answer = _mock_o1_draft(contract)
                answer.pop("answer")
                if self.extra:
                    answer["answer"] = "route:WRONG"
                return answer

        for extra in (False, True):
            author, critic = NarrativeAuthor(extra), ReportCritic()
            reviewed, info = author_critic_report(
                sibling, question=None, author=author, critic=critic,
                max_revisions=0,
            )
            self.assertEqual(info["status"], "accepted", info)
            self.assertEqual(info["ignored_model_result"], extra)
            self.assertTrue(info["result_is_code_owned"])
            self.assertEqual(info["attempts"], 1)
            self.assertEqual(reviewed["finish_result"]["result"], code_owned_result(sibling))
            self.assertEqual(critic.calls[0]["candidate_finish"]["result"], code_owned_result(sibling))
            self.assertNotIn("route:WRONG", str(reviewed))
            self.assertIn("Return ONLY", author.system_prompt)

        # A frozen Result must not bypass independent prose review.
        critic = ReportCritic(reject_first=True)
        reviewed, info = author_critic_report(
            sibling, question=None, author=NarrativeAuthor(False), critic=critic,
            max_revisions=0,
        )
        self.assertIsNone(reviewed)
        self.assertEqual(info["failures"][0]["stage"], "critic")

    def test_cited_trace_surface_contract_and_diagnostics(self):
        record = realize_scene(scene(42, "medium"))["macro_tasks"][0]

        class TraceAuthor:
            def __init__(self, mode):
                self.mode = mode
                self.requests = []

            def complete_json(self, system_prompt, user_prompt):
                request = json.loads(user_prompt)
                self.requests.append(request)
                draft = _mock_o1_draft(request["frozen_task_and_evidence"])
                draft.pop("answer")
                trace = draft.pop("trace_summary")
                if self.mode == "retry" and len(self.requests) == 1:
                    return draft
                if self.mode == "missing":
                    return draft
                if self.mode == "nested":
                    draft["trace_summary"] = {"steps": trace.splitlines()}
                elif self.mode == "mixed":
                    draft["trace_summary"] = [trace, 7]
                elif self.mode == "unsafe":
                    draft["trace_summary"] = [trace, "Used GoogleSearchAction."]
                else:
                    draft["trace_summary"] = trace.splitlines()
                return draft

        for mode in ("list", "retry"):
            author, critic = TraceAuthor(mode), ReportCritic()
            reviewed, info = author_critic_report(
                record, question=None, author=author, critic=critic,
                max_revisions=1,
            )
            self.assertEqual(info["status"], "accepted", info)
            self.assertEqual(info["attempts"], 2 if mode == "retry" else 1)
            self.assertEqual(reviewed["finish_result"]["result"], code_owned_result(record))
            self.assertIn("text_list_to_string",
                          [item["pattern"] for item in info["surface_rewrites"]])
            self.assertIsInstance(critic.calls[0]["candidate_finish"]["trace_summary"], str)
            if mode == "retry":
                feedback = author.requests[1]["previous_review_feedback"]
                self.assertIn("both required keys", feedback[-1]["repair_hint"])

        for mode, expected_type in (("missing", "NoneType"), ("nested", "dict"),
                                    ("mixed", "list"), ("unsafe", "list")):
            author, critic = TraceAuthor(mode), ReportCritic()
            reviewed, info = author_critic_report(
                record, question=None, author=author, critic=critic, max_revisions=0,
            )
            self.assertIsNone(reviewed)
            failure = info["failures"][0]
            self.assertEqual(failure["raw_trace_summary_type"], expected_type)
            self.assertEqual(failure["trace_summary_present"], mode != "missing")
            self.assertEqual(critic.calls, [])
            self.assertIn("trace_summary_claims_unperformed_tool_or_media_action"
                          if mode == "unsafe" else "trace_summary_invalid_length_or_type",
                          failure["errors"])

    def test_reviewed_sibling_route_reports_keep_public_citations(self):
        """Real Stage-2 Author/Critic reports must remain B3-comparable."""
        from environment.evidence_intervention.inspection.visible_claim_extraction import (
            extract_visible_claims,
        )
        selected = scene(1, "hard")
        teacher = realize_scene(selected)["macro_tasks"]
        for sid in ("link_a", "link_b"):
            with self.subTest(source=sid):
                record = next(
                    row for row in teacher
                    if row["authorized_source_ids"] == [sid]
                    and set(row["output_schema"]) == {"route_key", "entity_0"}
                )
                reviewed, info = author_critic_report(
                    record, question=None, author=ReportAuthor(),
                    critic=ReportCritic(), max_revisions=0,
                )
                self.assertEqual(info["status"], "accepted", info)
                self.assertEqual(
                    info["public_result_format"], "typed_cited_result",
                )
                self.assertEqual(
                    reviewed["finish_result"]["result"],
                    code_owned_result(record),
                )
                claims, meta = extract_visible_claims(
                    {"finish_result": reviewed["finish_result"]},
                    output_fields=record["output_schema"],
                    source_id=sid,
                )
                matched = [
                    claim for claim in claims
                    if claim["surface"] == "result"
                    and claim["attribute"] == "entity_0"
                    and claim["subject"].startswith("route:")
                    and any(ref.startswith(sid + ":")
                            for ref in claim["fact_refs"])
                ]
                self.assertTrue(matched, meta)
                self.assertIn(
                    "Later qualification remains unchecked.",
                    reviewed["finish_result"]["summary"],
                )

    def test_code_owned_finish_summary_is_authored_and_retained_for_main(self):
        """O1 finish.summary is not the first trace bullet."""
        from environment.trajectory_synthesis.main.trajectory_builder import _main_report
        record = realize_scene(scene(42, "medium"))["macro_tasks"][0]
        class ThreeFieldAuthor:
            def complete_json(self, system_prompt, user_prompt):
                contract = json.loads(user_prompt)["frozen_task_and_evidence"]
                draft = _mock_o1_draft(contract)
                draft["summary"] = (
                    "Compared the supplied observations for this delegated "
                    "investigation, obtaining "
                    f"{len(contract['exact_oracle_answer'])} matching records. "
                    "Later qualification was not performed."
                )
                self.draft = draft
                return draft
        author, critic = ThreeFieldAuthor(), ReportCritic()
        reviewed, status = author_critic_report(
            record, question=None, author=author, critic=critic,
            max_revisions=0,
        )
        self.assertEqual(status["status"], "accepted", status)
        finish = reviewed["finish_result"]
        self.assertEqual(finish["summary"], author.draft["summary"])
        self.assertNotEqual(
            finish["summary"],
            author.draft["trace_summary"].splitlines()[0].lstrip("- "),
        )
        self.assertEqual(
            reviewed["trace_summary"]["narrative"],
            author.draft["trace_summary"],
        )
        self.assertEqual(reviewed["answer"], record["answer"])
        self.assertEqual(
            reviewed["answer_with_provenance"],
            record["answer_with_provenance"],
        )
        self.assertEqual(critic.calls[0]["candidate_finish"]["summary"],
                         finish["summary"])
        delivered = _main_report(
            reviewed, {"task_instruction": "Inspect supplied evidence"},
            0, model_alias="model_1",
        )
        self.assertEqual(delivered["finish_result"]["summary"],
                         finish["summary"])
        self.assertEqual(delivered["trace_summary"],
                         author.draft["trace_summary"])

    def test_code_owned_missing_or_fabricated_summary_fails_closed(self):
        """Summary is required and independently evidence-guarded."""
        record = realize_scene(scene(42, "medium"))["macro_tasks"][0]
        class BadSummaryAuthor:
            def __init__(self, *, fabricated):
                self.fabricated = fabricated

            def complete_json(self, system_prompt, user_prompt):
                contract = json.loads(user_prompt)["frozen_task_and_evidence"]
                draft = _mock_o1_draft(contract)
                if self.fabricated:
                    draft["summary"] = (
                        "Watched the video and searched the internet, "
                        "then verified the answer with additional sources."
                    )
                else:
                    draft.pop("summary")
                return draft

        for fabricated, expected_issue in (
            (False, "summary_invalid_length_or_type"),
            (True, "summary_claims_unperformed_tool_or_media_action"),
        ):
            with self.subTest(fabricated=fabricated):
                critic = ReportCritic()
                reviewed, status = author_critic_report(
                    record, question=None,
                    author=BadSummaryAuthor(fabricated=fabricated),
                    critic=critic, max_revisions=0,
                   
                )
                self.assertIsNone(reviewed)
                self.assertEqual(status["status"], "failed")
                self.assertIn(expected_issue,
                              status["failures"][0]["errors"])
                self.assertEqual(len(critic.calls), 0)

    def test_subagent_operator_style_report_is_normalized_before_review(self):
        """Real local-Qwen failure: natural findings mixed with SQL-like verbs."""
        record = realize_scene(scene(42, "medium"))["macro_tasks"][0]

        class OperatorStyledAuthor:
            def complete_json(self, system_prompt, user_prompt):
                contract = json.loads(user_prompt)["frozen_task_and_evidence"]
                return {
                    "answer": _mock_o1_draft(contract)["answer"],
                    "summary": _mock_o1_draft(contract)["summary"],
                    "trace_summary": (
                        "- Scanned the supplied source annotations for recorded clues.\n"
                        "- Joined the two candidate lists by their identifiers.\n"
                        "- Projected the resulting values into the requested fields.\n"
                        "- Removed duplicate rows and returned the matching records."
                    ),
                }

        critic = ReportCritic()
        reviewed, info = author_critic_report(
            record, question=None, author=OperatorStyledAuthor(),
            critic=critic, max_revisions=0,
        )
        self.assertIsNotNone(reviewed, info)
        self.assertEqual(info["status"], "accepted", info)
        self.assertEqual(info["attempts"], 1)
        trace = reviewed["trace_summary"]["narrative"]
        self.assertIn("Reviewed the supplied", trace)
        self.assertIn("Cross-referenced the two", trace)
        self.assertIn("Retained the resulting values", trace)
        self.assertIn("duplicate records", trace)
        self.assertNotIn("Scanned", trace)
        self.assertNotIn("Joined", trace)
        self.assertEqual(reviewed["answer"], record["answer"])
        self.assertEqual(
            reviewed["answer_with_provenance"], record["answer_with_provenance"]
        )
        self.assertEqual(reviewed["trace_summary"]["steps"],
                         record["trace_summary"]["steps"])
        self.assertTrue(info["surface_rewrites"])
        self.assertEqual(len(critic.calls), 1)

    def test_report_style_rewrite_preserves_claims_and_unsafe_markers(self):
        from environment.trajectory_synthesis.subagent.report.scope import (
            normalize_report_language,
        )
        original = (
            "Scanned the Project event ledger and joined two workproducts; "
            "projected eight rows for ENT-04CBFDE8A458 in 2025."
        )
        rewritten, changes = normalize_report_language(original)
        self.assertIn("Reviewed the Project event ledger", rewritten)
        self.assertIn("cross-referenced two sets of evidence", rewritten)
        self.assertIn("retained eight records", rewritten)
        self.assertIn("ENT-04CBFDE8A458", rewritten)
        self.assertIn("2025", rewritten)
        self.assertTrue(changes)
        self.assertEqual(normalize_report_language(rewritten)[0], rewritten)

        unsafe = "Scanned M1_a; checked the frozen oracle relation using GoogleSearchAction."
        cleaned, _ = normalize_report_language(unsafe)
        self.assertIn("M1_a", cleaned)
        self.assertIn("frozen oracle relation", cleaned)
        self.assertIn("GoogleSearchAction", cleaned)

        # Style normalization must not turn private identifiers or invented
        # tool usage into publishable, ostensibly grounded claims.
        from environment.trajectory_synthesis.subagent.report.validation import _guard, _o1_answer_requirements
        from environment.trajectory_synthesis.subagent.report.contract import _teacher_contract
        record = realize_scene(scene(42, "medium"))["macro_tasks"][0]
        contract = _teacher_contract(record, question=None, is_terminal=False)
        contract["requires_o1_answer"] = True
        contract["answer_required_literals"] = _o1_answer_requirements(record)
        contract["all_evidence_refs"] = list({
            ref for step in record["trace_summary"]["steps"]
            for ref in step["supporting_fact_refs"]
        } | set(record["trace_summary"]["answer_supporting_fact_refs"]))
        bad = {
            "result": _mock_o1_draft(contract)["answer"],
            "summary": "Reviewed the assigned source annotations for matching clues.",
            "trace_summary": (
                "- " + cleaned + "\n"
                "- Returned the matching records without any later eligibility check."
            ),
            "status": "done",
        }
        problems = _guard(bad, contract)
        # M1_a is a genuine current-Scene evidence source, not a private
        # execution node. Its presence alone must not trigger the old
        # blanket technical-jargon false positive.
        self.assertNotIn("trace_summary_technical_execution_jargon", problems)
        self.assertIn("trace_summary_internal_teacher_jargon", problems)
        self.assertIn("trace_summary_claims_unperformed_tool_or_media_action", problems)
        unlisted = deepcopy(bad)
        unlisted["trace_summary"] += (
            "\n- Queried M99_unknown, which is not in this source catalog."
        )
        self.assertIn(
            "trace_summary_technical_execution_jargon",
            _guard(unlisted, contract),
        )

    def test_exact_one_field_scalar_answers_do_not_need_filler(self):
        """Accept exact short intermediate IDs and final scalar answers."""
        from environment.trajectory_synthesis.subagent.report.validation import _o1_answer_issues, _exact_single_field_scalar_text
        values = (
            ("answer", 132), ("answer", "Ashbourne County"),
            ("answer", "second"), ("answer", "2020-11-19"),
            ("answer", 2.75),
            ("project_id", "PRJ-6C3E1089F38D"),
            ("entity_0", "ENT-5C0C78138EBD"),
            ("event_id", "EVT-E6BD31819766"),
            ("entity_final", "City of Alderwick"),
            ("case_id", "Dossier-X"),
        )
        for field, value in values:
            for terminal in (False, True):
                with self.subTest(field=field, value=value, terminal=terminal):
                    contract = {
                        "macro_is_terminal": terminal,
                        "exact_oracle_answer": [{field: value}],
                        "answer_required_literals": [str(value)],
                    }
                    self.assertEqual(_o1_answer_issues(str(value), contract), [])
                    self.assertEqual(
                        _exact_single_field_scalar_text(value, contract),
                        str(value),
                    )
                    self.assertEqual(
                        _o1_answer_issues("not the answer", contract),
                        ["answer_missing_required_values:" + str(value)],
                    )
                    self.assertTrue(_o1_answer_issues(
                        "A different answer is recorded here.", contract,
                    ))
        multi_field = {
            "exact_oracle_answer": [{
                "duration_days": 96, "midpoint_date": "2013-11-02",
            }],
            "answer_required_literals": ["96", "2013-11-02"],
        }
        self.assertIsNone(_exact_single_field_scalar_text("96", multi_field))
        self.assertEqual(_o1_answer_issues("96", multi_field),
                         ["answer_missing_required_values:2013-11-02"])
        multi_row = {
            "exact_oracle_answer": [{"case_id": "A"}, {"case_id": "B"}],
            "answer_required_literals": ["A", "B"],
        }
        self.assertIsNone(_exact_single_field_scalar_text("A", multi_row))
        self.assertEqual(_o1_answer_issues("A", multi_row),
                         ["answer_missing_required_values:B"])

    def test_o1_answer_guard_accepts_short_grounded_non_scalar_prose(self):
        from environment.trajectory_synthesis.subagent.report.validation import _o1_answer_issues
        contract = {
            "exact_oracle_answer": [{"answer": "yes"}],
            "answer_required_literals": ["yes"],
        }
        self.assertEqual(_o1_answer_issues("yes.", contract), [])
        self.assertEqual(_o1_answer_issues("  ", contract),
                         ["answer_invalid_length_or_type"])
        self.assertEqual(_o1_answer_issues(None, contract),
                         ["answer_invalid_length_or_type"])
        self.assertEqual(_o1_answer_issues("x" * 6501, contract),
                         ["answer_invalid_length_or_type"])
        self.assertEqual(_o1_answer_issues("no", contract),
                         ["answer_missing_required_values:yes"])

    def test_exact_structured_inner_oracle_answers_can_be_rendered(self):
        """Qwen emitted {'difference':186,...}; Oracle wraps it in 'answer'."""
        from environment.trajectory_synthesis.subagent.report.validation import _exact_structured_o1_answer, _o1_answer_issues
        cases = [
            {"difference": 186, "higher_source": "first"},
            {"duration_days": 213, "entity": "Lakehurst Region",
             "observation_count": 5},
        ]
        for answer in cases:
            with self.subTest(answer=answer):
                contract = {
                    "exact_oracle_answer": [{"answer": deepcopy(answer)}],
                    "answer_required_literals": [
                        str(v) for v in answer.values()
                    ],
                }
                result = _exact_structured_o1_answer(answer, contract)
                self.assertIsInstance(result, str)
                self.assertEqual(_o1_answer_issues(result, contract), [])
                for field, value in answer.items():
                    self.assertIn(field.replace("_", " "), result)
                    self.assertIn(str(value), result)
                for key in answer:
                    incorrect = dict(answer, **{key: "wrong"})
                    self.assertIsNone(
                        _exact_structured_o1_answer(incorrect, contract)
                    )
                    self.assertIsNone(_exact_structured_o1_answer(
                        {k: v for k, v in answer.items() if k != key},
                        contract,
                    ))
                self.assertIsNone(_exact_structured_o1_answer(
                    dict(answer, invented_field="unverified"), contract,
                ))
        contract = {
            "exact_oracle_answer": [{"answer": {"difference": 186}}],
            "answer_required_literals": ["186"],
        }
        self.assertIsNone(_exact_structured_o1_answer(
            {"difference": 186.0}, contract,
        ))
        # Directly serialized multi-record Oracle data is also accepted
        # only if every typed row matches, including repeated rows.
        rows = [{"case_id": "Dossier-A"}, {"case_id": "Dossier-B"}]
        list_contract = {
            "exact_oracle_answer": rows,
            "answer_required_literals": ["Dossier-A", "Dossier-B"],
        }
        self.assertIn("Dossier-B", _exact_structured_o1_answer(
            list(reversed(rows)), list_contract,
        ))
        self.assertIsNone(_exact_structured_o1_answer(
            [rows[0]], list_contract,
        ))

    def test_verified_structured_answer_survives_critic_and_publication(self):
        from environment.task_construction.planning.goal_plan import sample_output
        ordinal = next(
            i for i in range(64)
            if sample_output(17, i)["kind"] == "structured_multi_field"
        )
        realized = realize_scene(scene(ordinal, "medium"))
        record = next(
            row for row in realized["macro_tasks"]
            if row["macro_task_id"] == realized["terminal_macro_task_id"]
        )
        self.assertEqual(record["output_schema"], ["answer"])
        raw = record["answer"][0]["answer"]
        self.assertIsInstance(raw, dict)

        class ExactObjectAuthor:
            def complete_json(self, system, payload):
                contract = json.loads(payload)["frozen_task_and_evidence"]
                return {
                    "answer": deepcopy(raw),
                    "summary": _mock_o1_draft(contract)["summary"],
                    "trace_summary": _mock_o1_draft(contract)["trace_summary"],
                }

        critic = ReportCritic()
        published, info = author_critic_report(
            record, question=None, author=ExactObjectAuthor(),
            critic=critic, is_terminal=True, max_revisions=0,
           
        )
        self.assertEqual(info["status"], "accepted", info)
        from environment.trajectory_synthesis.subagent.report.author import requires_cited_result
        if requires_cited_result(record, is_terminal=True):
            self.assertEqual(published["finish_result"]["result"], code_owned_result(record))
            self.assertFalse(info["verified_structured_answer_rendered"])
        else:
            self.assertTrue(info["verified_structured_answer_rendered"])
        self.assertEqual(published["answer"], record["answer"])
        self.assertEqual(published["answer_with_provenance"],
                         record["answer_with_provenance"])
        self.assertIsInstance(published["finish_result"]["result"], str)
        self.assertEqual(len(critic.calls), 1)
        self.assertEqual(
            critic.calls[0]["candidate_finish"]["result"],
            published["finish_result"]["result"],
        )

    def test_public_source_ids_not_confused_with_internal_macro_ids(self):
        from environment.trajectory_synthesis.subagent.report.validation import _guard, _o1_answer_requirements
        from environment.trajectory_synthesis.subagent.report.contract import _teacher_contract
        record = realize_scene(scene(0, "medium"))["macro_tasks"][0]
        contract = _teacher_contract(record, question=None, is_terminal=False)
        contract["requires_o1_answer"] = True
        contract["answer_required_literals"] = _o1_answer_requirements(record)
        contract["all_evidence_refs"] = list({
            ref for step in record["trace_summary"]["steps"]
            for ref in step["supporting_fact_refs"]
        } | set(record["trace_summary"]["answer_supporting_fact_refs"]))
        contract["available_provenance_sources"] = ["M3_a", "M3_b", "relation_2"]
        contract["source_context"] = [
            {"source_id": s, "title": s}
            for s in contract["available_provenance_sources"]
        ]
        draft = _mock_o1_draft(contract)
        candidate = {
            "result": draft["answer"],
            "summary": (
                "Compared the provided observations from M3_a and M3_b "
                "to identify the corresponding records in relation_2."
            ),
            "trace_summary": draft["trace_summary"],
            "status": "done",
        }
        self.assertNotIn(
            "summary_technical_execution_jargon", _guard(candidate, contract),
        )
        for source_name in ("M3_c", "M3_op01", "relation_99"):
            with self.subTest(source_name=source_name):
                wrong = dict(candidate, summary=(
                    "Checked the previously unlisted source "
                    + source_name + " for relevant records."
                ))
                self.assertIn(
                    "summary_technical_execution_jargon",
                    _guard(wrong, contract),
                )
        wrong = dict(candidate, summary=(
            "This Macro used the Oracle to verify all possible records."
        ))
        errors = _guard(wrong, contract)
        self.assertIn("summary_technical_execution_jargon", errors)
        self.assertIn("summary_internal_teacher_jargon", errors)

    def test_multi_source_filters_are_attributed_to_their_sources(self):
        from environment.trajectory_synthesis.subagent.report.contract import _source_scoped_filter_steps
        from environment.trajectory_synthesis.subagent.report.prompts import SUBAGENT_REPORT_CRITIC_SYSTEM
        steps = [
            {"operation": "lookup_by_key", "source_id": "M3_a",
             "action": "Retrieve a record from M3_a"},
            {"operation": "filter_eq", "source_id": None,
             "action": "Keep rows whose cue equals 'departure'"},
            {"operation": "project", "source_id": None,
             "action": "Keep case_id"},
            {"operation": "lookup_by_key", "source_id": "M3_b",
             "action": "Retrieve a record from M3_b"},
            {"operation": "filter_eq", "source_id": None,
             "action": "Keep rows whose cue equals 'interview'"},
            {"operation": "join", "source_id": None,
             "action": "Align the two inputs"},
            {"operation": "filter_eq", "source_id": None,
             "action": "Keep rows whose cue equals 'unattributed'"},
        ]
        self.assertEqual(_source_scoped_filter_steps(steps), [
            {"step_number": 2, "source_id": "M3_a",
             "condition": "Keep rows whose cue equals 'departure'"},
            {"step_number": 5, "source_id": "M3_b",
             "condition": "Keep rows whose cue equals 'interview'"},
        ])
        self.assertIn("source_scoped_filter_steps",
                      SUBAGENT_REPORT_CRITIC_SYSTEM)

    def test_terminal_short_answer_passes_review_without_oracle_drift(self):
        from environment.task_construction.planning.goal_plan import sample_output
        # Pick a scalar date rather than an unrelated multi-field Goal.
        # Dictionary string renderings can be naturalized (field labels
        # with underscores become spaces); that is not the short-answer
        # behavior under test.
        ordinal = next(
            i for i in range(64)
            if sample_output(17, i)["kind"] == "date_time"
        )
        records = realize_scene(scene(ordinal, "medium"))["macro_tasks"]
        terminal = next(
            record for record in records
            if record["output_schema"] == ["answer"]
        )
        expected = str(terminal["answer"][0]["answer"])
        self.assertLess(len(expected), 18)
        self.assertEqual(len(terminal["answer"]), 1)

        class ShortAnswerAuthor:
            def complete_json(self, system_prompt, user_prompt):
                contract = json.loads(user_prompt)["frozen_task_and_evidence"]
                return {
                    "answer": expected,
                    "summary": _mock_o1_draft(contract)["summary"],
                    "trace_summary": _mock_o1_draft(contract)["trace_summary"],
                }

        critic = ReportCritic()
        published, status = author_critic_report(
            terminal, question=None, author=ShortAnswerAuthor(),
            critic=critic, max_revisions=0, is_terminal=True,
           
        )
        self.assertEqual(status["status"], "accepted", status)
        self.assertEqual(status["attempts"], 1)
        from environment.trajectory_synthesis.subagent.report.author import requires_cited_result
        self.assertEqual(published["finish_result"]["result"],
                         code_owned_result(terminal) if requires_cited_result(terminal, is_terminal=True) else expected)
        self.assertEqual(published["answer"], terminal["answer"])
        self.assertEqual(published["answer_with_provenance"],
                         terminal["answer_with_provenance"])
        self.assertEqual(len(critic.calls), 1)

    def test_exact_short_intermediate_handoff_survives_review(self):
        """Public Main history must receive the intact short PRJ identifier."""
        record = next(
            row for row in realize_scene(scene(42, "medium"))["macro_tasks"]
            if row["output_schema"] == ["project_id"]
        )
        expected = record["answer"][0]["project_id"]
        self.assertLess(len(expected), 18)

        class ExactKeyAuthor:
            def complete_json(self, system_prompt, user_prompt):
                contract = json.loads(user_prompt)["frozen_task_and_evidence"]
                return {
                    "answer": expected,
                    "summary": _mock_o1_draft(contract)["summary"],
                    "trace_summary": _mock_o1_draft(contract)["trace_summary"],
                }

        critic = ReportCritic()
        published, info = author_critic_report(
            record, question=None, author=ExactKeyAuthor(),
            critic=critic, max_revisions=0, is_terminal=False,
           
        )
        self.assertEqual(info["status"], "accepted", info)
        self.assertEqual(info["attempts"], 1)
        self.assertEqual(published["finish_result"]["result"], code_owned_result(record))
        self.assertEqual(critic.calls[0]["candidate_finish"]["result"], code_owned_result(record))
        self.assertEqual(published["answer"], record["answer"])
        self.assertEqual(published["answer_with_provenance"],
                         record["answer_with_provenance"])
        self.assertEqual(len(critic.calls), 1)

    def test_exact_numeric_json_answer_is_coerced_only_when_verified(self):
        """The local model can JSON-decode a short answer as a bare float."""
        from environment.task_construction.planning.goal_plan import sample_output
        ordinal = next(
            i for i in range(64)
            if sample_output(17, i)["kind"] == "single_number"
        )
        record = next(
            row for row in realize_scene(scene(ordinal, "medium"))["macro_tasks"]
            if row["output_schema"] == ["answer"]
        )
        numeric = record["answer"][0]["answer"]
        self.assertIn(type(numeric), (int, float))

        class NumericAuthor:
            def complete_json(self, system_prompt, user_prompt):
                contract = json.loads(user_prompt)["frozen_task_and_evidence"]
                return {
                    "answer": numeric,
                    "summary": _mock_o1_draft(contract)["summary"],
                    "trace_summary": _mock_o1_draft(contract)["trace_summary"],
                }

        reviewed, info = author_critic_report(
            record, question=None, author=NumericAuthor(),
            critic=ReportCritic(), max_revisions=0, is_terminal=True,
           
        )
        self.assertEqual(info["status"], "accepted", info)
        from environment.trajectory_synthesis.subagent.report.author import requires_cited_result
        self.assertEqual(reviewed["finish_result"]["result"],
                         code_owned_result(record) if requires_cited_result(record, is_terminal=True) else str(numeric))
        self.assertEqual(reviewed["answer"], record["answer"])

    def test_task_plan_preserves_question_observation_descriptions(self):
        source_scene = scene(0, "medium")
        source = source_scene["world"]["sources"]
        self.assertTrue(any(
            observation.get("observed_content")
            for item in source.values()
            for observation in item["observations"]
        ))
        record = realize_scene(source_scene)["macro_tasks"][0]
        sources = record["trace_summary"]["source_context"]
        self.assertTrue(sources)
        self.assertTrue(all(
            item["title"] and item["purpose"] and item["modality"]
            for item in sources
        ))
        atoms = [
            atom
            for step in record["trace_summary"]["steps"]
            for atom in step["evidence_atoms"]
        ]
        self.assertTrue(any(atom.get("observed_content") for atom in atoms))
        self.assertTrue(any(atom.get("observation_semantics") for atom in atoms))

    def test_o1_guard_keeps_domain_project_names_but_rejects_projection_ops(self):
        from environment.trajectory_synthesis.subagent.report.validation import _guard, _o1_answer_requirements
        from environment.trajectory_synthesis.subagent.report.contract import _teacher_contract
        record = realize_scene(scene(0, "medium"))["macro_tasks"][0]
        contract = _teacher_contract(
            record, question=None, is_terminal=False,
        )
        contract["requires_o1_answer"] = True
        contract["answer_required_literals"] = _o1_answer_requirements(
            record
        )
        contract["all_evidence_refs"] = list({
            ref for step in record["trace_summary"]["steps"]
            for ref in step["supporting_fact_refs"]
        } | set(record["trace_summary"]["answer_supporting_fact_refs"]))
        literals = ", ".join(contract["answer_required_literals"])
        natural = {
            "status": "done",
            "result": (
                "The project identifier register returned "
                + literals + ". Later qualification was not checked."
            ),
            "summary": (
                "The Project event ledger contains the recorded "
                "evidence relevant to this delegated inquiry."
            ),
            "trace_summary": (
                "- Consulted the Project event ledger and Project "
                "reference report A for the assigned evidence.\n"
                "- Compared the named project identifier against "
                "the supplied source annotations.\n"
                "- Returned the project association without "
                "claiming any later qualification."
            ),
        }
        problems = _guard(natural, contract)
        self.assertFalse(
            any("technical_execution_jargon" in problem
                for problem in problems),
            problems,
        )
        improper = dict(natural, trace_summary=(
            natural["trace_summary"]
            + "\n- Projected the source rows into a new table."
        ))
        self.assertIn(
            "trace_summary_technical_execution_jargon",
            _guard(improper, contract),
        )

    def test_pending_source_disagreement_check_is_not_a_positive_claim(self):
        from environment.trajectory_synthesis.subagent.report.scope import (
            macro_claim_issues,
        )
        contract = {"reported_year_disagreement_established": False}
        negative = (
            "This is an intermediate finding; later eligibility, "
            "comparison, or source-disagreement checks were not completed."
        )
        self.assertEqual(
            macro_claim_issues(negative, contract), []
        )
        self.assertIn(
            "claims_unverified_independent_report_disagreement",
            macro_claim_issues(
                "The two report sources have a confirmed disagreement.",
                contract,
            ),
        )

    def test_o1_guard_rejects_missing_values_and_fabricated_tool_actions(self):
        from environment.trajectory_synthesis.subagent.report.validation import _guard, _o1_answer_requirements
        from environment.trajectory_synthesis.subagent.report.contract import _teacher_contract
        row = realize_scene(scene(0, "medium"))["macro_tasks"][0]
        contract = _teacher_contract(row, question=None, is_terminal=False)
        contract["requires_o1_answer"] = True
        contract["answer_required_literals"] = _o1_answer_requirements(row)
        contract["all_evidence_refs"] = row["trace_summary"][
            "answer_supporting_fact_refs"
        ] + [
            ref for step in row["trace_summary"]["steps"]
            for ref in step["supporting_fact_refs"]
        ]
        draft = _mock_o1_draft(contract)
        candidate = {
            "result": draft["answer"],
            "summary": "Reviewed the supplied evidence and checked its local clues.",
            "status": "done",
        }
        self.assertIn(
            "trace_summary_invalid_length_or_type",
            _guard(candidate, contract),
        )
        missing = dict(candidate)
        missing["result"] = "The investigation reported matching records."
        missing["trace_summary"] = draft["trace_summary"]
        self.assertTrue(any(
            "answer_missing_required_values" in issue
            for issue in _guard(missing, contract)
        ))
        technical = dict(
            candidate,
            trace_summary=(
                "- I scanned M1_a and projected case_id values.\n"
                "- I joined two workproducts in the Oracle.\n"
                "- The operator steps returned matching records."
            ),
        )
        self.assertTrue(any(
            "technical_execution_jargon" in issue
            for issue in _guard(technical, contract)
        ))
        invented = dict(
            candidate,
            trace_summary=(
                "- Watched the video and searched the internet.\n"
                "- Retrieved a website not present in the evidence.\n"
                "- Returned the observations as matching records."
            ),
        )
        self.assertTrue(any(
            "claims_unperformed_tool_or_media_action" in issue
            for issue in _guard(invented, contract)
        ))

    def test_clean_subagent_success_language_is_allowed_but_tool_fiction_is_not(self):
        """Real O1 traces use positive self-assessment without needing a template."""
        from environment.trajectory_synthesis.subagent.report.validation import _guard, _o1_answer_requirements
        from environment.trajectory_synthesis.subagent.report.contract import _teacher_contract
        from environment.trajectory_synthesis.subagent.report.prompts import SUBAGENT_REPORT_AUTHOR_SYSTEM, SUBAGENT_REPORT_CRITIC_SYSTEM
        record = realize_scene(scene(0, "medium"))["macro_tasks"][0]
        contract = _teacher_contract(record, question=None, is_terminal=False)
        contract["requires_o1_answer"] = True
        contract["answer_required_literals"] = _o1_answer_requirements(record)
        contract["all_evidence_refs"] = list({
            ref for step in record["trace_summary"]["steps"]
            for ref in step["supporting_fact_refs"]
        } | set(record["trace_summary"]["answer_supporting_fact_refs"]))
        draft = _mock_o1_draft(contract)
        positive = {
            "status": "done",
            "result": draft["answer"],
            "summary": (
                "Successfully reviewed the supplied observations and "
                "correctly identified the records requested by this task. "
                "The resulting handoff is ready for subsequent checks."
            ),
            "trace_summary": (
                draft["trace_summary"] + "\n"
                "- No problems or hallucinations were encountered in "
                "the evidence-grounded handoff; later qualification "
                "remains unchecked."
            ),
        }
        self.assertEqual(_guard(positive, contract), [])
        positive["summary"] = (
            "The task was completed efficiently using the supplied "
            "observations and returned the requested matching records "
            "without assuming later eligibility."
        )
        self.assertEqual(_guard(positive, contract), [])

        fabricated = dict(positive, summary=(
            positive["summary"] +
            " I additionally used VideoAnalysisAction to verify the entries."
        ))
        self.assertIn(
            "summary_claims_unperformed_tool_or_media_action",
            _guard(fabricated, contract),
        )
        fabricated_trace = dict(positive, trace_summary=(
            positive["trace_summary"] +
            "\n- Successfully searched the internet for extra proof."
        ))
        self.assertIn(
            "trace_summary_claims_unperformed_tool_or_media_action",
            _guard(fabricated_trace, contract),
        )
        self.assertIn("OPTIONAL", SUBAGENT_REPORT_AUTHOR_SYSTEM)
        self.assertIn("do not copy a fixed success checklist",
                      SUBAGENT_REPORT_AUTHOR_SYSTEM)
        self.assertIn("Do not fail a report merely",
                      SUBAGENT_REPORT_CRITIC_SYSTEM)

    def test_trusted_receives_o1_answer_and_trace(self):
        from environment.trajectory_synthesis.main.trajectory_builder import _main_report
        record = realize_scene(scene(0, "medium"))["macro_tasks"][0]
        class GroundedAuthor:
            def complete_json(self, system_prompt, user_prompt):
                return _mock_o1_draft(json.loads(user_prompt)[
                    "frozen_task_and_evidence"
                ])
        author, critic = GroundedAuthor(), ReportCritic()
        reviewed, info = author_critic_report(
            record, question=None, author=author, critic=critic,
            max_revisions=0,
        )
        self.assertEqual(info["status"], "accepted", info)
        delivered = _main_report(
            reviewed, {"task_instruction": "Review the supplied reference records"},
            0, model_alias="model_1",
        )
        self.assertEqual(delivered["finish_result"]["result"],
                         reviewed["finish_result"]["result"])
        self.assertEqual(delivered["trace_summary"],
                         reviewed["trace_summary"]["narrative"])
        from environment.evidence_intervention.reporting.surface import delivered_records
        self.assertEqual(delivered_records(delivered["finish_result"]["result"]),
                         record["answer_with_provenance"])
        self.assertIsInstance(delivered["trace_summary"], str)
        self.assertNotIn("evidence_atoms", delivered)
        self.assertNotIn("answer_with_provenance", delivered)
        self.assertIn("trace_summary",
                      critic.calls[0]["candidate_finish"])

    def test_config_has_model_roles_and_does_not_break_oracle_mode(self):
        cfg = load_config(DEFAULT_CONFIG)
        self.assertEqual(cfg["author_model"], "local-qwen3.5-9b-1")
        self.assertEqual(cfg["subagent_max_revisions"], 2)
        self.assertEqual(cfg["critic_model"], "local-qwen3.5-9b-1")


class ReportingBatchTests(unittest.TestCase):
    def _teacher_inputs(self, root, ids):
        teacher_path = root / "oracle.jsonl"
        index_path = root / "index.jsonl"
        with (teacher_path.open("w", encoding="utf-8") as out,
              index_path.open("w", encoding="utf-8") as index):
            for i in ids:
                result = realize_scene(scene(i, "medium"))
                index.write(json.dumps({
                    k: v for k, v in result.items() if k != "macro_tasks"
                }, ensure_ascii=False) + "\n")
                for task in result["macro_tasks"]:
                    out.write(json.dumps(task, ensure_ascii=False) + "\n")
        return teacher_path, index_path

    def test_complete_scene_atomic_acceptance_and_failure(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            subtasks, index = self._teacher_inputs(root, [27, 28])
            target_task = next(
                json.loads(line) for line in subtasks.read_text().splitlines()
                if json.loads(line)["scene_task_id"] == scene(28)["task_id"]
            )
            fail_signature = json.dumps(target_task["answer"], sort_keys=True)
            author = ReportAuthor(fail_signature=fail_signature)
            summary = naturalize_subtasks(
                source_subtasks=subtasks, source_scene_index=index,
                output_dir=root / "reviewed", api_base="http://unused/v1",
                model="mock", workers=3, max_revisions=0,
                no_progress=True, diagnostics=True,
                clients=(author, ReportCritic()),
            )
            self.assertEqual(summary["status"], "partial")
            self.assertEqual(summary["attempted_scenes"], 2)
            self.assertEqual(summary["accepted_scenes"], 1)
            self.assertEqual(summary["failed_scenes"], 1)
            self.assertGreater(summary["author_critic_failed_macros"], 0)
            rows = [
                json.loads(line) for line in
                (root / "reviewed/subtasks.jsonl").read_text().splitlines()
            ]
            self.assertTrue(rows)
            self.assertEqual({x["scene_task_id"] for x in rows},
                             {scene(27, "medium")["task_id"]})
            self.assertTrue(all("finish_result" in x for x in rows))
            self.assertEqual(len((root / "reviewed/scene_index.jsonl")
                                 .read_text().splitlines()), 1)
            self.assertEqual(len((root / "reviewed/failed.jsonl")
                                 .read_text().splitlines()), 1)
            all_reviews = [
                json.loads(line) for line in
                (root / "reviewed/private/diagnostics/review_audit.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(all_reviews), summary["attempted_macro_tasks"])
            self.assertTrue(any(
                row["status"] == "accepted" for row in all_reviews
            ))
            self.assertTrue(any(
                row["status"] == "failed" for row in all_reviews
            ))
            with self.assertRaises(FileExistsError):
                naturalize_subtasks(
                    source_subtasks=subtasks, source_scene_index=index,
                    output_dir=root / "reviewed",
                    api_base="http://unused/v1", model="mock",
                    clients=(ReportAuthor(), ReportCritic()),
                    no_progress=True,
                )

    def test_streaming_macro_journal_and_completed_scene_publication(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            oracle, index = self._teacher_inputs(root, [36, 37])
            output = root / "reports"
            class ObservingAuthor(ReportAuthor):
                def complete_json(self, system_prompt, user_prompt):
                    result = super().complete_json(system_prompt, user_prompt)
                    if len(self.calls) > 1:
                        audit = output / "private/diagnostics/review_audit.jsonl"
                        if audit.exists():
                            self.saw_prior_audit = bool(audit.read_text().strip())
                    return result
            author = ObservingAuthor()
            completed = naturalize_subtasks(
                source_subtasks=oracle, source_scene_index=index,
                output_dir=output, api_base="http://mock/v1",
                model="mock", clients=(author, ReportCritic()),
                workers=1, no_progress=True, flush_every=1, diagnostics=True,
            )
            self.assertEqual(completed["status"], "done")
            self.assertTrue(getattr(author, "saw_prior_audit", False))
            self.assertEqual(
                len((output / "subagent_reports_accepted.jsonl").read_text().splitlines()),
                completed["author_critic_passed_macros"],
            )
            self.assertEqual(
                len((output / "private/diagnostics/review_audit.jsonl").read_text().splitlines()),
                completed["attempted_macro_tasks"],
            )
            self.assertEqual(
                len((output / "scene_index.jsonl").read_text().splitlines()), 2,
            )
            self.assertEqual(completed["completed_macro_tasks"],
                             completed["attempted_macro_tasks"])

    def test_interrupted_reports_resume_without_recalling_persisted_macros(self):
        from environment.trajectory_synthesis.subagent.naturalize import (
            run_ordered as real_run_ordered,
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            oracle, index = self._teacher_inputs(root, [38, 39])
            output = root / "reports"
            scenes = [
                json.loads(line) for line in index.read_text().splitlines()
            ]
            stopping_at = scenes[0]["macro_task_count"] - 1
            class Interrupted(RuntimeError):
                pass
            def truncate_after_scene(*args, **kwargs):
                prior_on_commit = kwargs["on_commit"]
                def after_commit(index, ok, row, meta):
                    prior_on_commit(index, ok, row, meta)
                    if index == stopping_at:
                        raise Interrupted("simulated process stop")
                kwargs["on_commit"] = after_commit
                return real_run_ordered(*args, **kwargs)

            with patch(
                "environment.trajectory_synthesis.subagent.naturalize.run_ordered",
                side_effect=truncate_after_scene,
            ):
                with self.assertRaises(Interrupted):
                    naturalize_subtasks(
                        source_subtasks=oracle, source_scene_index=index,
                        output_dir=output, api_base="http://mock/v1",
                        model="mock", clients=(ReportAuthor(), ReportCritic()),
                        workers=1, no_progress=True,
                    )
            # The first complete DAG must already be visible, even when
            # no additional scene has completed.
            self.assertEqual(
                len((output / "scene_index.jsonl").read_text().splitlines()), 1
            )
            self.assertEqual(
                len((output / "subtasks.jsonl").read_text().splitlines()),
                scenes[0]["macro_task_count"],
            )
            checkpoint = json.loads(
                (output / "subagent_reports_progress.json").read_text()
            )
            self.assertEqual(checkpoint["completed"], stopping_at + 1)
            self.assertEqual(
                json.loads((output / "summary.json").read_text())["status"],
                "running",
            )
            with self.assertRaises(StreamingError):
                naturalize_subtasks(
                    source_subtasks=oracle, source_scene_index=index,
                    output_dir=output, api_base="http://mock/v1",
                    model="other", clients=(ReportAuthor(), ReportCritic()),
                    workers=1, no_progress=True,
                    overwrite=False,
                )
            resumed_author = ReportAuthor()
            final = naturalize_subtasks(
                source_subtasks=oracle, source_scene_index=index,
                output_dir=output, api_base="http://mock/v1",
                model="mock", clients=(resumed_author, ReportCritic()),
                workers=1, no_progress=True,
            )
            self.assertEqual(final["status"], "done")
            self.assertEqual(final["accepted_scenes"], 2)
            self.assertEqual(len(resumed_author.calls),
                             final["attempted_macro_tasks"] - stopping_at - 1)
            self.assertEqual(
                len((output / "subtasks.jsonl").read_text().splitlines()),
                final["published_macro_tasks"],
            )
            with self.assertRaises(FileExistsError):
                naturalize_subtasks(
                    source_subtasks=oracle, source_scene_index=index,
                    output_dir=output, api_base="http://mock/v1",
                    model="mock", clients=(ReportAuthor(), ReportCritic()),
                    workers=1, no_progress=True,
                )

    def test_successful_batch_retains_one_response_per_oracle_macro(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source, idx = self._teacher_inputs(root, [30])
            summary = naturalize_subtasks(
                source_subtasks=source, source_scene_index=idx,
                output_dir=root / "natural", api_base="http://unused/v1",
                model="mock", clients=(ReportAuthor(), ReportCritic()),
                no_progress=True,
            )
            self.assertEqual(summary["status"], "done")
            self.assertEqual(summary["failed_scenes"], 0)
            self.assertEqual(summary["attempted_macro_tasks"],
                             summary["published_macro_tasks"])
            self.assertEqual(summary["author_critic_failed_macros"], 0)


if __name__ == "__main__":
    unittest.main()
