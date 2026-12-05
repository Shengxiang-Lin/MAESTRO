"""Regression tests: Trusted Main writes task prose but never schedules new work."""
from __future__ import annotations

from copy import deepcopy
import json
import unittest

from environment.trajectory_synthesis.main.action.assignment import _assignment, proposed_template_action
from environment.trajectory_synthesis.main.action.validation import (
    _trusted_main_task_prose_issues, _trusted_main_compile_task_prose, _trusted_main_task_prose_repair_guidance, trusted_main_reasoning_issues,
)
from environment.trajectory_synthesis.main.action.delegation import _author_delegation, _DelegationMode
from environment.trajectory_synthesis.main.action.prompts import TRUSTED_MAIN_TASK_PROSE_AUTHOR_SYSTEM
from environment.trajectory_synthesis.main.prompt_renderer import (
    source_catalog, o1_prompt_from_turn, trusted_author_context,
)
from environment.trajectory_synthesis.main.trajectory_builder import build_canonical_episode
from environment.tests.task_fixtures import current_scene, canonical_fixture, canonical_reviewed_rows


def author_task_prose(assignments):
    result = []
    for item in assignments:
        sources = item.get("allowed_source_ids", [])
        names = item.get("public_source_descriptions", [])
        if sources:
            named = "; ".join(
                obj["source_id"] + " (" + obj["title"] + ")"
                for obj in names
            )
            if not named:
                named = ", ".join(sources)
            task = (
                "Examine " + named + " for the documented observations "
                "relevant to the current investigation. Establish the "
                "requested evidence with exact identifying details and "
                "preserve the associations for subsequent checks."
            )
        else:
            task = (
                "Cross-check the already returned observations, using "
                "the matching identifiers to derive the specifically "
                "requested result without inventing new source material."
            )
        if item.get("semantic_contract"):
            task = "Review the documented observations. " + item["reference_instruction"]
        context = (
            "This follows the reported findings from the earlier Sub-Agent "
            "handoff. Use the returned records as evidence, not as a "
            "justification for unperformed future checks."
            if item.get("requires_upstream_result") else
            "Use the user-provided clues and the assigned evidence "
            "descriptions. No earlier Sub-Agent retrieval is assumed."
        )
        result.append({"task_instruction": task, "context": context})
    return result


class TaskProseAuthor:
    def __init__(self):
        self.requests = []

    def complete_json(self, system, payload):
        body = json.loads(payload)
        self.requests.append(body)
        if "pending_investigations" not in body:
            return {"reasoning": (
                "The visible Sub-Agent findings provide the requested "
                "answer and its supporting source evidence."
            )}
        return {
            "reasoning": (
                "The required source investigations are ready to run "
                "using only the information currently available. I will "
                "delegate the assigned evidence work and use the reported "
                "findings for the next dependency-safe step."
            ),
            "tasks": author_task_prose(body["pending_investigations"]),
        }


class PassingCritic:
    def __init__(self):
        self.requests = []

    def complete_json(self, system, payload):
        self.requests.append(json.loads(payload))
        return {
            "verdict": "pass", "grounded": True,
            "assignment_fidelity": True, "o1_style": True,
        }


class CriticDispatchBoundaryTests(unittest.TestCase):
    def test_action_modules_own_their_implementation(self):
        from environment.trajectory_synthesis.main.action import (
            assignment, completion, delegation, prompts, review, validation,
        )
        self.assertEqual(delegation.author_canonical_delegation.__module__, delegation.__name__)
        self.assertEqual(delegation.author_evidence_reasoning.__module__, delegation.__name__)
        self.assertEqual(completion.author_complete_action.__module__, completion.__name__)
        self.assertEqual(assignment._assignment.__module__, assignment.__name__)
        self.assertEqual(validation.action_issues.__module__, validation.__name__)
        self.assertEqual(validation.completion_issues.__module__, validation.__name__)
        self.assertEqual(review._critic_review_passes.__module__, review.__name__)
        self.assertTrue(prompts.TRUSTED_MAIN_REASONING_AUTHOR_SYSTEM)

    """Do not let a Critic redesign a code-frozen Trusted Main investigation."""

    @staticmethod
    def _assignment_and_prompt():
        scene = current_scene(0)
        target = next(
            item for item in scene["macro_graph"]["tasks"]
            if item["source_ids"] and not item["depends_on"]
        )
        return (_assignment(target, source_catalog(scene), {}),
                trusted_author_context(scene, "", attempt=1, max_attempts=16))

    def test_out_of_scope_split_gets_second_review_not_auto_accept(self):
        assignment, prompt = self._assignment_and_prompt()
        class InitiallyOutOfScopeCritic:
            def __init__(self, second_pass=True):
                self.requests = []
                self.second_pass = second_pass

            def complete_json(self, system, payload):
                self.requests.append((system, json.loads(payload)))
                if len(self.requests) == 1 or not self.second_pass:
                    return {
                        "verdict": "fail", "grounded": False,
                        "assignment_fidelity": False, "o1_style": True,
                        "reason": "Split the task into two independent rounds.",
                        "repair_hint": "Split the task; the current lookup "
                                       "cannot be done in one task.",
                    }
                return {
                    "verdict": "pass", "grounded": True,
                    "assignment_fidelity": True, "o1_style": True,
                }

        critic = InitiallyOutOfScopeCritic()
        action, status = _author_delegation(
            assignments=[assignment], prompt=prompt,
            author=TaskProseAuthor(), critic=critic,
            mode=_DelegationMode.TASK_PROSE, max_revisions=0,
            author_system=TRUSTED_MAIN_TASK_PROSE_AUTHOR_SYSTEM,
        )
        self.assertEqual(status["status"], "accepted", status)
        self.assertTrue(status["critic_dispatch_scope_rereviewed"])
        self.assertEqual(len(critic.requests), 2)
        self.assertEqual(len(action["params"]["tasks"]), 1)
        self.assertEqual(action["params"]["tasks"][0]["model"],
                         assignment["model"])
        self.assertEqual(action["params"]["tasks"][0]["tools"],
                         assignment["tools"])
        self.assertEqual(
            critic.requests[1][1]["current_round_task_contract"][0][
                "output_fields"
            ], assignment["output_fields"],
        )

        stubborn = InitiallyOutOfScopeCritic(second_pass=False)
        rejected, status = _author_delegation(
            assignments=[assignment], prompt=prompt,
            author=TaskProseAuthor(), critic=stubborn,
            mode=_DelegationMode.TASK_PROSE, max_revisions=0,
        )
        self.assertIsNone(rejected)
        self.assertEqual(status["status"], "failed")
        self.assertEqual(len(stubborn.requests), 2)

    def test_legitimate_factual_error_has_no_out_of_scope_rereview(self):
        assignment, prompt = self._assignment_and_prompt()
        class EvidenceCritic:
            def __init__(self):
                self.calls = 0

            def complete_json(self, system, payload):
                self.calls += 1
                return {
                    "verdict": "fail", "grounded": False,
                    "assignment_fidelity": False, "o1_style": True,
                    "reason": "The authored prose claims a nationality "
                              "was identified from only a reference key.",
                    "repair_hint": "Remove the unsupported nationality claim.",
                }
        critic = EvidenceCritic()
        action, status = _author_delegation(
            assignments=[assignment], prompt=prompt,
            author=TaskProseAuthor(), critic=critic,
            mode=_DelegationMode.TASK_PROSE, max_revisions=0,
        )
        self.assertIsNone(action)
        self.assertEqual(status["status"], "failed")
        self.assertEqual(critic.calls, 1)

    def test_trusted_delegate_prompt_returns_to_stable_o1_scope(self):
        """Avoid the v3 instruction inflation and primed boilerplate."""
        prompt = TRUSTED_MAIN_TASK_PROSE_AUTHOR_SYSTEM
        self.assertIn("an actionable request", prompt)
        self.assertIn("which specific clue/identifier/date/relationship", prompt)
        self.assertIn("completed by\nthe compiler before review", prompt)
        self.assertIn("Parallel investigations need distinct", prompt)
        self.assertIn("include only the relevant handoff information", prompt)
        self.assertNotIn("25–700", prompt)
        self.assertIn("Do not write tool names, models or internal task identifiers", prompt)
        self.assertIn("An earlier successful intermediate lookup is not a failed task", prompt)
        self.assertNotIn("ALREADY ASSIGNED", prompt)
        self.assertNotIn("concrete evidence action", prompt)
        self.assertNotIn("next logical step", prompt)
        self.assertNotIn("the investigation has successfully", prompt)
        self.assertNotIn("fixed", prompt.casefold())
        self.assertNotIn("frozen", prompt.casefold())

    def test_trusted_completion_review_improvements_are_retained(self):
        """Prompt rollback must NOT roll back P1 or Completion review."""
        from environment.trajectory_synthesis.main.action.prompts import _COMPLETE_CRITIC_SYSTEM
        from environment.trajectory_synthesis.main.action.completion import author_complete_action
        self.assertIn("Main-Agent's AUTHORED", _COMPLETE_CRITIC_SYSTEM)
        self.assertIn("final answer", _COMPLETE_CRITIC_SYSTEM)
        self.assertIn("NOT submitted for your review", _COMPLETE_CRITIC_SYSTEM)
        self.assertIn("AUTHOR'S NEW REASONING", _COMPLETE_CRITIC_SYSTEM)
        self.assertTrue(callable(author_complete_action))


class FrozenTaskProseTests(unittest.TestCase):
    def test_rejects_internal_scheduler_language_not_grounded_domain_terms(self):
        """Actual 8/10 pilot leaked 'fixed task graph' into published reasoning."""
        observed = (
            "This batch executes the first parallel layer of the fixed "
            "dependency graph to retrieve case identifiers.",
            "The current fixed slot requires looking up the confirmed "
            "project key from the index.",
            "The fixed task graph requires a final synthesis step.",
            "The next fixed step is to examine the record ledger.",
            "The three frozen investigation slots can run together.",
        )
        for reason in observed:
            with self.subTest(reason=reason):
                self.assertIn(
                    "internal_orchestration_language",
                    trusted_main_reasoning_issues(reason, {}),
                )
        self.assertEqual(trusted_main_reasoning_issues(
            "The fixed deadline is 2025-01-01, so I will inspect the "
            "register to verify the dates.", {},
        ), [])
        self.assertEqual(trusted_main_reasoning_issues(
            "The observation points to a geographic dependency; I will "
            "check the regional register.", {},
        ), [])
        # The Trusted Main Author should no longer be primed by the terms
        # that caused the repeated public reasoning leak.
        self.assertNotIn("fixed", TRUSTED_MAIN_TASK_PROSE_AUTHOR_SYSTEM.casefold())
        self.assertNotIn("frozen", TRUSTED_MAIN_TASK_PROSE_AUTHOR_SYSTEM.casefold())

    def test_compiled_reference_preserves_current_operator_constraints(self):
        """The complete typed reference is valid; dropping its predicate is not."""
        for ordinal in range(24):
            scene = current_scene(ordinal)
            target = next((t for t in scene["macro_graph"]["tasks"]
                           if t["source_ids"] and not t["depends_on"]
                           and any(op["op"] in {"filter_eq", "filter_gte"}
                                   for op in t["operator_chain"])), None)
            if target is not None:
                break
        else:
            self.fail("No source-scoped filter fixture")
        assignment = _assignment(target, source_catalog(scene), {})
        contract = assignment["semantic_contract"]
        condition = contract["filters"][0]
        prompt = trusted_author_context(scene, "", attempt=1, max_attempts=16)
        draft = {
            "reasoning": "I will check the available source observations.",
            "tasks": [{
                "task_instruction": assignment["target_instruction"],
                "context": assignment["context"],
            }],
        }
        self.assertEqual(_trusted_main_task_prose_issues(
            draft, [assignment], prompt=prompt), [])
        changed = deepcopy(draft)
        changed["tasks"][0]["task_instruction"] = (
            "Inspect " + ", ".join(assignment["source_ids"])
            + " and report the requested records with their source associations."
        )
        self.assertIn("task_0_condition_missing:" + str(condition["step"]),
                      _trusted_main_task_prose_issues(
                          changed, [assignment], prompt=prompt))

    def test_identifier_and_missing_source_hints_are_public_and_scoped(self):
        from environment.trajectory_synthesis.main.action.validation import _trusted_main_task_prose_repair_guidance
        assignments = [{
            "target_instruction": (
                "Check relation_2 and relation_3 for the identifier "
                "PRJ-7B3A7218631A and return entity_final."
            ),
            "context": (
                "Previously returned result: Dossier-4d3d133040 is "
                "linked to PRJ-7B3A7218631A."
            ),
            "source_ids": ["relation_2", "relation_3"],
            "output_fields": ["entity_final"],
            "public_source_descriptions": [
                {"source_id": "relation_2", "title": "Relationship catalog"},
                {"source_id": "relation_3", "title": "Entity index"},
            ],
        }]
        failures = [{
            "stage": "trusted_main_task_prose_guard",
            "errors": [
                "task_0_invented_visible_identifier",
            ],
        }]
        guidance = _trusted_main_task_prose_repair_guidance(
            failures, assignments,
            visible_prompt=(
                "Question: Resolve the entity. Visible previous report "
                "identifies Dossier-4d3d133040 and PRJ-7B3A7218631A."
            ),
        )
        self.assertEqual(len(guidance), 1)
        full = " ".join(guidance)
        self.assertIn("PRJ-7B3A7218631A", full)
        self.assertIn("Dossier-4d3d133040", full)
        self.assertIn("do not guess or synthesize", full)
        self.assertNotIn("PRJ-UNSEEN-PRIVATE", full)
        self.assertNotIn("work_M", full)
        self.assertEqual(
            _trusted_main_task_prose_repair_guidance(
                [{"stage": "critic", "errors": [
                    "task_0_invented_visible_identifier",
                ]}], assignments, visible_prompt="Question...",
            ),
            [],
        )

    def test_identifier_repair_with_no_visible_id_does_not_guess(self):
        from environment.trajectory_synthesis.main.action.validation import _trusted_main_task_prose_repair_guidance
        assignment = {
            "target_instruction": "Inspect the public field notes for a clue.",
            "context": "No prior Sub-Agent results are available.",
            "source_ids": ["field_notes"],
            "output_fields": ["case_id"],
            "public_source_descriptions": [],
        }
        hints = _trusted_main_task_prose_repair_guidance(
            [{"stage": "trusted_main_task_prose_guard",
              "errors": ["task_0_invented_visible_identifier"]}],
            [assignment], visible_prompt="Find the field-note clue.",
        )
        self.assertEqual(len(hints), 1)
        self.assertIn("No matching concrete identifier is visible", hints[0])
        self.assertIn("Remove any invented ID", hints[0])

    def test_meta_reasoning_retries_without_leaking_internal_dispatch(self):
        scene = current_scene(0)
        target = next(
            t for t in scene["macro_graph"]["tasks"]
            if t["source_ids"] and not t["depends_on"]
        )
        assignment = _assignment(target, source_catalog(scene), {})

        class MetaThenGroundedAuthor:
            def __init__(self):
                self.requests = []

            def complete_json(self, system, payload):
                request = json.loads(payload)
                self.requests.append(request)
                return {
                    "reasoning": (
                        "The current fixed slot requires a lookup in the "
                        "available source records."
                        if not request.get("repair_guidance") else
                        "The named sources contain the observations needed "
                        "to identify the relevant case before checking "
                        "its linked records."
                    ),
                    "tasks": author_task_prose(
                        request["pending_investigations"]
                    ),
                }

        author, critic = MetaThenGroundedAuthor(), PassingCritic()
        action, status = _author_delegation(
            assignments=[assignment],
            prompt=trusted_author_context(scene, "", attempt=1, max_attempts=16),
            author=author, critic=critic, max_revisions=1,
            mode=_DelegationMode.TASK_PROSE,
            reasoning_guard=lambda value: trusted_main_reasoning_issues(value, {}),
            author_system=TRUSTED_MAIN_TASK_PROSE_AUTHOR_SYSTEM,
        )
        self.assertEqual(status["status"], "accepted", status)
        self.assertEqual(status["attempts"], 2)
        self.assertEqual(len(author.requests), 2)
        self.assertEqual(len(critic.requests), 1)
        self.assertEqual(
            trusted_main_reasoning_issues(action["reasoning"], {}), [],
        )
        self.assertTrue(any(
            "visible source clues" in guidance
            for guidance in author.requests[1]["repair_guidance"]
        ))
        template = proposed_template_action([assignment])
        self.assertEqual(action["params"]["tasks"][0]["model"],
                         template["params"]["tasks"][0]["model"])
        self.assertEqual(action["params"]["tasks"][0]["tools"],
                         template["params"]["tasks"][0]["tools"])

    def test_retry_hints_target_context_type_and_wrong_source(self):
        scene = current_scene(0)
        target = next(
            t for t in scene["macro_graph"]["tasks"]
            if t["source_ids"] and not t["depends_on"]
        )
        catalog = source_catalog(scene)
        assignment = _assignment(target, catalog, {})
        wrong_source = next(sid for sid in catalog if sid not in assignment["source_ids"])
        prompt = trusted_author_context(scene, "", attempt=1, max_attempts=16)
        # Make the alternative source name explicit in the public source list.
        prompt += "\n- " + wrong_source + " [table]: Another available source"
        wrong_instruction = (
            "Inspect " + wrong_source + " and return its documented records "
            "with complete supporting observations."
        )
        scope_error = "task_0_source_scope_unapproved:" + wrong_source
        failures = [{
            "stage": "trusted_main_task_prose_guard",
            "errors": [
                "task_0_authored_context_invalid",
                scope_error,
            ],
        }]
        guidance = _trusted_main_task_prose_repair_guidance(
            failures, [assignment],
        )
        self.assertEqual(len(guidance), 2)
        self.assertTrue(any("Return context as a string" in item for item in guidance))
        self.assertFalse(any("25–700" in item for item in guidance))
        self.assertTrue(any(
            assignment["source_ids"][0] in item for item in guidance
        ))
        self.assertTrue(any(
            assignment["output_fields"][0] in item for item in guidance
        ))
        self.assertFalse(any("work_M" in item for item in guidance))

        # Invalid context type must not hide an independent instruction error.
        simultaneous = _trusted_main_task_prose_issues({
            "reasoning": (
                "The current source investigation can establish "
                "the requested evidence using the provided clues."
            ),
            "tasks": [{
                "task_instruction": wrong_instruction,
                "context": None,
            }],
        }, [assignment], prompt=prompt)
        self.assertIn("task_0_authored_context_invalid", simultaneous)
        self.assertIn(scope_error, simultaneous)

        class RepairingAuthor:
            def __init__(self):
                self.requests = []

            def complete_json(self, system, payload):
                request = json.loads(payload)
                self.requests.append(request)
                if not request.get("repair_guidance"):
                    return {
                        "reasoning": (
                            "The current source investigation can establish "
                            "the requested evidence using the provided clues."
                        ),
                        "tasks": [{
                            "task_instruction": wrong_instruction,
                            "context": None,
                        }],
                    }
                slot = request["pending_investigations"][0]
                return {
                    "reasoning": (
                        "The current source investigation can establish "
                        "the requested evidence using the provided clues."
                    ),
                    "tasks": author_task_prose([slot]),
                }

        author = RepairingAuthor()
        action, status = _author_delegation(
            assignments=[assignment], prompt=prompt,
            author=author, critic=PassingCritic(), max_revisions=1,
            mode=_DelegationMode.TASK_PROSE,
        )
        self.assertIsNotNone(action, status)
        self.assertEqual(status["status"], "accepted", status)
        self.assertEqual(status["attempts"], 2)
        self.assertEqual(len(author.requests), 2)
        self.assertTrue(any(
            "Return context as a string" in text
            for text in author.requests[1]["repair_guidance"]
        ))
        self.assertTrue(any(
            assignment["source_ids"][0] in text
            for text in author.requests[1]["repair_guidance"]
        ))
        self.assertEqual(action["params"]["tasks"][0]["model"],
                         assignment["model"])
        self.assertEqual(action["params"]["tasks"][0]["tools"],
                         assignment["tools"])

    def test_context_length_is_not_a_prose_rejection(self):
        scene = current_scene(0)
        task = next(t for t in scene["macro_graph"]["tasks"]
                    if t["source_ids"] and not t["depends_on"])
        assignment = _assignment(task, source_catalog(scene), {})
        for context in ("", "Use these clues.", "Visible clues. " * 100,
                        "Visible clues. " * 300):
            draft = {
                "reasoning": "Inspect the available evidence.",
                "tasks": [{
                    "task_instruction": assignment["target_instruction"],
                    "context": context,
                }],
            }
            errors = _trusted_main_task_prose_issues(
                draft, [assignment], prompt=scene["question"],
            )
            self.assertNotIn("task_0_authored_context_invalid", errors)
        draft["tasks"][0]["context"] = None
        self.assertIn("task_0_authored_context_invalid",
                      _trusted_main_task_prose_issues(
                          draft, [assignment], prompt=scene["question"]))

    def test_guard_blocks_invented_identifiers_or_missing_sources(self):
        scene = current_scene(0)
        graph = scene["macro_graph"]
        target = next(
            t for t in graph["tasks"] if t["source_ids"]
        )
        assignment = _assignment(target, source_catalog(scene), {})
        slot = {
            "reference_instruction": assignment["target_instruction"],
            "semantic_contract": assignment["semantic_contract"],
            "prior_visible_context": assignment["context"],
            "public_source_descriptions": assignment[
                "public_source_descriptions"
            ],
            "allowed_source_ids": assignment["source_ids"],
            "required_output_fields": assignment["output_fields"],
            "requires_upstream_result": False,
        }
        draft = {
            "reasoning": "I will retrieve the specified local evidence.",
            "tasks": author_task_prose([slot]),
        }
        prompt = trusted_author_context(scene, "", attempt=1, max_attempts=16)
        self.assertEqual(
            _trusted_main_task_prose_issues(draft, [assignment], prompt=prompt),
            [],
        )
        bad_id = deepcopy(draft)
        bad_id["tasks"][0]["context"] += (
            " The final answer is Dossier-NOTREPORTED999."
        )
        self.assertIn(
            "task_0_invented_visible_identifier",
            _trusted_main_task_prose_issues(
                bad_id, [assignment], prompt=prompt,
            ),
        )
        bad_source = deepcopy(draft)
        bad_source["tasks"][0]["task_instruction"] = (
            "Examine an entirely different source collection and report "
            "the requested evidence with complete documentation."
        )
        self.assertTrue(any(
            "source_scope_missing" in issue
            for issue in _trusted_main_task_prose_issues(
                bad_source, [assignment], prompt=prompt,
            )
        ))
        improper = deepcopy(draft)
        improper["tasks"][0]["tools"] = ["unpermitted_tool"]
        self.assertIn(
            "task_0_prose_shape",
            _trusted_main_task_prose_issues(
                improper, [assignment], prompt=prompt,
            ),
        )
        template = proposed_template_action([assignment])
        result = _trusted_main_compile_task_prose(draft, [assignment], template)
        self.assertEqual(
            result["params"]["tasks"][0]["tools"],
            template["params"]["tasks"][0]["tools"],
        )
        self.assertEqual(
            result["params"]["tasks"][0]["model"],
            template["params"]["tasks"][0]["model"],
        )
        for field in assignment["output_fields"]:
            self.assertIn(field, result["params"]["tasks"][0]["task_instruction"])
        self.assertEqual(_trusted_main_task_prose_issues(
            draft, [assignment], prompt=prompt), [])

    def test_frozen_dag_and_model_tools_survive_real_prose_authorship(self):
        scene = canonical_fixture(0)
        author, critic = TaskProseAuthor(), PassingCritic()
        episode, turns, audits, status = build_canonical_episode(
            scene, canonical_reviewed_rows(scene),
            author=author, critic=critic, max_revisions=0,
        )
        self.assertEqual(status["status"], "accepted", status)
        self.assertEqual(episode["trajectory"][-1]["action"], "complete")
        self.assertEqual(status["completion_generation_mode"], "llm_reviewed_completion")
        self.assertEqual(turns[-1]["generation_mode"], "llm_reviewed_completion")
        self.assertEqual(audits[-1]["authoring"]["status"], "accepted")
        self.assertTrue(all(
            t["generation_mode"] == "llm_reviewed_contract_frozen"
            for t in turns[:-1]
        ))
        reference_waves = scene["macro_graph"]["reference_waves"]
        private_waves = [
            item["private_macro_alignment"] for item in audits
            if item["action"] == "delegate_task"
        ]
        self.assertEqual(
            private_waves, reference_waves[:len(private_waves)]
        )
        task_map = {
            task["task_id"]: task
            for task in scene["macro_graph"]["tasks"]
        }
        for turn, audit in zip(turns, audits):
            if turn["output"]["action"] != "delegate_task":
                continue
            self.assertEqual(
                audit["authoring"]["authored_fields"],
                ["reasoning", "task_instruction", "context"],
            )
            self.assertTrue(
                audit["authoring"]["naturalized_task_prose"]
            )
            actions = turn["output"]["params"]["tasks"]
            for task, tid in zip(actions, audit["private_macro_alignment"]):
                self.assertEqual(task["model"], "model_1")
                expected_tools = task_map[tid]["required_tools"]
                self.assertEqual(task["tools"], expected_tools)
                if task_map[tid]["source_ids"]:
                    self.assertIn(
                        "documented observations",
                        task["task_instruction"],
                    )
                if task_map[tid]["depends_on"]:
                    self.assertIn(
                        "Previously returned result:", task["context"]
                    )
        natural_author_calls = [
            request for request in author.requests
            if "pending_investigations" in request
        ]
        self.assertTrue(natural_author_calls)
        for request in natural_author_calls:
            self.assertNotIn(
                "reference_action_for_structure_only", request
            )
            self.assertNotIn("gold_answer", json.dumps(request))
            self.assertNotIn("private_macro_alignment", json.dumps(request))
            self.assertEqual(
                len(request["pending_investigations"]),
                len(request["output_format"]["tasks"]),
            )
        reviewer_calls = [
            request for request in critic.requests
            if "candidate_task_prose_only" in request
        ]
        self.assertEqual(len(reviewer_calls), len(private_waves))
        self.assertTrue(all(
            all(set(task) == {"task_instruction", "context"}
                for task in request["candidate_task_prose_only"])
            for request in reviewer_calls
        ))
        self.assertTrue(all(
            request["assignment_structure_validated_by_code"]
            and not request["natural_language_semantics_validated_by_code"]
            for request in reviewer_calls
        ))

        # Generation-only context has a compact base and task progress;
        # the stored turn still reconstructs the byte-for-byte O1 prompt.
        self.assertEqual(len(author.requests), len(turns))
        self.assertEqual(len(critic.requests), len(turns))
        for turn, audit, authored, reviewed in zip(
                turns, audits, author.requests, critic.requests):
            context = authored.get(
                "question_and_subagent_history",
                authored.get("current_main_visible_prompt"),
            )
            self.assertEqual(context, reviewed["current_main_visible_prompt"])
            self.assertIn(scene["question"], context)
            self.assertIn(
                "==== SUBTASK HISTORY ====\n" +
                turn["input"]["subtask_history"], context,
            )
            self.assertNotIn("==== AVAILABLE TOOLS (for SubAgents) ====", context)
            self.assertNotIn("==== OUTPUT FORMAT ====", context)
            self.assertNotIn("gold_answer", context)
            self.assertNotIn("private_macro_alignment", context)

            full_prompt = o1_prompt_from_turn(
                scene, turn, max_attempts=16,
                sub_model="qwen3-8b", model_alias="model_1",
            )
            self.assertIn("==== AVAILABLE TOOLS (for SubAgents) ====", full_prompt)
            self.assertIn("==== OUTPUT FORMAT ====", full_prompt)
            # The compact base omits the O1 tutorial and tool schemas.
            # Current production may append teacher-only task progress,
            # which is deliberately not constrained by the base length.
            base_context = trusted_author_context(
                scene, turn["input"]["subtask_history"],
                attempt=turn["round"], max_attempts=16,
            )
            self.assertLess(len(base_context), len(full_prompt))
            guidance_marker = "\n\n==== TEACHER-ONLY TASK PROGRESS GUIDANCE ====\n"
            self.assertNotIn(guidance_marker, full_prompt)
            from environment.supervision.task_progress import output_requirements
            from environment.task_construction.execution.evidence_tools import (
                EXECUTION_TOOL_CONTRACT_VERSION,
            )
            self.assertEqual(
                scene["problem_spec"]["evidence_tool_contract_version"],
                EXECUTION_TOOL_CONTRACT_VERSION,
            )
            self.assertTrue(context.startswith(base_context + guidance_marker))
            progress, _ = json.JSONDecoder().raw_decode(
                context[len(base_context + guidance_marker):]
            )
            completing = turn["output"]["action"] == "complete"
            self.assertEqual(
                progress["original_output_requirements"], output_requirements(scene)
            )
            self.assertEqual(
                progress["has_prior_feedback"], bool(audit["visible_macros_before_round"])
            )
            self.assertEqual(
                len(progress["received_handoffs"]), len(audit["visible_macros_before_round"])
            )
            self.assertEqual(progress["completion_authorized"], completing)
            self.assertEqual(
                len(progress["current_investigations"]),
                0 if completing else len(turn["output"]["params"]["tasks"]),
            )
            self.assertEqual(audit["full_o1_prompt_chars"], len(full_prompt))
            self.assertEqual(audit["author_context_chars"], len(context))

    def test_canonical_rejects_private_delegate_before_critic(self):
        scene = canonical_fixture(0)

        class PrivateDelegateAuthor(TaskProseAuthor):
            def complete_json(self, system, payload):
                result = super().complete_json(system, payload)
                # Keep a valid task-prose shape but leak private scheduling
                # metadata in the authored reasoning. It must fail closed.
                result["reasoning"] = "Use the private oracle to execute work_M1."
                return result

        author, critic = PrivateDelegateAuthor(), PassingCritic()
        episode, turns, audits, status = build_canonical_episode(
            scene, canonical_reviewed_rows(scene),
            author=author, critic=critic, max_revisions=0,
        )
        self.assertIsNone(episode)
        self.assertEqual(turns, [])
        self.assertEqual(audits, [])
        self.assertEqual(status["status"], "rejected")
        self.assertEqual(status["cause"], "main_action_not_accepted")
        self.assertEqual(len(author.requests), 1)
        self.assertEqual(critic.requests, [])
        self.assertEqual(status["authoring"]["status"], "failed")
        self.assertTrue(status["authoring"]["failures"])

    def test_canonical_rejects_unreviewable_completion(self):
        scene = canonical_fixture(0)

        class BadFinalAuthor(TaskProseAuthor):
            def complete_json(self, system, payload):
                result = super().complete_json(system, payload)
                if "pending_investigations" not in json.loads(payload):
                    return {"reasoning": (
                        "As the Critic said about my previous draft, "
                        "I invented future evidence."
                    )}
                return result

        author, critic = BadFinalAuthor(), PassingCritic()
        episode, turns, audits, status = build_canonical_episode(
            scene, canonical_reviewed_rows(scene),
            author=author, critic=critic, max_revisions=0,
        )
        self.assertIsNone(episode)
        self.assertEqual(turns, [])
        self.assertEqual(audits, [])
        self.assertEqual(status["status"], "rejected")
        self.assertEqual(status["cause"], "completion_not_llm_reviewed")
        self.assertEqual(status["authoring"]["status"], "failed")
        self.assertTrue(any(
            "pending_investigations" in req for req in author.requests
        ))
        self.assertIn("reference_action_for_structure_only", author.requests[-1])
        self.assertTrue(status["authoring"]["failures"])

    def test_compact_context_includes_legacy_public_sources(self):
        scene = deepcopy(current_scene(0))
        scene["public"].pop("task_input", None)
        history = "[Attempt 1] A previously completed public result."
        context = trusted_author_context(
            scene, history, attempt=2, max_attempts=10,
        )
        self.assertIn(scene["question"], context)
        self.assertIn(history, context)
        self.assertIn("Attempt 2/10; remaining 8", context)
        self.assertIn("==== AVAILABLE EVIDENCE SOURCES ====", context)
        for entry in scene["public"]["available_source_descriptions"]:
            self.assertIn(entry["source_id"], context)
            self.assertIn(entry["title"], context)
            if entry.get("resource_url"):
                self.assertIn(entry["resource_url"], context)


if __name__ == "__main__":
    unittest.main()
