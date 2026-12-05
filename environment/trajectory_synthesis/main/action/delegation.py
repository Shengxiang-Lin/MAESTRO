"""Evidence-scoped delegation prose, independent review and bounded recovery."""
from __future__ import annotations

import json
import re
from copy import deepcopy
from enum import Enum, auto

from .assignment import proposed_template_action
from .contract import contract_prose_issues
from .prompts import (
    _CRITIC_SYSTEM, TRUSTED_MAIN_REASONING_AUTHOR_SYSTEM,
    TRUSTED_MAIN_TASK_PROSE_AUTHOR_SYSTEM, TRUSTED_MAIN_TASK_PROSE_CRITIC_SYSTEM,
)
from .review import (
    critic_repair_guidance, complete_prose_review, complete_main_request,
    _critic_dispatch_rewrite_request, _critic_future_plan_objection,
    _critic_review_passes, context_limit_error, compact_public_round_contract,
    compact_task_semantics, compact_trusted_review_payload,
)
from .validation import (
    _TRUSTED_MAIN_IDENTIFIER, _trusted_main_task_prose_issues,
    _trusted_main_task_prose_repair_guidance, _trusted_main_compile_task_prose,
    action_issues, has_typed_prose_contract,
)


class _DelegationMode(Enum):
    """Internal authoring scopes; public callers select a functional entrypoint."""
    TASK_PROSE = auto()
    COMPILED_PROSE = auto()
    SCOPED_REASONING = auto()
    EVIDENCE_REASONING = auto()


def author_canonical_delegation(
    *, assignments: list[dict], prompt: str, author=None, critic=None,
    max_revisions: int = 2,
    author_system: str | None = None,
    critic_system: str | None = None,
    round_evidence_contract: dict | None = None,
    reasoning_guard=None,
    validation_prompt: str | None = None,
) -> tuple[dict | None, dict]:
    """Author current task prose, reserving the final attempt for reviewed recovery."""
    common = dict(assignments=assignments, prompt=prompt, author=author,
                  critic=critic, round_evidence_contract=round_evidence_contract,
                  reasoning_guard=reasoning_guard, validation_prompt=validation_prompt)
    # The recovery uses the same bounded attempt budget, not a template pass.
    if author is not None and max_revisions > 0:
        result, first = _author_delegation(
            **common, max_revisions=max_revisions - 1,
            author_system=author_system, critic_system=critic_system,
            mode=_DelegationMode.TASK_PROSE)
        if result is not None:
            return result, {**first, "prose_generation_mode": "naturalized_reviewed"}
        result, last = _author_delegation(
            **common, max_revisions=0, mode=_DelegationMode.COMPILED_PROSE,
            author_system=TRUSTED_MAIN_REASONING_AUTHOR_SYSTEM + (
                "\nExplain the current handoff and its conditional contribution "
                "to the overall question. Do not copy opaque identifiers unless "
                "essential. Do not rewrite the supplied task instructions."
            ),
            critic_system=TRUSTED_MAIN_TASK_PROSE_CRITIC_SYSTEM + (
                "\nThe actual compiled task prose is supplied separately. "
                "Review it for faithful current-slot semantics and review the "
                "newly authored reasoning for evidence grounding. An explicitly "
                "conditional future purpose is NOT a current output request. "
                "Reject a genuine wrong field, key, source or condition; do not "
                "require stylistic rewriting of correct compiled instructions."
            ))
        last["prose_generation_mode"] = "compiled_reviewed_recovery"
        last["naturalized_task_prose"] = False
        last["attempts"] = first.get("attempts", 0) + last.get("attempts", 0)
        last["critic_calls"] = first.get("critic_calls", 0) + last.get("critic_calls", 0)
        last["failures"] = first.get("failures", []) + last.get("failures", [])
        last["request_sizes"] = first.get("request_sizes", []) + last.get("request_sizes", [])
        last["naturalization_failure_count"] = len(first.get("failures", []))
        return result, last
    return _author_delegation(
        **common, max_revisions=max_revisions,
        author_system=author_system, critic_system=critic_system,
        mode=_DelegationMode.TASK_PROSE,
    )


def author_evidence_reasoning(
    *, assignments: list[dict], prompt: str, author=None, critic=None,
    max_revisions: int = 2,
    author_system: str | None = None,
    critic_system: str | None = None,
    reasoning_goals: list[dict] | None = None,
    reasoning_guard=None,
    decision_contract: dict | None = None,
    critic_conflict_objection=None,
    validation_prompt: str | None = None,
) -> tuple[dict | None, dict]:
    """Explain the evidence planner's frozen next action without editing task prose."""
    return _author_delegation(
        mode=_DelegationMode.EVIDENCE_REASONING,
        assignments=assignments, prompt=prompt, author=author, critic=critic,
        max_revisions=max_revisions, author_system=author_system,
        critic_system=critic_system, reasoning_goals=reasoning_goals,
        reasoning_guard=reasoning_guard, decision_contract=decision_contract,
        critic_conflict_objection=critic_conflict_objection,
        validation_prompt=validation_prompt,
    )


def _author_delegation(
    *, mode: _DelegationMode, assignments: list[dict], prompt: str,
    author=None, critic=None, max_revisions: int = 2,
    author_system: str | None = None,
    critic_system: str | None = None,
    round_evidence_contract: dict | None = None,
    reasoning_goals: list[dict] | None = None,
    reasoning_guard=None,
    decision_contract: dict | None = None,
    critic_conflict_objection=None,
    validation_prompt: str | None = None,
) -> tuple[dict | None, dict]:
    if not isinstance(mode, _DelegationMode):
        raise ValueError("invalid_delegation_authoring_mode")
    scoped_authoring = mode is not _DelegationMode.EVIDENCE_REASONING
    writes_task_prose = mode is _DelegationMode.TASK_PROSE
    reviews_compiled_prose = mode is _DelegationMode.COMPILED_PROSE
    if writes_task_prose or reviews_compiled_prose:
        if not has_typed_prose_contract(assignments):
            raise ValueError("trusted_main_missing_semantic_contract")
    # Separate runtime-specific prose instructions from the shared O1
    # deterministic structure/Guard. Existing Base callers are unchanged.
    author_system = author_system or (
        TRUSTED_MAIN_TASK_PROSE_AUTHOR_SYSTEM if writes_task_prose
        else TRUSTED_MAIN_REASONING_AUTHOR_SYSTEM
    )
    critic_system = critic_system or _CRITIC_SYSTEM
    # Trusted Main can author/review against a compact evidence-only prompt while
    # validating identifier reuse against the original exact O1 prompt.
    validation_prompt = prompt if validation_prompt is None else validation_prompt
    compact_trusted = (scoped_authoring
                       and decision_contract is None
                       and all(item.get("semantic_contract") for item in assignments))
    public_round = (compact_public_round_contract(round_evidence_contract, prompt, assignments)
                    if compact_trusted else round_evidence_contract["public"]
                    if round_evidence_contract is not None else None)
    request_sizes = []
    def review_json(system, payload):
        request_sizes.append({"stage": "critic", "payload_chars": len(payload),
                              "system_chars": len(system)})
        call = lambda: complete_prose_review(critic, system, payload, structured=
            (writes_task_prose or reviews_compiled_prose))
        return complete_main_request(call) if (writes_task_prose or reviews_compiled_prose) else call()

    def review_passes(review):
        if (writes_task_prose
                and isinstance(review, dict) and review.get("grounded") is True
                and review.get("assignment_fidelity") is True):
            if review.get("verdict") == "pass":
                return True
            issues = review.get("issues")
            if issues and all(isinstance(i, dict) and i.get("kind") == "style" for i in issues):
                return True
        return _critic_review_passes(review)
    template = proposed_template_action(assignments)
    if author is None:
        errors = action_issues(template, assignments, prompt=validation_prompt)
        if errors:
            raise ValueError("trusted_main_invalid_template:" + ",".join(errors))
        return template, {"status": "accepted", "mode": "template",
                          "attempts": 0}
    if critic is None:
        raise ValueError("trusted_main_llm_author_requires_independent_critic")
    failures = []
    previous_draft = None
    critic_calls = 0
    conflict_rereviewed = False
    visible_set_relation_rereviewed = False
    dispatch_scope_rereviewed = False
    for revision in range(max_revisions + 1):
        request = {
            "current_main_visible_prompt": prompt,
            "current_round_assignments_in_required_order": assignments,
            "reference_action_for_structure_only": template,
            "previous_feedback": failures[-2:],
        }
        if scoped_authoring:
            # Trusted Main Author sees public Main history and pending work,
            # never the private reference action or Critic dialogue.
            request = {
                "question_and_subagent_history": prompt,
                "pending_investigations": [
                    ({
                        "reference_instruction": item["target_instruction"],
                        "semantic_contract": (
                            compact_task_semantics(
                                item["semantic_contract"], item["target_instruction"],
                                item["source_ids"], item["output_fields"])
                            if compact_trusted else item["semantic_contract"]
                        ),
                        "prior_visible_context": item["context"],
                        "public_source_descriptions": item.get(
                            "public_source_descriptions", []
                        ),
                        "allowed_source_ids": item["source_ids"],
                        "required_output_fields": item["output_fields"],
                        "requires_upstream_result": item["needs_upstream"],
                        "investigation_type": (
                            "lookup_by_returned_key"
                            if item.get("keyed_lookup") else
                            ("source_investigation" if item["source_ids"]
                             else "combine_prior_findings")
                        ),
                    } if writes_task_prose else {
                        "instruction": item["target_instruction"],
                        "context": item["context"],
                    })
                    for item in assignments
                ],
                "output_format": (
                    {"reasoning": "explain the evidence for the next investigations",
                     "tasks": [{
                         "task_instruction": "specific investigative request",
                         "context": "natural handoff and known clues",
                     } for _ in assignments]}
                    if writes_task_prose else
                    {"reasoning": "grounded explanation of next investigations"}
                ),
                **({
                    "round_evidence_contract": public_round,
                } if round_evidence_contract is not None else {}),
                "writing_guidance": (
                    "Explain the CURRENT-round investigations and how they "
                    "enable later requirements of the original goal. Describe "
                    "future work conditionally, never as current outputs. Use "
                    "the exact pending task instructions and previously "
                    "returned Sub-Agent facts. If the evidence contract "
                    "contains observed_identifier_set_relations, use "
                    "exactly the public shared identifiers, but do NOT "
                    "confuse candidate selection with confirmed archival "
                    "year or claim the current batch performs later steps. The overall question may "
                    "require additional dependent source lookups later; "
                    "do not claim all sources must be queried now, or "
                    "that a previous lookup failed just because another "
                    "key must still be resolved. No invented past failures, "
                    "completed checks, or hidden future results. "
                    + ("Write reasoning and one task_instruction/context "
                       "pair per listed investigation; keep permitted "
                       "source identities and output fields unchanged."
                       if writes_task_prose else
                       "Return only the reasoning field.")
                ),
            }
            if failures:
                if writes_task_prose:
                    request["previous_draft"] = previous_draft
                request["revision_issue_types"] = [
                    {"errors": row.get("errors", []),
                     "stage": row.get("stage", "")}
                    for row in failures[-2:]
                ]
                # Deliver only general issue-specific repair guidance.
                # Do not expose private reviewer dialogue to the Author.
                repairs = {
                    "reasoning_visible_intersection_mismatch":
                        "Recalculate the overlap using only the returned "
                        "identifier sets in the visible evidence contract.",
                    "reasoning_dispatch_task_count_mismatch":
                        "Describe the number of delegated tasks accurately; "
                        "the number of evidence sources may differ.",
                    "reasoning_current_output_field_mismatch":
                        "Only describe this round's output fields as "
                        "returned, not later dependent fields.",
                    "reasoning_premature_final_step":
                        "Do not claim the investigation finishes in this "
                        "round while further work remains.",
                    "invented_prior_subagent_failure":
                        "Do not describe a previously completed Sub-Agent "
                        "handoff as a failed retrieval.",
                    "trusted_main_reasoning_invented_visible_identifier":
                        "Copy concrete identifiers exactly from public history, without abbreviations or ellipses. If an ID is unnecessary, describe its role instead.",
                    "trusted_main_internal_orchestration_language":
                        "Rewrite the reasoning as the Main investigator, "
                        "using visible source clues and unfinished evidence "
                        "goals. Do not describe software scheduling, "
                        "predetermined tasks or internal task graphs.",
                    "internal_orchestration_language":
                        "Explain why the next investigation follows from "
                        "the visible evidence. Do not narrate internal "
                        "task graphs, locked batches or scheduler decisions.",
                }
                request["repair_guidance"] = list(dict.fromkeys(
                    [repairs[code]
                     for failed in failures[-2:]
                     for code in failed.get("errors", [])
                     if code in repairs]
                    + (_trusted_main_task_prose_repair_guidance(
                        failures, assignments, visible_prompt=validation_prompt,
                    ) if writes_task_prose else [])
                ))
                if writes_task_prose:
                    request["repair_guidance"].extend(
                        hint for failed in failures[-2:]
                        for hint in failed.get("validated_repair_guidance", []))
        else:
            request["authoring_scope"] = (
                "Generate natural grounded reasoning ONLY. The assigned "
                "task instructions and contexts are already determined "
                "by the evidence planner and cannot be revised here."
            )
            if reasoning_goals is not None:
                request["main_visible_evidence_requests"] = reasoning_goals
                request["reasoning_obligation"] = (
                    "Explain unresolved evidence requests as unresolved. "
                    "Never claim a pending cross-check already succeeded."
                )
            if decision_contract is not None:
                # Untrusted-only author surface: do not put private
                # compiler/teacher vocabulary, action names, reference
                # actions, or raw Critic dialogue in the model input.
                # The Critic receives the full contract separately.
                visible = decision_contract["visible_evidence"]
                request = {
                    "question_and_subagent_history": prompt,
                    "observed_disagreements": visible[
                        "confirmed_result_summary_conflicts"
                    ],
                    "recent_delivery_gaps": visible["delivery_gaps"],
                    "earlier_field_requests": decision_contract.get(
                        "prior_field_activity", []
                    ),
                    "information_still_needed": [
                        {
                            "fields": item.get("target_fields", []),
                            "reason": item.get(
                                "main_visible_justification", ""
                            ),
                        } for item in reasoning_goals or []
                    ],
                    "work_to_explain": [
                        {
                            "instruction": item["target_instruction"],
                            "context": item["context"],
                        } for item in assignments
                    ],
                    "output_format": {
                        "reasoning": "natural explanation of the next investigation"
                    },
                    "writing_guidance": (
                        "Write as the investigator making a decision from "
                        "the observations above. Distinguish observed "
                        "disagreements from verified truth, explain why "
                        "the requested investigations are needed, and "
                        "avoid inventing completed checks or results. "
                        "Do not say an earlier retrieval for a requested "
                        "field failed unless earlier Sub-Agent feedback "
                        "actually shows that request; a field not yet "
                        "requested is simply outstanding. Avoid synthetic "
                        "workspace handles and placeholder URLs in prose. "
                        "Return only the reasoning field."
                    ),
                }
        try:
            payload = json.dumps(request, ensure_ascii=False)
            request_sizes.append({"stage": "author", "payload_chars": len(payload),
                                  "system_chars": len(author_system)})
            call = lambda: author.complete_json(author_system, payload)
            candidate = complete_main_request(call) if writes_task_prose else call()
        except Exception as exc:
            failures.append({"stage": "author", "reason": str(exc)[:200],
                             "context_limit": context_limit_error(exc)})
            if context_limit_error(exc):
                break
            continue
        previous_draft = deepcopy(candidate)
        if reviews_compiled_prose:
            if (not isinstance(candidate, dict) or set(candidate) != {"reasoning"}
                    or not isinstance(candidate["reasoning"], str)):
                failures.append({"stage": "compiled_prose_reasoning_guard",
                                 "errors": ["invalid_reasoning_only_shape"]})
                continue
            visible_ids = {x.casefold() for x in _TRUSTED_MAIN_IDENTIFIER.findall(validation_prompt)}
            if any(x.casefold() not in visible_ids for x in
                   _TRUSTED_MAIN_IDENTIFIER.findall(candidate["reasoning"])):
                failures.append({"stage": "compiled_prose_reasoning_guard",
                                 "errors": ["trusted_main_reasoning_invented_visible_identifier"]})
                continue
            contract_errors = [
                error for item in assignments
                for error in contract_prose_issues(
                    item["target_instruction"], item["semantic_contract"])
            ]
            if contract_errors:
                failures.append({"stage": "compiled_prose_contract_guard",
                                 "errors": contract_errors})
                continue
        # Reasoning-only JSON has no action choice to fix;
        # an explicitly authored complete action is still rejected below.
        authored_reasoning = (
            candidate.get("reasoning") if isinstance(candidate, dict) else None
        )
        if (decision_contract is not None and isinstance(candidate, dict)
                and "action" not in candidate):
            candidate = {**candidate, "action": "delegate_task"}
        if writes_task_prose:
            compiled = None
            if (isinstance(candidate, dict) and set(candidate) == {"reasoning", "tasks"}
                    and isinstance(candidate["tasks"], list)
                    and len(candidate["tasks"]) == len(assignments)
                    and all(isinstance(t, dict) and set(t) == {"task_instruction", "context"}
                            and isinstance(t["task_instruction"], str)
                            and isinstance(t["context"], str) for t in candidate["tasks"])):
                compiled = _trusted_main_compile_task_prose(candidate, assignments, template)
                guarded = {"reasoning": compiled["reasoning"], "tasks": [
                    {k: t[k] for k in ("task_instruction", "context")}
                    for t in compiled["params"]["tasks"]]}
            else:
                guarded = candidate
            task_prose_errors = _trusted_main_task_prose_issues(
                guarded, assignments, prompt=validation_prompt,
            )
            if task_prose_errors:
                authored_tasks = (
                    candidate.get("tasks", []) if isinstance(candidate, dict)
                    else []
                )
                failures.append({
                    "stage": "trusted_main_task_prose_guard",
                    "candidate": deepcopy(candidate),
                    "errors": task_prose_errors,
                    "task_prose_diagnostics": [{
                        "task_index": i,
                        "context_type": type(item.get("context")).__name__,
                        "context_chars": (
                            len(item["context"].strip())
                            if isinstance(item.get("context"), str) else None
                        ),
                        "instruction_chars": (
                            len(item["task_instruction"].strip())
                            if isinstance(item.get("task_instruction"), str)
                            else None
                        ),
                    } for i, item in enumerate(authored_tasks)
                       if isinstance(item, dict)],
                })
                continue
            candidate = compiled
        # Untrusted Main review can explicitly freeze the entire evidence dispatch
        # contract. The Author writes *reasoning*, while all task language,
        # handoff context, tool routing and parallelism come from the
        # verified evidence plan. This avoids silently publishing an
        # Author's unrelated deliverable (e.g. a winner instead of the
        # planned marker key) as a valid executor-bound assignment.
        if (not writes_task_prose
                and isinstance(candidate, dict) and (
                candidate.get("action", "delegate_task") == "delegate_task"
        )):
            candidate = {
                "action": "delegate_task",
                "reasoning": candidate.get("reasoning"),
                "params": deepcopy(template["params"]),
            }
        errors = action_issues(candidate, assignments, prompt=validation_prompt)
        if errors:
            failures.append({"stage": "guard", "errors": errors})
            continue
        if reasoning_guard is not None:
            semantic_errors = reasoning_guard(candidate["reasoning"])
            if semantic_errors:
                failures.append({
                    "stage": "evidence_reasoning_guard",
                    "candidate": deepcopy(candidate),
                    "errors": semantic_errors,
                })
                continue
        try:
            # The LLM critic cannot alter code-frozen dispatch,
            # source scope, model or tool routing. In Trusted Main it also
            # reviews authored instructions/contexts for semantic
            # fidelity; Untrusted's existing reasoning-only path is
            # unchanged.
            review_payload = {
                "current_main_visible_prompt": prompt,
                "expected_current_evidence_goals": [{
                    "target_fields": item.get(
                        "focus_fields", item["output_fields"]
                    ),
                    "needs_upstream": item["needs_upstream"],
                } for item in assignments],
                **({
                    # These are the exact PUBLIC task instructions which
                    # Main is about to dispatch, never future DAG tasks.
                    # Without them the critic may try to jump straight
                    # to the final user goal and reject a legal indexed
                    # intermediate lookup.
                    "current_round_task_contract": [{
                        "task_instruction": item["target_instruction"],
                        "context": item["context"],
                        "source_ids": item["source_ids"],
                        **({"semantic_contract": item["semantic_contract"]}
                           if item.get("semantic_contract") else {}),
                        "output_fields": item["output_fields"],
                        "needs_upstream": item["needs_upstream"],
                    } for item in assignments],
                    "review_scope_priority": (
                        "First compare reasoning with CURRENT-ROUND "
                        "task contract and visible prior history. "
                        "Do not replace this round with the final "
                        "question's later dependent tasks. Reject "
                        + ("unsupported reasoning and task prose."
 if writes_task_prose else
 "only unsupported claims in authored reasoning.")
                    ),
                } if scoped_authoring else {}),
                **({
                    "current_round_evidence_contract": public_round,
                } if scoped_authoring
                and round_evidence_contract is not None else {}),
                "candidate_reasoning_only": (
                    authored_reasoning if decision_contract is not None
                    else candidate["reasoning"]
                ),
                **({
                    "candidate_task_prose_only": [{
                        "task_instruction": task["task_instruction"],
                        "context": task["context"],
                    } for task in candidate["params"]["tasks"]],
                    "task_prose_constraints": [{
                        "allowed_source_ids": item["source_ids"],
                        "required_output_fields": item["output_fields"],
                        "public_source_descriptions": item.get(
                            "public_source_descriptions", []
                        ),
                        "prior_visible_context": item["context"],
                        "requires_upstream": item["needs_upstream"],
                    } for item in assignments],
                } if (writes_task_prose or reviews_compiled_prose) else {}),
                "published_reasoning": candidate["reasoning"],
                "main_visible_evidence_requests": reasoning_goals or [],
                **({
                    "locked_main_visible_decision_facts": decision_contract,
                } if decision_contract is not None else {}),
                "assignment_structure_validated_by_code": True,
                "natural_language_semantics_validated_by_code": False,
                "review_scope": (
                    "Evaluate factual claims ADDED by the Author and "
                    "their coherence with the code-owned visible facts. "
                    "The confirmed observed conflicts, if present, "
                    "come from explicit field comparisons of returned "
                    "Sub-Agent reports; do not deny their existence "
                    "or treat Result as independently verified. "
                    "Never approve an invented source, premature "
                    "verification, hidden reviewer dialogue or an "
                    "incorrect dependency claim. "
                    + ("Review authored task_instruction/context for "
                       "evidence fidelity and specificity, never "
                       "slot order, model or tools. "
                       if (writes_task_prose or reviews_compiled_prose) else
                       "Do not assess or rewrite task_instruction, "
                       "context, model, tools, or the overall frozen "
                       "delegation plan. ") +
                    "In trusted Trusted Main review, distinguish this round's "
                    "returned fields from later dependent evidence, "
                    "and distinguish the number of sources from the "
                    "number of independently delegated tasks. "
                    "Reject unsupported final-step claims. "
                    "When a public literal set-intersection witness "
                    "exists, verify membership against that witness "
                    "rather than inventing extra shared Case IDs. "
                    "The witness is NOT proof that the final answer "
                    "or a source's truth has been verified."
                ),
            }
            if compact_trusted and (writes_task_prose or reviews_compiled_prose):
                review_payload = compact_trusted_review_payload(review_payload, assignments)
            critic_calls += 1
            review = review_json(
                critic_system, json.dumps(review_payload, ensure_ascii=False)
            )
        except Exception as exc:
            failures.append({
                "stage": "critic_backend", "reason": str(exc)[:200],
                "candidate": deepcopy(candidate),
                "diagnostic": getattr(exc, "diagnostic", {}),
                "context_limit": context_limit_error(exc),
            })
            if context_limit_error(exc):
                break
            continue
        # Reviewers can miscompute even a trivial set overlap. If a
        # rejection disputes a publicly witnessed intersection, request
        # another INDEPENDENT judgment against the SAME public evidence.
        # Never auto-pass or erase a genuine unsupported Author claim.
        if (scoped_authoring
                and round_evidence_contract is not None
                and not review_passes(review)
                and (round_evidence_contract["public"].get(
                    "observed_identifier_set_relations"
                ) or (writes_task_prose and any(
                    item.get("semantic_contract", {}).get("observed_identifier_join")
                    for item in assignments)))):
            critique = (
                str(review.get("reason", "")) + " "
                + str(review.get("repair_hint", ""))
                if isinstance(review, dict) else ""
            ).casefold()
            if any(word in critique for word in (
                "intersection", "overlap", "both lists",
                "both sets", "shared identifier",
            )):
                visible_set_relation_rereviewed = True
                try:
                    critic_calls += 1
                    review = review_json(
                        critic_system + (
                            "\nSECOND INDEPENDENT REVIEW: The provided "
                            "public identifier-set witnesses were "
                            "computed deterministically from complete literal "
                            "Main-visible Sub-Agent Result lists. Check "
                            "whether the disputed identifier is actually "
                            "in every participating list before alleging faulty "
                            "arithmetic. The witness is NOT proof of "
                            "source truth or the downstream final answer. "
                            "Reject any other unsupported factual claim "
                            "or incorrect task boundary as usual. "
                            "Do not auto-accept just because the "
                            "intersection itself is correct.\n"
                        ),
                        json.dumps(review_payload, ensure_ascii=False),
                    )
                except Exception as exc:
                    failures.append({
                        "stage": "visible_set_relation_rereview_backend",
                        "reason": str(exc)[:200],
                    })
                    continue
        # Some reviewers ask to split a frozen investigation into new
        # rounds, or to add terminal output fields to an intermediate task.
        # Re-review the SAME prose against this round's fixed public
        # contract. Never auto-accept: a genuine invented field or false
        # source dependency must still be rejected.
        if ((writes_task_prose or reviews_compiled_prose)
                and not review_passes(review)
                and (_critic_dispatch_rewrite_request(review)
                     or _critic_future_plan_objection(review, candidate["reasoning"]))):
            dispatch_scope_rereviewed = True
            try:
                critic_calls += 1
                review = review_json(
                    critic_system + (
                        "\nSECOND INDEPENDENT REVIEW: The exact CURRENT "
                        "task count, grouped source investigations and "
                        "output_fields in current_round_task_contract "
                        "are CODE-FROZEN. You CANNOT split this task into "
                        "another round or demand fields belonging to "
                        "the final user question. Review ONLY what the "
                        "Author wrote in candidate_reasoning_only and "
                        "candidate_task_prose_only. If it invented "
                        "a source relation, an extra requested field, "
                        "an already completed check or a dependency, "
                        "FAIL and quote that specific authored phrase. "
                        "Otherwise PASS the legitimate intermediate "
                        "investigation. A conditional later purpose in reasoning "
                        "is valid when consistent with the original question. "
                        "Do not confuse it with a demand to return later fields now. "
                        "Do not change the task contract.\n"
                    ),
                    json.dumps(review_payload, ensure_ascii=False),
                )
            except Exception as exc:
                failures.append({
                    "stage": "critic_dispatch_scope_rereview_backend",
                    "reason": str(exc)[:200],
                })
                continue
        # The Critic cannot overturn a code-confirmed *visible* conflict
        # solely by asserting that the two delivered statements agree.
        # Invalid critiques trigger a second independent review, never
        # automatic acceptance. Existing Trusted Main/legacy behavior is unchanged.
        if reasoning_goals and (
            not review_passes(review)
        ):
            critique = (str(review.get("reason", "")) + " " +
                        str(review.get("repair_hint", ""))).casefold()
            if decision_contract is not None:
                mistaken_conflict_objection = (
                    critic_conflict_objection is not None
                    and critic_conflict_objection(review)
                )
            else:
                mistaken_conflict_objection = (
                    any(g.get("operation") == "verify_conflicting_evidence"
                        for g in reasoning_goals)
                    and any(word in critique for word in (
                        "no conflict", "no discrepancy", "no mismatch",
                        "both the result", "invented discrepancy",
                        "fabricated discrepancy", "does not exist",
                    ))
                )
            if mistaken_conflict_objection:
                conflict_rereviewed = True
                try:
                    critic_calls += 1
                    review = review_json(
                        critic_system + (
                            "\nSECOND INDEPENDENT REVIEW: The attached "
                            "locked visible-fact contract proves the "
                            "specified Result/Summary values came from "
                            "the same public Sub-Agent report. Do not deny "
                            "their discrepancy. Decide whether the Author "
                            "ADDED unsupported facts, claimed a false "
                            "verification or stated the next step badly. "
                            "Never approve merely because the core is valid.\n"
                        ),
                        json.dumps(review_payload, ensure_ascii=False),
                    )
                except Exception as exc:
                    failures.append({
                        "stage": "critic_conflict_rereview_backend",
                        "reason": str(exc)[:200],
                    })
                    continue
        if review_passes(review):
            return deepcopy(candidate), {
                "status": "accepted",
                "mode": "llm_reviewed_contract_frozen",
                "assignment_contract_frozen": True,
                "authored_fields": (
                    ["reasoning"] if not writes_task_prose else
                    ["reasoning", "task_instruction", "context"]
                ),
                "naturalized_task_prose": writes_task_prose and all(
                    task["task_instruction"].strip() != item["target_instruction"].strip()
                    for task, item in zip(candidate["params"]["tasks"], assignments)),
                "style_warnings": [f"task_{i}_reference_copy" for i, (task, item) in enumerate(
                    zip(candidate["params"]["tasks"], assignments))
                    if task["task_instruction"].strip() == item["target_instruction"].strip()],
                "attempts": revision + 1, "review": review,
                "reviewed": True, "failures": failures,
                "critic_calls": critic_calls,
                "request_sizes": request_sizes,
                **({
                    "reasoning_fidelity_rejections": [
                        {"errors": list(failed.get("errors", []))}
                        for failed in failures
                        if failed.get("stage") == "evidence_reasoning_guard"
                    ],
                    "visible_set_relation_rereviewed":
                        visible_set_relation_rereviewed,
                    "critic_dispatch_scope_rereviewed":
                        dispatch_scope_rereviewed,
                } if scoped_authoring else {}),
                **({
                    "decision_contract_version": decision_contract.get(
                        "contract_version", "unknown"
                    ),
                    "confirmed_visible_conflicts": len(
                        decision_contract["visible_evidence"][
                            "confirmed_result_summary_conflicts"
                        ]
                    ),
                    "critic_conflict_rereviewed": conflict_rereviewed,
                } if decision_contract is not None else {}),
            }
        failures.append({"stage": "critic", "candidate": deepcopy(candidate),
                         "review": deepcopy(review),
                         "reason": str(review.get("reason", "")),
                         "repair_hint": str(review.get("repair_hint", "")),
                         "validated_repair_guidance": critic_repair_guidance(
                             review, candidate, assignments)
                         if writes_task_prose else []})
    return None, {
        "status": "failed",
        "mode": "llm_reviewed_contract_frozen",
        "attempts": revision + 1, "failures": failures,
        "critic_calls": critic_calls,
        "request_sizes": request_sizes,
        "critic_dispatch_scope_rereviewed": dispatch_scope_rereviewed,
        **({
            "decision_contract_version": decision_contract.get(
                "contract_version", "unknown"
            ),
            "confirmed_visible_conflicts": len(
                decision_contract["visible_evidence"][
                    "confirmed_result_summary_conflicts"
                ]
            ),
            "critic_conflict_rereviewed": conflict_rereviewed,
        } if decision_contract is not None else {}),
    }
