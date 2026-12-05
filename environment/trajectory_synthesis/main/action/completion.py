"""Grounded completion prose and independent review."""
from __future__ import annotations

import json
from copy import deepcopy

from environment.evidence_semantics.completion_contract import completion_reasoning_issues

from .prompts import _COMPLETE_AUTHOR_SYSTEM, _COMPLETE_CRITIC_SYSTEM
from .review import (
    _critic_completion_answer_objection, _critic_review_passes,
    compact_completion_evidence, context_limit_error,
)
from .validation import (
    _FORBIDDEN, _GENERATION_META, completion_issues, _complete_reasoning_prose,
)


def author_complete_action(*, template: dict, prompt: str,
                           delivered: dict, author=None, critic=None,
                           max_revisions: int = 2,
                           public_derivation: dict | None = None) -> tuple[dict | None, dict]:
    """Naturalize a grounded completion; only publish independently reviewed prose.

    Exhausted Author/Critic attempts fail closed. Template-only generation
    remains a deterministic clean baseline, never a substitute for review.
    """
    correct_answer = template["params"]["answer"]
    template_errors = completion_issues(
        template, expected_answer=correct_answer, delivered=delivered,
    )
    if template_errors:
        raise ValueError("invalid_grounded_complete_template:" +
                         ",".join(template_errors))
    if author is None:
        return deepcopy(template), {
            "status": "accepted", "mode": "teacher_verified_completion",
            "attempts": 0,
        }
    if critic is None:
        raise ValueError("trusted_main_completion_author_requires_critic")
    public_evidence = [{
        "result": report["finish_result"]["result"],
        "summary": report["finish_result"]["summary"],
    } for report in delivered.values()]
    public_evidence = compact_completion_evidence(public_evidence, prompt)
    failures = []
    request_sizes = []
    answer_scope_rereviewed = False
    for attempt in range(max_revisions + 1):
        request = {
            "current_main_visible_prompt": prompt,
            "public_evidence_from_previously_completed_subtasks":
                public_evidence,
            "reference_action_for_structure_only": template,
            "previous_prose_feedback": failures[-2:],
        }
        if public_derivation is not None:
            request['public_derivation_to_explain'] = public_derivation
        try:
            request_sizes.append({"stage": "completion_author", "payload_chars": len(json.dumps(request, ensure_ascii=False))})
            proposed = author.complete_json(
                _COMPLETE_AUTHOR_SYSTEM + (
                    '\nExplain public_derivation_to_explain when supplied. For each '
                    'unresolved dispute, explicitly mention its field and both reported '
                    'values, and explain why the requested output is identical under '
                    'these alternatives while the disputed value stays unresolved. '
                    'Keep source roles and concrete output values consistent with '
                    'the public derivation. Do not add unrelated numeric claims.'
                    if public_derivation is not None else ''),
                json.dumps(request, ensure_ascii=False),
            )
        except Exception as exc:
            failures.append({"stage": "completion_author",
                             "reason": str(exc)[:200], "context_limit": context_limit_error(exc)})
            if context_limit_error(exc):
                break
            continue
        if (not isinstance(proposed, dict)
                or proposed.get("action", "complete") != "complete"
                or not isinstance(proposed.get("reasoning"), str)):
            failures.append({"stage": "completion_shape"})
            continue
        authored = proposed["reasoning"].strip()
        if public_derivation is not None:
            issues = completion_reasoning_issues(authored, public_derivation)
            if issues:
                failures.append({'stage': 'completion_public_derivation_guard', 'errors': issues})
                continue
        if public_derivation is not None and public_derivation.get('requires_output_claim_validation'):
            from environment.evidence_semantics.completion_contract import EXTRACT_SYSTEM, extraction_request, claim_issues, reasoning_units, MAX_CLAIM_UNITS
            extracted_units = []
            claim_errors = []
            source_quotes = [r['finish_result']['result'].strip().replace('\n', ' ')[:360].rstrip()
                             for r in delivered.values() if r.get('finish_result')]
            units = reasoning_units(authored, evidence_quotes=[q for q in source_quotes if q])
            if len(units) > MAX_CLAIM_UNITS:
                failures.append({'stage': 'completion_output_claim_guard', 'errors': ['too_many_rationale_units'],
                                 'repair_hint': 'Use at most twelve concise sentences or clauses.'})
                continue
            try:
                for unit in units:
                    extracted = critic.complete_json(EXTRACT_SYSTEM,
                        json.dumps(extraction_request(unit, public_derivation), ensure_ascii=False))
                    extracted_units.append(extracted)
                    claim_errors = claim_issues(extracted, unit, public_derivation)
                    if claim_errors: break
            except Exception as exc:
                failures.append({'stage': 'completion_claim_extraction', 'reason': str(exc)[:200]})
                continue
            if claim_errors:
                failures.append({'stage': 'completion_output_claim_guard', 'errors': claim_errors,
                                 'extracted_claims': extracted_units,
                                 'public_derived_outputs': public_derivation['derived_outputs'],
                                 'repair_hint': 'Correct every clause to match the public derived outputs and all requested predicates. Preserve every reported alternative as unresolved; do not select a disputed value as true or false.'})
                continue
        if _GENERATION_META.search(authored) or _FORBIDDEN.search(authored):
            failures.append({"stage": "completion_guard",
                             "errors": ["generation_process_leak"]})
            continue
        # Preserve natural complete sentences; append only an exact
        # public evidence quote if the Author did not already include one.
        # The longer deterministic template remains available for explicit
        # NON-reviewed fallback, never as routine reviewed prose.
        if authored == template["reasoning"]:
            full_reason, reviewed_authored = authored, authored
        else:
            full_reason, reviewed_authored = _complete_reasoning_prose(
                authored, delivered,
            )
            if full_reason is None:
                failures.append({
                    "stage": "completion_guard",
                    "errors": [reviewed_authored],
                })
                continue
        candidate = {
            "action": "complete", "reasoning": full_reason,
            "params": {"answer": correct_answer},
        }
        errors = completion_issues(
            candidate, expected_answer=correct_answer, delivered=delivered,
        )
        if errors:
            failures.append({"stage": "completion_guard", "errors": errors})
            continue
        try:
            # Do not make the Critic re-evaluate the deterministic quoted
            # template (or the frozen answer). It sees ONLY the LLM's newly
            # authored rationale and already-visible Sub-Agent feedback.
            review_payload = {
                "current_main_visible_prompt": prompt,
                "public_evidence_from_previously_completed_subtasks":
                    public_evidence,
                "candidate_prose_only": {
                    "reasoning": reviewed_authored,
                    "tasks": [],
                },
                "assignment_prose_goals_in_required_order": [],
                "fixed_answer_verified_by_code": True,
                "review_scope": (
                    "Only judge the authored reasoning above. A short "
                    "verbatim prior-result citation may be appended to "
                    "the published rationale for traceability, not for "
                    "review. "
                    "Do not challenge the code-frozen answer or demand "
                    "new source queries or a different calculation."
                ),
            }
            if public_derivation is not None:
                review_payload['public_derivation_to_explain'] = public_derivation
                review_payload['review_scope'] += (
                    ' The public derivation is computed from received evidence. '
                    'Check the rationale against every derived output and the actual '
                    'input roles. Reject incorrect output values, units or source attribution, '
                    'and explanations that ignore unresolved alternatives. '
                    'A frozen answer never excuses a contradictory explanation.'
                )
            request_sizes.append({"stage": "completion_critic", "payload_chars": len(json.dumps(review_payload, ensure_ascii=False))})
            review = critic.complete_json(
                _COMPLETE_CRITIC_SYSTEM,
                json.dumps(review_payload, ensure_ascii=False),
            )
        except Exception as exc:
            failures.append({"stage": "completion_critic_backend",
                             "reason": str(exc)[:200], "context_limit": context_limit_error(exc)})
            if context_limit_error(exc):
                break
            continue
        # A reviewer that disputes the frozen final value gets ONE fresh
        # evaluation of the same authored text, never an automatic pass.
        if (not _critic_review_passes(review)
                and _critic_completion_answer_objection(review)):
            answer_scope_rereviewed = True
            try:
                review = critic.complete_json(
                    _COMPLETE_CRITIC_SYSTEM + (
                        "\nSECOND INDEPENDENT REVIEW: A previous critique "
                        "appears to dispute the CODE-FROZEN final answer "
                        "rather than the authored reasoning. The final "
                        "answer and deterministic evidence quote are NOT "
                        "for your evaluation. Point to a SPECIFIC unsupported "
                        "claim in candidate_prose_only.reasoning if one "
                        "exists; otherwise PASS. Still reject any actual "
                        "invented evidence or wrong causal attribution.\n"
                    ),
                    json.dumps(review_payload, ensure_ascii=False),
                )
            except Exception as exc:
                failures.append({
                    "stage": "completion_answer_scope_rereview_backend",
                    "reason": str(exc)[:200],
                })
                continue
        if _critic_review_passes(review):
            return candidate, {
                "status": "accepted", "mode": "llm_reviewed_completion",
                "attempts": attempt + 1, "review": review,
                "request_sizes": request_sizes,
                "completion_answer_scope_rereviewed": answer_scope_rereviewed,
            }
        failures.append({
            "stage": "completion_critic",
            "reason": str(review.get("reason", ""))[:250]
                      if isinstance(review, dict) else "invalid_review",
            "repair_hint": str(review.get("repair_hint", ""))[:250]
                           if isinstance(review, dict) else "",
        })
    return None, {
        "status": "failed", "mode": "llm_reviewed_completion",
        "attempts": attempt + 1, "failures": failures,
        "request_sizes": request_sizes,
        "reviewed": False,
        "completion_answer_scope_rereviewed": answer_scope_rereviewed,
    }
