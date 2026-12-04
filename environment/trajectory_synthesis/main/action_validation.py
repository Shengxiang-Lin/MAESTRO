"""Deterministic validation and compilation of Main-visible action prose."""
from __future__ import annotations

import json
import re
from copy import deepcopy

from .generation_meta import GENERATION_PROCESS_RE
from .task_contract import contract_prose_issues, compile_prose_requirements


# A narrow check for a claim of a previous failed tool/Sub-Agent execution
# in trusted history consisting entirely of completed Sub-Agent reports.
_PAST_FAILED_ATTEMPT = re.compile(
    r"\b(?:previous|prior|earlier|last|initial|upstream)\s+"
    r"(?:\w+\s+){0,4}"
    r"(?:search|lookup|retrieval|sub[ -]?agent|task|attempt|"
    r"investigation|result|step)\s+"
    r"(?:\w+\s+){0,5}"
    r"(?:failed|errored|timed\s+out|was\s+unsuccessful|"
    r"returned\s+an?\s+error)\b"
    r"|\b(?:retry|re-?run|repeat)\s+"
    r"(?:\w+\s+){0,6}"
    r"(?:because|due\s+to|since)\s+"
    r"(?:\w+\s+){0,5}"
    r"(?:failed|error|unsuccessful|timed\s+out)\b",
    re.I,
)


# These are implementation terms, not Main-visible reasons for a decision.
# Keep the pattern narrow: "fixed deadline", "dependency" and genuine graph
# evidence in a user question are valid domain concepts.
_TRUSTED_MAIN_ORCHESTRATION_META = re.compile(
    r"\b(?:fixed|frozen|locked|pre[- ]?assigned|pre[- ]?determined)\s+"
    r"(?:(?:task|dependency|macro|investigation|execution)\s+){0,2}"
    r"(?:graph|batch|slots?|dispatch|schedule|workflow|plan|steps?)\b"
    r"|\b(?:current|next|assigned)\s+(?:fixed\s+)?(?:task\s+)?slot\b"
    r"|\b(?:the\s+)?(?:task|dependency)\s+graph\s+"
    r"(?:requires|mandates|dictates|specifies)\b"
    r"|\b(?:teacher[- ]owned|code[- ]owned)\s+"
    r"(?:tasks?|steps?|plans?|batch|dispatch)\b",
    re.I,
)


def trusted_main_reasoning_issues(reasoning: str, delivered: dict) -> list[str]:
    """Check Main-visible decisions, not the private generation machinery."""
    if not isinstance(reasoning, str):
        return ["invalid_main_reasoning"]
    issues = []
    if re.search(
        r"\b(?:reference_action_for_structure_only|"
        r"current_round_assignments_in_required_order)\b",
        reasoning, re.I,
    ):
        issues.append("internal_reference_action_leak")
    if _TRUSTED_MAIN_ORCHESTRATION_META.search(reasoning):
        issues.append("internal_orchestration_language")
    if _PAST_FAILED_ATTEMPT.search(reasoning):
        statuses = [
            record.get("finish_result", {}).get("status")
            for record in delivered.values()
        ]
        if not statuses or all(status == "done" for status in statuses):
            issues.append("invented_prior_subagent_failure")
    return issues


_FORBIDDEN = re.compile(
    r"\b(?:work_[A-Za-z0-9_]+|oracle|gold\s+(?:program|dag|answer)|"
    r"teacher\s+(?:task|answer|state)|macro\s*(?:task|id)|"
    r"synthetic|simulator)\b", re.I,
)


# Shared with the independent Untrusted publication guard.
_GENERATION_META = GENERATION_PROCESS_RE


# Hyphenated typed fields are ordinary prose, not legacy Entity IDs.
_TRUSTED_MAIN_IDENTIFIER = re.compile(
    r"\b(?:Case-\d+|Dossier-[A-Za-z0-9]+|PRJ-[A-Za-z0-9]+|"
    r"(?:Entity-(?!final\b|route\b)[A-Za-z0-9]+|ENT-[A-Za-z0-9]+)|MK-\d+|RK-\d+|Entry-\d+)\b", re.I,
)


_TRUSTED_MAIN_GENERIC_CLAUSE = re.compile(
    r"\b(?:identify the candidates meeting the evidence described "
    r"in the user question|combine the returned records by their "
    r"matching identifiers)\b",
    re.I,
)
# These words convey a task format, not a distinguishing clue. A specific
# quoted landmark, known ID, date or entity from the visible history must
# provide additional information beyond the provided reference instruction.
_TRUSTED_MAIN_TEMPLATE_FILLER = frozenset({
    "also", "another", "available", "based", "candidate", "candidates",
    "check", "checking", "clues", "combine", "confirm", "current",
    "described", "document", "documents", "evidence", "examine",
    "extract", "field", "fields", "find", "following", "given",
    "identify", "identifiers", "investigate", "investigation", "key",
    "keys", "later", "lookup", "matching", "mentioned", "names",
    "needed", "observations", "original", "previous", "provided",
    "question", "record", "records", "relevant", "report", "requested",
    "result", "results", "return", "review", "search", "source",
    "sources", "specific", "step", "task", "tasks", "target",
    "using", "values", "verify", "which", "without",
})


def _trusted_main_generic_template_only(
    instruction: str, reference: str, visible_prompt: str,
) -> bool:
    """Flag a copied generic clause only if it adds no visible real clue.

    The old substring ban rejected an otherwise concrete instruction simply
    because it also contained a stock phrase from the Stage-1 reference.
    Source IDs, source titles, output fields and boilerplate alone cannot
    make such a phrase substantive: those were already in the reference.
    The independent Critic still evaluates the entire natural assignment.
    """
    if not _TRUSTED_MAIN_GENERIC_CLAUSE.search(instruction):
        return False
    if instruction.strip().casefold() == reference.strip().casefold():
        return True
    base_terms = set(re.findall(r"\b[\w-]+\b", reference.casefold()))
    visible_terms = set(re.findall(r"\b[\w-]+\b", visible_prompt.casefold()))
    remaining = _TRUSTED_MAIN_GENERIC_CLAUSE.sub(" ", instruction).casefold()
    grounded_specifics = {
        term for term in re.findall(r"\b[\w-]+\b", remaining)
        if len(term) >= 4
        and term not in base_terms
        and term not in _TRUSTED_MAIN_TEMPLATE_FILLER
        and term in visible_terms
    }
    # Two distinct novel grounded terms avoids treating "Use M1_a and
    # return case_id" plus a copied boilerplate sentence as real prose.
    return len(grounded_specifics) < 2


def _trusted_main_task_prose_issues(
    draft: dict, assignments: list[dict], *, prompt: str,
) -> list[str]:
    """Fail closed on authored task prose before the fixed O1 slots are built.

    Source identities and task count are code-owned. Author can phrase a
    request, never fabricate a new lookup, upstream key, or output schema.
    The independent Critic separately reviews semantic correctness.
    """
    if not isinstance(draft, dict) or set(draft) != {"reasoning", "tasks"}:
        return ["trusted_main_task_prose_shape"]
    tasks = draft.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != len(assignments):
        return ["trusted_main_task_prose_slot_count"]
    allowed_identifiers = {
        token.casefold()
        for token in _TRUSTED_MAIN_IDENTIFIER.findall(
            prompt + "\n" + "\n".join(
                item["target_instruction"] + "\n" + item["context"]
                for item in assignments
            )
        )
    }
    if all(item.get("semantic_contract") for item in assignments):
        # Public O1 history is authoritative, not shortened handoff copies.
        allowed_identifiers = {token.casefold() for token in _TRUSTED_MAIN_IDENTIFIER.findall(prompt)}
    issues = []
    if isinstance(draft.get("reasoning"), str) and any(
        token.casefold() not in allowed_identifiers
        for token in _TRUSTED_MAIN_IDENTIFIER.findall(draft["reasoning"])
    ):
        issues.append("trusted_main_reasoning_invented_visible_identifier")
    if isinstance(draft.get("reasoning"), str) and (
        _TRUSTED_MAIN_ORCHESTRATION_META.search(draft["reasoning"])
    ):
        issues.append("trusted_main_internal_orchestration_language")
    for i, (item, expected) in enumerate(zip(tasks, assignments)):
        if not isinstance(item, dict) or set(item) != {
            "task_instruction", "context",
        }:
            issues.append(f"task_{i}_prose_shape")
            continue
        instruction = item["task_instruction"]
        context = item["context"]
        if not isinstance(instruction, str) or not 50 <= len(
            instruction.strip()
        ) <= (4000 if expected.get("semantic_contract") else 1200):
            issues.append(f"task_{i}_authored_instruction_invalid")
            continue
        if not isinstance(context, str):
            issues.append(f"task_{i}_authored_context_invalid")
            # Continue checking independent instruction errors as well.
            context = ""
        if instruction.strip() == expected["target_instruction"].strip():
            if not expected.get("semantic_contract"):
                issues.append(f"task_{i}_instruction_not_naturalized")
        if _trusted_main_generic_template_only(
            instruction, expected["target_instruction"], prompt,
        ):
            if not expected.get("semantic_contract"):
                issues.append(f"task_{i}_generic_template_repeated")
        if expected.get("semantic_contract"):
            issues.extend(f"task_{i}_{code}" for code in contract_prose_issues(
                instruction, expected["semantic_contract"]))
        if _TRUSTED_MAIN_ORCHESTRATION_META.search(instruction + " " + context):
            issues.append(f"task_{i}_internal_orchestration_language")
        known_sources = set().union(*(set(a["source_ids"]) for a in assignments))
        known_sources.update(re.findall(r"(?m)^- ([\w.-]+) \[", prompt))
        # Source-free tasks can name the origin of records already in Context.
        # New acquisition versus reused records is semantic; defer to Critic.
        if expected["source_ids"]:
            for access in re.finditer(r"\b(?:inspect|read|query|open|access)\b([^.!?;\n]*)", instruction, re.I):
                scope = re.split(r"\b(?:using|with|by|previously|earlier)\b", access[1], maxsplit=1, flags=re.I)[0]
                for sid in known_sources - set(expected["source_ids"]):
                    if re.search(r"(?<!\w)" + re.escape(sid) + r"(?!\w)", scope, re.I):
                        issues.append(f"task_{i}_source_scope_unapproved:{sid}")
        for sid in expected["source_ids"]:
            if not re.search(
                r"(?<![\w])" + re.escape(sid) + r"(?![\w])",
                instruction + " " + context,
                re.I,
            ):
                issues.append(f"task_{i}_source_scope_missing:{sid}")
        for identifier in _TRUSTED_MAIN_IDENTIFIER.findall(
            instruction + " " + context
        ):
            if identifier.casefold() not in allowed_identifiers:
                issues.append(f"task_{i}_invented_visible_identifier")
                break
        if _FORBIDDEN.search(instruction + " " + context):
            issues.append(f"task_{i}_private_contract_leak")
        if _GENERATION_META.search(instruction + " " + context):
            issues.append(f"task_{i}_generation_process_leak")
    return sorted(set(issues))


def _trusted_main_task_prose_repair_guidance(
    failures: list[dict], assignments: list[dict], *,
    visible_prompt: str = "",
) -> list[str]:
    """Turn a rejected public-language draft into actionable, scoped feedback.

    Only task indices and CURRENT-ROUND public contracts appear here. No
    private DAG IDs, future results or verbatim Critic dialogue are exposed.
    """
    guidance = []
    if any("trusted_main_task_prose_slot_count" in f.get("errors", []) for f in failures[-2:]):
        guidance.append("Return exactly " + str(len(assignments)) +
                        " task objects in the supplied order. Do not combine slots, even "
                        "when two sources serve the same later goal. Slot sources: " +
                        json.dumps([a["source_ids"] for a in assignments]) + ".")
    for failure in failures[-2:]:
        if failure.get("stage") != "trusted_main_task_prose_guard":
            continue
        for issue in failure.get("errors", []):
            match = re.fullmatch(r"task_(\d+)_(.+)", issue)
            if not match:
                continue
            index = int(match.group(1))
            kind = match.group(2)
            if not 0 <= index < len(assignments):
                continue
            task = assignments[index]
            label = f"Task {index + 1}: "
            if kind == "authored_context_invalid":
                guidance.append(
                    label + "Return context as a string. Include relevant "
                    "visible clues or earlier findings when needed; "
                    "an empty string is acceptable if the instruction "
                    "is self-contained. Avoid unnecessary duplication."
                )
            elif kind.startswith("condition_missing:"):
                step_number = int(kind.split(":", 1)[1])
                contract = task.get("semantic_contract", {})
                for step in contract.get("steps", []):
                    if step["step"] == step_number:
                        guidance.append(label + "Restore the scoped condition: " + step["instruction"])
            elif kind == "internal_orchestration_language":
                guidance.append(
                    label + "Remove references to internal scheduling, "
                    "preassigned tasks or program machinery. Describe "
                    "only the specific visible evidence and practical "
                    "investigation to perform."
                )
            elif kind == "invented_visible_identifier":
                # The original Guard already defines visibility from
                # the public Main prompt and this round's task contracts.
                # Repair guidance uses that SAME surface, never private
                # Oracle rows or future Sub-Agent answers. Rank literals
                # present in THIS task's context first.
                local_text = (task["target_instruction"] + "\n" +
                              task["context"])
                visible_text = visible_prompt + "\n" + "\n".join(
                    item["target_instruction"] + "\n" + item["context"]
                    for item in assignments
                )
                visible = {
                    token.casefold(): token for token
                    in _TRUSTED_MAIN_IDENTIFIER.findall(visible_text)
                }
                examples = list(dict.fromkeys(
                    token for token in (
                        _TRUSTED_MAIN_IDENTIFIER.findall(local_text) +
                        _TRUSTED_MAIN_IDENTIFIER.findall(visible_prompt)
                    ) if token.casefold() in visible
                ))
                if examples:
                    guidance.append(
                        label + "An entity/reference ID in your draft does "
                        "not occur in the current public question or "
                        "returned Sub-Agent history. Copy IDs character "
                        "for character; do not guess or synthesize them. "
                        "Visible identifiers to check against (not an "
                        "assertion that they are interchangeable): " +
                        ", ".join(examples[:16]) + ". Only use an ID "
                        "when its relation to THIS source/task is supported."
                    )
                else:
                    guidance.append(
                        label + "No matching concrete identifier is "
                        "visible in the current public question or prior "
                        "Sub-Agent feedback. Remove any invented ID and "
                        "refer to the known clue or evidence source instead."
                    )
            elif kind.startswith("source_scope_unapproved:"):
                guidance.append(label + "Do not swap or merge slots. This slot permits only "
                                + ", ".join(task["source_ids"]) + ". Revise the instruction, "
                                "not just its source label; retain this slot's output fields "
                                + ", ".join(task["output_fields"]) + ". Rewrite reasoning if it "
                                "describes another investigation. The current requirement is: "
                                + task["target_instruction"])
            elif kind in {"generic_template_repeated",
                          "instruction_not_naturalized"}:
                names = ", ".join(
                    s.get("title", s["source_id"])
                    for s in task.get("public_source_descriptions", [])
                )
                sources = ", ".join(task["source_ids"]) or (
                    "previously returned evidence"
                )
                fields = ", ".join(task["output_fields"])
                guidance.append(
                    label + "Rewrite the instruction as a concrete, "
                    "distinct investigation, not a generic template. "
                    f"Name current permitted source IDs ({sources}), "
                    + (f"public source titles ({names}), " if names else "")
                    + f"and specifically request fields ({fields}). "
                    "Use only already provided clues, never future facts."
                )
    return list(dict.fromkeys(guidance))


def _trusted_main_compile_task_prose(
    draft: dict, assignments: list[dict], template: dict,
) -> dict:
    """Keep exact fixed slots; edit only publicly visible task prose.

    The source/field contract is appended by code only when necessary.
    The original already-visible parent Result is attached verbatim to
    dependent contexts, avoiding accidental information loss in paraphrase.
    """
    tasks = deepcopy(template["params"]["tasks"])
    for i, (item, expected) in enumerate(zip(draft["tasks"], assignments)):
        instruction = compile_prose_requirements(item["task_instruction"].strip(), expected)
        missing = [
            field.replace("_", " ")
            for field in expected["output_fields"]
            if field.casefold() not in instruction.casefold()
            and field.replace("_", " ").casefold() not in instruction.casefold()
        ]
        if missing:
            instruction = instruction.rstrip().rstrip(".") + (
                ". Report " + ", ".join(missing) + "."
            )
        context = item["context"].strip()
        if expected["needs_upstream"]:
            evidence = expected["context"]
            # Preserve the authored handoff without a character quota.
            # Append the existing upstream evidence exactly once.
            context = context.replace(evidence, "").strip()
            # Authors sometimes repeat individual parent groups but not the
            # whole assembled block. Remove only exact, complete group
            # copies; differing statements must survive for the Critic.
            groups = re.split(r"(?=Earlier returned group \d+\. )", evidence)
            for group in groups:
                group = group.strip()
                if group and group in context:
                    context = context.replace(group, "").strip()
            context = (context + "\n\n" if context else "") + evidence
        tasks[i]["task_instruction"] = instruction
        tasks[i]["context"] = context
    return {
        "action": "delegate_task",
        "reasoning": draft["reasoning"],
        "params": {"tasks": tasks},
    }


def action_issues(action: dict, assignments: list[dict],
                  *, prompt: str) -> list[str]:
    from environment.decision_supervision import action_surface_issues
    errors = action_surface_issues(action)
    if not isinstance(action, dict) or action.get("action") != "delegate_task":
        return ["expected_delegate_task_action"]
    reasoning = action.get("reasoning")
    if not isinstance(reasoning, str) or not 25 <= len(reasoning) <= 1600:
        errors.append("invalid_main_reasoning")
    params = action.get("params")
    tasks = params.get("tasks") if isinstance(params, dict) else None
    if not isinstance(tasks, list) or len(tasks) != len(assignments):
        return errors + ["wrong_parallel_batch_cardinality"]
    all_action_text = json.dumps(action, ensure_ascii=False)
    if _FORBIDDEN.search(all_action_text):
        errors.append("internal_teacher_language")
    # The machine-readable action label is legitimately "delegate_task".
    # Scan natural-language fields ONLY: internal planning vocabulary in
    # Main prose is forbidden, but the O1 action schema is not prose.
    prose = [reasoning] if isinstance(reasoning, str) else []
    prose.extend(
        value for task in tasks if isinstance(task, dict)
        for value in (task.get("task_instruction"), task.get("context"))
        if isinstance(value, str)
    )
    if any(_GENERATION_META.search(text) for text in prose):
        errors.append("generation_process_leak")
    for i, (task, expected) in enumerate(zip(tasks, assignments)):
        if not isinstance(task, dict):
            errors.append(f"task_{i}_not_an_object")
            continue
        instruction = task.get("task_instruction")
        context = task.get("context")
        model = task.get("model")
        tools = task.get("tools")
        if not isinstance(instruction, str) or not 35 <= len(instruction) <= expected.get(
                "instruction_limit", 4500 if expected.get("semantic_contract") else 1500
            ):
            errors.append(f"task_{i}_invalid_instruction")
        if not isinstance(context, str):
            errors.append(f"task_{i}_invalid_context")
        if model != expected["model"]:
            errors.append(f"task_{i}_model_mismatch")
        if tools != expected["tools"]:
            errors.append(f"task_{i}_tool_scope_mismatch")
        mirror = expected.get("archive_mirror")
        if mirror and isinstance(instruction, str):
            if (mirror["endpoint"] in instruction) != mirror["selected"]:
                errors.append(f"task_{i}_acquisition_endpoint_mismatch")
        if isinstance(instruction, str) and expected["source_ids"]:
            if not all(sid in instruction + " " + str(context)
                       for sid in expected["source_ids"]):
                errors.append(f"task_{i}_source_identifiers_missing")
        if expected["needs_upstream"] and isinstance(context, str):
            # Include at least one real upstream identity when available;
            # generic references to "earlier findings" are insufficient.
            identifiers = set(re.findall(
                r"(?:Case-\d+|MK-\d+|RK-\d+|Entry-\d+)",
                expected["context"],
            ))
            if identifiers and not any(
                token in context for token in identifiers
            ):
                errors.append(f"task_{i}_upstream_identifier_missing")
            elif not identifiers and "Previously returned result:" not in context:
                errors.append(f"task_{i}_upstream_result_not_transmitted")
    return errors


def completion_issues(action: dict, *, expected_answer: str,
                      delivered: dict) -> list[str]:
    """Guard teacher-verified completion against unsupported prose.

    The final answer stays frozen by the trusted Scene. Only preceding
    public Finish Results can justify the completion rationale.
    """
    if not isinstance(action, dict) or action.get("action") != "complete":
        return ["invalid_completion_action"]
    if action.get("params") != {"answer": expected_answer}:
        return ["completion_answer_not_teacher_verified"]
    reasoning = action.get("reasoning")
    if not isinstance(reasoning, str) or not 45 <= len(reasoning) <= 1600:
        return ["invalid_completion_reasoning"]
    from environment.decision_supervision import action_surface_issues
    issues = action_surface_issues(action)
    if _FORBIDDEN.search(reasoning) or _GENERATION_META.search(reasoning):
        issues.append("completion_generation_or_private_leak")
    visible_result_quotes = [
        row["finish_result"]["result"].strip().replace("\n", " ")[:360].rstrip()
        for row in delivered.values()
    ]
    if not any(quote and quote in reasoning
               for quote in visible_result_quotes):
        issues.append("completion_not_grounded_in_visible_result")
    return issues


def _complete_reasoning_prose(
    authored: str, delivered: dict, *, max_authored_chars: int = 900,
) -> tuple[str | None, str | None]:
    """Append a short *public* evidence quote, never a generic conclusion.

    Keep the Author's complete sentences (no slicing in the middle of a
    word or sentence). If even the first sentence exceeds the safe budget,
    reject and let the existing Author revision/fallback path handle it.
    The Critic receives precisely the authored prefix we will publish.
    """
    quotes = [
        row["finish_result"]["result"].strip().replace("\n", " ")[:360].rstrip()
        for row in delivered.values()
    ]
    quotes = [quote for quote in quotes if quote]
    if not quotes:
        return None, "completion_lacks_public_evidence"
    citation = ' Evidence: "' + quotes[-1] + '".'
    # Reserve room for the citation even if the ORIGINAL authored draft
    # contains the quote: it may be in a sentence trimmed away below.
    budget = min(max_authored_chars, 1600 - len(citation) - 1)
    if budget < 45:
        return None, "completion_insufficient_reasoning_budget"
    prefix = authored.strip()
    if len(prefix) > budget:
        # Only truncate after a completed sentence. Never silently
        # publish half of the final word or an unfinished clause.
        boundaries = list(re.finditer(
            r'[.!?][\\"\u201d\u2019]?(?=\s|$)', prefix[:budget]
        ))
        if not boundaries:
            return None, "completion_no_sentence_boundary_within_budget"
        prefix = prefix[:boundaries[-1].end()].strip()
    if prefix and prefix[-1] not in '.!?\\"\u201d\u2019':
        prefix += "."
    suffix = "" if any(quote in prefix for quote in quotes) else citation
    if len(prefix) + len(suffix) > 1600:
        return None, "completion_reasoning_budget_exceeded"
    return prefix + suffix, prefix


