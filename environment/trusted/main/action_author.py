"""Main-Agent action surface authoring and independent guarded review.

Teacher determines which Macro slots are legal; the Author writes only
O1-compatible language. The Author never receives current/future results.
"""
from __future__ import annotations

import json
import re
from copy import deepcopy

from environment.generate_question.execution.evidence_tools import (
    legacy_tools_from_task, registered_o1_tool_names,
    tools_from_primitive_steps,
)
from .generation_meta import GENERATION_PROCESS_RE
from .task_contract import (compile_task_contract, contract_prose_issues,
                            critic_repair_guidance,
                            public_identifier_join, complete_prose_review,
                            compile_prose_requirements, complete_main_request)

_AUTHOR_SYSTEM = """Write one realistic Orchestra-o1 Main-Agent decision.
The action MUST delegate exactly the supplied independent tasks in this round,
using action='delegate_task', params.tasks with task_instruction, context, model,
and tools. Only write reasoning, task_instruction and context prose.
The model/tools fields are IMMUTABLE teacher-owned fields, not your choices.
The deterministic compiler will supply them to the final O1 action.
This is an offline evidence simulator: workspace:// is a source handle,
not a physical file, and GoogleSearchAction/ExtractUrlContentAction are
valid simulated access tools for synthetic text/table evidence.
Never change the number or order of assigned tasks. Do not write Macro IDs.
Reflect previous Sub-Agent findings accurately. Include concrete identifiers
from *already returned* results when they are needed for keyed lookups.
Do not mention Oracle, Teacher, Gold DAG, synthetic, or hidden future evidence.
You are describing tasks in a controlled source workspace; do not claim real
web browsing or media decoding has already happened. Never fabricate a result.
Use JSON only with action, reasoning, params. The reasoning should explain
why these particular tasks can run together now and what remains unresolved.
"""

_CRITIC_SYSTEM = """Independently assess ONLY THE GENERATED PROSE for
an Orchestra-o1 Main decision in an OFFLINE simulated evidence environment.

All action structure, task count/order, model routing, source permissions and
O1 tool names have already been validated by deterministic code. They are
FROZEN: You MUST NOT evaluate, modify, or reject tools, model, cardinality,
tool necessity, or extra hidden source_ids fields. Your candidate payload
intentionally OMITS them. A task that only synthesizes previously returned
facts needs no tools and is fully legal.

Environment semantics: workspace:// tokens are SIMULATED source handles,
NOT physical files that the agent must open. GoogleSearchAction and
ExtractUrlContentAction can denote simulated search/extract evidence access
in the teacher trace, including reserved *.example.invalid URL fixtures.
No actual network access is performed. You MUST NOT reject a task merely
because a synthetic source is not an actual website or because it uses
GoogleSearchAction on simulated text/table observations. All tool
feasibility has ALREADY been fixed by the source-access contract.

Review only: Is the instruction specific, natural and semantically aligned
with the provided assignment? Does the context accurately reuse previously
returned Sub-Agent findings, without inventing facts from the future?
Does the reasoning respect the current independence/dependency situation?
An internal Macro ID or fabricated result is an error. Do not demand
identifiers which are private metadata rather than part of O1 output.
Return JSON only:
{"verdict":"pass"|"fail","grounded":true|false,
"assignment_fidelity":true|false,"o1_style":true|false,
"reason":"short reason","repair_hint":"specific prose-only change"}
"""


# V1.4 trusted orchestration fixes each dependency-safe Main dispatch.
# The Author writes grounded reasoning ONLY, not task count or tool routing.
TRUSTED_MAIN_REASONING_AUTHOR_SYSTEM = """You are the Main-Agent deciding the next
investigation from the user question and the Sub-Agent feedback ACTUALLY
returned so far. Output JSON with ONLY {"reasoning":"..."}.

The assigned investigations are supplied as context. Their number, order,
instructions, source permissions, tools and model are fixed. Explain WHY
these tasks are appropriate at this round and what remains to be checked;
do not author an action, task list or new assignment. Use ONLY evidence
visible in prior Sub-Agent results. Never assert an earlier retrieval or
Sub-Agent failed unless the provided history shows that failure. A completed
intermediate lookup is NOT a failure just because downstream work remains.
Contradictory independent source documents do NOT imply a malfunctioning
Sub-Agent. Do not claim to have executed pending verification or seen
future results. Do not mention internal reference actions or model-review
machinery. Respond with the reasoning field only.
"""

TRUSTED_MAIN_REASONING_CRITIC_SYSTEM = _CRITIC_SYSTEM + """
The Trusted Main model authored ONLY reasoning; task instructions, count, order,
tools and model are fixed by the executable plan. Review factual claims in
reasoning against actually Main-visible Sub-Agent results and the supplied
CURRENT-ROUND tasks. Reject invented earlier errors/retries, completed checks
or premature findings.

IMPORTANT MACRO SCOPE: The overall user question is a MULTI-STEP goal.
The fixed current-round tasks may perform just one intermediate key lookup,
even when the eventual answer requires comparing two later sources. An index
lookup that returns the record key for a dependent index is legitimate:
DO NOT demand that the Main skip this dependency and retrieve the final
metric tables now. Validate the author's explanation against the exact
current_round_task_contract and what has already been returned, NOT against
a proposed alternative plan or immediate completion of the entire question.
A valid criticism must identify a concrete ungrounded claim in the authored
reasoning. Never object merely that a later task remains necessary.

If current_round_evidence_contract.observed_identifier_set_relations is
nonempty, its literal overlap was calculated deterministically from two
ALREADY RETURNED public Result lists. The correct set intersection is
exactly shared_identifiers. Do not hallucinate membership in either list.
This proves only the textual overlap, NOT that the source claims are true,
nor that a downstream archival answer has already been obtained. If a
reasoning draft disputes this overlap, reject it; if the reasoning uses
the overlap faithfully, do not invent a mathematical objection.
Do not ask for changes to task prose or frozen dispatch. Return the normal
three axes.
"""

TRUSTED_MAIN_TASK_PROSE_AUTHOR_SYSTEM = """You are an Orchestra-o1 Main-Agent
writing the next investigation decision and its Sub-Agent instructions.

The upcoming investigations are listed in the provided order. Write
exactly one task_instruction and context per listed investigation.
Preserve the task count, order, allowed sources, output fields and models;
do not add, skip or substitute tasks or select new tools.

Return EXACTLY:
{"reasoning":"...",
 "tasks":[{"task_instruction":"...","context":"..."}]}

For each task_instruction, give an actionable request: which public source
to inspect, which specific clue/identifier/date/relationship from the
question or earlier Sub-Agent feedback to use, and which values to return.
Source handles, required outputs and omitted scoped conditions are completed by
the compiler before review. Express the investigation faithfully; do not switch
sources or reinterpret any filter. Follow the supplied slot order exactly.
Parallel investigations need distinct source-specific instructions, not
a shared generic sentence. Do not copy reference instructions verbatim.
Do not write tool names, models or internal task identifiers.

For each context, include only the relevant handoff information needed
for the investigation, using available user clues or ALREADY returned
Sub-Agent results. Prefer concise prose; an empty string is acceptable
if the instruction already provides all necessary context. On the first round, do not imply a previous
Sub-Agent retrieval. Previously returned result strings are attached
separately after generation; there is no need to copy them in full.
Do not invent source content, outcomes, errors, retries or future facts.

Avoid copying opaque IDs or entire measurement tables into reasoning.
Use natural references such as "the previously identified event". Query keys
and verbatim earlier evidence are supplied by code in Context. When an ID is
essential, copy it exactly. Do not invent source-pair names such as M1/M3.
A rejected previous draft is NOT a reasoning template: revise its
reasoning as well as its instructions when feedback concerns factual claims.

For reasoning, speak as the investigator: explain the evidence currently
available, why these particular inquiries can proceed now, and what they
will help establish. Do not describe the internal construction or
scheduling process, procedural machinery, or why software chose a step.
An earlier successful intermediate lookup is not a failed task.
Only claim facts visible in the original question and earlier feedback.
Return JSON only, with reasoning and tasks, no extra fields.
"""

TRUSTED_MAIN_TASK_PROSE_CRITIC_SYSTEM = _CRITIC_SYSTEM + """
This is Trusted Main trusted, fixed-dispatch natural-language authoring.
The number/order of slots, model, tool routing, source permissions
and required output fields are code-verified and IMMUTABLE.
Assess the authored reasoning AND EACH task_instruction/context:
Does each assignment explain the actual local evidence question and
requested fields, name only permitted sources, correctly use existing
Sub-Agent feedback, and avoid pretending later dependencies or checks
have already completed? Reject generic boilerplate that could apply
to any source, wrong entity-to-field attribution, invented source
content, fake earlier errors, or future task results.
A short verbatim earlier public result may be appended by the code for
evidence fidelity; this is not model-generated hallucination.
Do not change or criticize frozen dispatch, tools, model or slot order.
In particular, an intermediate key lookup is valid even if the overall
question eventually requires later downstream evidence.
The exact current_round_task_contract and task_prose_constraints are
immutable: a source may support a chain of several lookups within ONE
assigned investigation if that is the listed task. Do not demand splitting
it into new rounds or additional delegated tasks. Do not demand fields from
the user's FINAL question in a local intermediate Result, or modify this
round's required_output_fields. If the authored prose improperly asks for
an unassigned field or prematurely asserts a result, identify THAT
concrete authored claim and reject it; never "repair" the frozen contract.
Return the normal JSON verdict and boolean review axes.
"""


TRUSTED_MAIN_TASK_PROSE_AUTHOR_SYSTEM += """
Each investigation includes its COMPLETE local semantic_contract. Follow its
source-to-key bindings, scoped filters, joins and computations, not a guessed
plan inferred from the final question. A filter on event_year is NOT a filter
on date_a/date_b. Keep intermediate lookup values distinct from final output
fields. Do not claim that an upstream source already returned a later value.
Use the exact local conditions. The compiler can fill an omitted clause;
it will not repair a condition you contradict.
Write concise instructions, normally 2-5 sentences. Context is a short handoff,
not a copy of earlier Result or Summary. Those are attached once by code.
"""
TRUSTED_MAIN_TASK_PROSE_CRITIC_SYSTEM += """
The semantic_contract is the authoritative specification of THIS investigation.
Check ALL local conditions and lookup/join bindings, not just sources/outputs.
In particular an event_year filter selects the earlier event/entity record;
it does not require independent metric dates to be in the same year range.
A retained entity_final field can be the key used to associate observation rows.
Future purpose is allowed: "after this lookup we can compare the measurements"
does not claim the current task returns both measurements. Reject only an
actual current-scope misstatement or a claimed completed future result.
A source-free task may refer to returned records by their original source names.
Distinguish inspecting those records from asking for new acquisition; reject
an actual new retrieval outside the current source scope.
A grounded project-key filter may be equivalent to joining that singleton key;
do not reject an equivalent filter ordering by itself. Still reject omitted
joins or entity bindings. A public question can define what an intermediate
entity represents; judge that interpretation against the question and source
descriptions, not field spelling alone.
For a failed review also return issues, a list of objects with task_index
(zero-based, or null for reasoning), field (reasoning/task_instruction/context),
kind (missing_condition/wrong_condition/wrong_lookup/extra_output/
unsupported_claim/false_dependency/style), quote (EXACT offending candidate
text; empty only for an omission), and contract_step (the local step number,
or null for an unsupported historical assertion). Never ask to alter a required
output or filter. A task may inspect intermediate fields without returning them.
Style alone is advisory: fail only for a concrete factual or task-scope error.
"""

TRUSTED_MAIN_TASK_PROSE_CRITIC_SYSTEM = TRUSTED_MAIN_TASK_PROSE_CRITIC_SYSTEM.replace(
    '"repair_hint":"specific prose-only change"}',
    '"repair_hint":"specific prose-only change","issues":[]}'
)
TRUSTED_MAIN_TASK_PROSE_CRITIC_SYSTEM += """
ALWAYS include issues, including an empty array [] on a passing review.
Keep reason under 320 characters, repair_hint under 240, and at most 3 issues.
Each quote is an EXACT short substring under 180 characters, without ellipses.
Do not restate the entire candidate or write a replacement instruction.
Return a complete object ending with the issues array and closing brace.
A passing response has this exact shape:
{"verdict":"pass","grounded":true,"assignment_fidelity":true,"o1_style":true,
"reason":"brief evidence-based assessment","repair_hint":"","issues":[]}
"""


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


def _critic_dispatch_rewrite_request(review: dict) -> bool:
    """Detect a likely out-of-scope suggestion, never auto-accept prose.

    A second INDEPENDENT review is required because a critique can still
    point to a genuine unsupported request in the authored instruction.
    """
    if not isinstance(review, dict) or review.get("verdict") != "fail":
        return False
    hint = (str(review.get("reason", "")) + " " +
            str(review.get("repair_hint", ""))).casefold()
    return bool(re.search(
        r"(?:split (?:the |this )?(?:task|investigation|lookup)|"
        r"separate (?:the |this )?(?:task|investigation) into|"
        r"(?:add|change|replace|modify|update|remove|drop|omit) .{0,100}"
        r"(?:output_fields|required_output_fields|output fields|fields to return|entity_final)|"
        r"(?:next|another) (?:round|delegation) (?:should|must|to))",
        hint,
    ))


def _critic_future_plan_objection(review: dict, reasoning: str) -> bool:
    """A located conditional-plan criticism deserves re-review, not auto-pass."""
    if not isinstance(review, dict) or review.get("verdict") != "fail":
        return False
    for issue in review.get("issues") or []:
        if not isinstance(issue, dict) or issue.get("field") != "reasoning":
            continue
        quote = issue.get("quote")
        if not isinstance(quote, str):
            continue
        prefix = re.split(r"\.\.\.|…", quote, maxsplit=1)[0].strip()
        if len(prefix) >= 12 and prefix in reasoning and re.search(
                r"\b(?:once|after|before|later|subsequently|so that|to enable)\b", prefix, re.I):
            return True
    return False


def _critic_completion_answer_objection(review: dict) -> bool:
    """A reviewer may be debating the frozen answer instead of prose."""
    if not isinstance(review, dict) or review.get("verdict") != "fail":
        return False
    reason = (str(review.get("reason", "")) + " " +
              str(review.get("repair_hint", ""))).casefold()
    return bool(re.search(
        r"(?:final answer|answer (?:is|was)|recalculate|"
        r"mathematically incorrect|calculation is (?:incorrect|wrong)|"
        r"replace (?:the )?(?:answer|result)|"
        r"requires? (?:dates|events) (?:in|after) 2025)",
        reason,
    ))


def _critic_review_passes(review: dict) -> bool:
    return (
        isinstance(review, dict)
        and review.get("verdict") == "pass"
        and all(review.get(key) is True for key in (
            "grounded", "assignment_fidelity", "o1_style",
        ))
    )


def _review_only_frozen_tool_objection(review: dict) -> bool:
    """An invalid tool critique is not a reason to reject reviewed prose.

    Re-review from a tool-neutral view; do not auto-accept the action.
    """
    if not isinstance(review, dict) or review.get("verdict") != "fail":
        return False
    reason = str(review.get("reason", "")) + " " + str(
        review.get("repair_hint", "")
    )
    return (
        bool(re.search(
            r"GoogleSearchAction|ExtractUrlContentAction|ExecuteCodeAction|"
            r"tool\s+(?:choice|selection|feasibility|availability)|"
            r"workspace://|simulated\s+source\s+tools", reason, re.I,
        ))
        and bool(re.search(
            r"(?:inappropriate|invalid|should\s+(?:not|instead)|"
            r"replace|cannot|violat|not\s+applicable|not\s+allowed|"
            r"wrong\s+tool)", reason, re.I,
        ))
    )


def _tool_neutral_review_payload(prompt: str, assignments: list[dict],
                                 candidate: dict) -> dict:
    # Remove tool-routing instructions only for the *second* reviewer
    # perspective. The published Action itself is not modified.
    question = prompt.split("==== QUESTION ====", 1)[-1].split(
        "====", 1
    )[0].strip()
    return {
        "current_user_question": question[:1800],
        "assignment_prose_goals_in_required_order": [{
            "expected_output_fields": a["output_fields"],
            "needs_upstream": a["needs_upstream"],
            "expected_context": a["context"],
        } for a in assignments],
        "candidate_prose_only": {
            "reasoning": candidate["reasoning"],
            "tasks": [{
                "task_instruction": re.sub(
                    r"(?:GoogleSearchAction|ExtractUrlContentAction|"
                    r"ExecuteCodeAction)", "[authorized tool]",
                    task["task_instruction"],
                ),
                "context": task["context"],
            } for task in candidate["params"]["tasks"]],
        },
        "fixed_tool_feasibility_already_checked": True,
        "review_rule": (
            "Review semantic task goal, accuracy, and visible history only. "
            "Tool choice and simulated source accessibility are outside scope."
        ),
    }


def _short(value, limit=500) -> str:
    text = str(value).strip().replace("\n", " ")
    if len(text) <= limit:
        return text
    prefix = text[:max(0, limit - 3)]
    # Never manufacture an ID prefix by clipping through a token.
    pieces = prefix.rsplit(None, 1)
    return (pieces[0].rstrip() if len(pieces) == 2 else "") + "..."


def _prior_context(
    target: dict, delivered: dict[str, dict], *, max_chars: int = 3200,
) -> str:
    parents = target["depends_on"]
    if not parents:
        return ("Original user question and the named workspace source "
                "descriptions; this assignment requires no earlier result.")
    fragments = []
    for index, parent in enumerate(parents, 1):
        if parent not in delivered:
            raise ValueError("trusted_main_undelivered_parent_for_context")
        item = delivered[parent]
        result = item["finish_result"]
        fragments.append(
            (f"Earlier returned group {index}. " if
             "required_tools" in target and len(parents) > 1 else "")
            + "Previously returned result: " + _short(result["result"], 1400)
            + "; Sub-Agent summary: " + _short(result["summary"], 280)
        )
    return _short(" ".join(fragments), max_chars)


def _assignment(target: dict, catalog: dict[str, dict],
                delivered: dict[str, dict], *,
                model_alias: str = "model_1",
                compile_contract: bool = False) -> dict:
    source_ids = list(target["source_ids"])
    output = ", ".join(target["outputs"]["typed_relation"])
    sources = [
        f"{sid} ({catalog[sid]['title']}; "
        f"{catalog[sid]['modality_hint']}"
        + (f"; known URL: {catalog[sid]['resource_url']}"
           if catalog[sid].get("resource_url") else "")
        + ")"
        for sid in source_ids
    ]
    source_intro = (
        "Examine the assigned workspace source(s): " + "; ".join(sources)
        if sources else
        "Cross-reference the previously returned Sub-Agent findings"
    )
    has_keyed = any(
        step["op"] == "lookup_by_key"
        for step in target["operator_chain"]
    )
    if has_keyed:
        action = (
            "Use the record key provided by an earlier result to retrieve "
            "only the matching observation. Do not read an entire keyed table."
        )
    elif source_ids:
        action = (
            "Identify the candidates meeting the evidence described in "
            "the user question. Preserve their original identifiers."
        )
    else:
        action = (
            "Combine the returned records by their matching identifiers; "
            "do not invent missing evidence or apply future-stage filters."
        )
    workflows = []
    for step in target["operator_chain"]:
        contract = step.get("evidence_acquisition") or {}
        strategy = contract.get("strategy")
        if strategy == "search_then_extract":
            workflows.append(
                "First use GoogleSearchAction to locate a relevant page and "
                "obtain its URL; then use ExtractUrlContentAction with that "
                "returned URL and an evidence-specific browse_query. Do not "
                "assume the URL before searching."
            )
        elif strategy == "direct_extract":
            workflows.append(
                "Use ExtractUrlContentAction to inspect the supplied known "
                "source URL with a targeted browse_query."
            )
        elif strategy == "search_only":
            workflows.append(
                "Use GoogleSearchAction to retrieve supporting search "
                "snippets; a separate page extraction is not required."
            )
    if any(step.get("computation_execution") for step in target["operator_chain"]):
        workflows.append("Use ExecuteCodeAction to compute the required result from the available operands.")
    instruction = (
        f"{source_intro}. {action} "
        + " ".join(dict.fromkeys(workflows))
        + f" Return {output} and briefly explain "
          "which available observations support the finding."
    )
    if "required_tools" in target:
        tools = list(target["required_tools"])
        if tools != tools_from_primitive_steps(target["operator_chain"]):
            raise ValueError("trusted_main_macro_acquisition_tool_drift")
    else:
        if any("evidence_acquisition" in step
               for step in target["operator_chain"]):
            raise ValueError("trusted_main_frozen_acquisition_tools_missing")
        # Pre-contract Scene snapshots remain usable, but should be
        # regenerated at Stage 1 for fully audited tool requirements.
        tools = legacy_tools_from_task(target, catalog)
    if any(name not in registered_o1_tool_names() for name in tools):
        raise ValueError("trusted_main_unknown_o1_tool_in_assignment")
    contract = compile_task_contract(target, catalog) if compile_contract else None
    if contract is not None:
        if not contract["operator_supported"]:
            raise ValueError("trusted_main_unsupported_local_task_operator")
        witness = public_identifier_join(target, delivered)
        if witness is not None:
            contract["observed_identifier_join"] = witness
        instruction = contract["reference_instruction"]
    return {
        **({"semantic_contract": contract} if contract is not None else {}),
        "target_instruction": instruction,
        "context": _prior_context(target, delivered),
        "model": model_alias,
        "tools": tools,
        "source_ids": source_ids,
        "public_source_descriptions": [{
            "source_id": sid,
            "title": catalog[sid]["title"],
            "modality": catalog[sid]["modality_hint"],
        } for sid in source_ids],
        "output_fields": list(target["outputs"]["typed_relation"]),
        "needs_upstream": bool(target["depends_on"]),
        "keyed_lookup": has_keyed,
    }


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
            context = (context + "\n\n" if context else "") + evidence
        tasks[i]["task_instruction"] = instruction
        tasks[i]["context"] = context
    return {
        "action": "delegate_task",
        "reasoning": draft["reasoning"],
        "params": {"tasks": tasks},
    }


def proposed_template_action(assignments: list[dict]) -> dict:
    if not assignments:
        raise ValueError("trusted_main_no_assignments")
    if len(assignments) == 1:
        reason = (
            "The next investigation depends on the currently available "
            "evidence, so I will delegate this prerequisite before "
            "planning the following step."
        )
    else:
        reason = (
            "These investigations are independent at this point. I will "
            "delegate them together, then use the returned findings to "
            "plan the dependent follow-up work."
        )
    return {
        "action": "delegate_task",
        "reasoning": reason,
        "params": {"tasks": [{
            "task_instruction": item["target_instruction"],
            "context": item["context"],
            "model": item["model"],
            "tools": item["tools"],
        } for item in assignments]},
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


_COMPLETE_AUTHOR_SYSTEM = """Write one concise, naturally phrased
Orchestra-o1 Main-Agent COMPLETE rationale. The final answer is already
teacher-verified and must NOT be changed. Only use earlier public Sub-Agent
Finish Results; never mention private Oracle, revision feedback, a Critic,
or future observations. Explain why those results are sufficient to answer.
Return JSON: {"reasoning": "one or two evidence-grounded sentences"}.
"""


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


_COMPLETE_CRITIC_SYSTEM = """Review ONLY the Main-Agent's AUTHORED
completion reasoning for factual support and O1 style. The final answer
is code-frozen and NOT submitted for your review; public Sub-Agent results
are provided as previously returned evidence. Do not critique, recompute
or demand changes to the final answer, typed response fields, prior source
results or arithmetic already determined by the frozen task. A condition
like "review events in or after 2025" applies to those review events, NOT
automatically to unrelated metric dates used for a midpoint calculation.
Evaluate only whether the AUTHOR'S NEW REASONING asserts facts supported
by the visible history and explains why no further delegation is needed.
Reject invented observations, wrong source associations, premature claims,
generator revisions or unsupported causal explanations. Do NOT review
tools, source-access routes, model choices, or hidden Macro metadata.
Return JSON only: {"verdict":"pass"|"fail","grounded":true|false,
"assignment_fidelity":true|false,"o1_style":true|false,
"reason":"brief reason","repair_hint":"concrete prose-only change"}.
"""


def author_complete_action(*, template: dict, prompt: str,
                           delivered: dict, author=None, critic=None,
                           max_revisions: int = 2) -> tuple[dict | None, dict]:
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
    failures = []
    answer_scope_rereviewed = False
    for attempt in range(max_revisions + 1):
        request = {
            "current_main_visible_prompt": prompt,
            "public_evidence_from_previously_completed_subtasks":
                public_evidence,
            "reference_action_for_structure_only": template,
            "previous_prose_feedback": failures[-2:],
        }
        try:
            proposed = author.complete_json(
                _COMPLETE_AUTHOR_SYSTEM,
                json.dumps(request, ensure_ascii=False),
            )
        except Exception as exc:
            failures.append({"stage": "completion_author",
                             "reason": str(exc)[:200]})
            continue
        if (not isinstance(proposed, dict)
                or proposed.get("action", "complete") != "complete"
                or not isinstance(proposed.get("reasoning"), str)):
            failures.append({"stage": "completion_shape"})
            continue
        authored = proposed["reasoning"].strip()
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
            review = critic.complete_json(
                _COMPLETE_CRITIC_SYSTEM,
                json.dumps(review_payload, ensure_ascii=False),
            )
        except Exception as exc:
            failures.append({"stage": "completion_critic_backend",
                             "reason": str(exc)[:200]})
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
        "attempts": max_revisions + 1, "failures": failures,
        "reviewed": False,
        "completion_answer_scope_rereviewed": answer_scope_rereviewed,
    }


def author_delegate_action(
    *, assignments: list[dict], prompt: str, author=None, critic=None,
    max_revisions: int = 2,
    author_system: str | None = None,
    critic_system: str | None = None,
    freeze_assignment_prose: bool = False,
    trusted_reasoning_only: bool = False,
    naturalize_assignment_prose: bool = False,
    round_evidence_contract: dict | None = None,
    reasoning_goals: list[dict] | None = None,
    reasoning_guard=None,
    decision_contract: dict | None = None,
    critic_conflict_objection=None,
    validation_prompt: str | None = None,
    recover_compiled_prose: bool = False,
    compiled_prose_review: bool = False,
) -> tuple[dict | None, dict]:
    # Reserve the final existing attempt for a fresh, contract-preserving
    # rewrite if naturalization fails. Both reasoning and compiled prose
    # must pass independent review. No template-positive or extra budget.
    if (recover_compiled_prose and author is not None and max_revisions > 0
            and freeze_assignment_prose and trusted_reasoning_only
            and naturalize_assignment_prose
            and all(item.get("semantic_contract") for item in assignments)):
        common = dict(assignments=assignments, prompt=prompt, author=author,
                      critic=critic, freeze_assignment_prose=True,
                      trusted_reasoning_only=True,
                      round_evidence_contract=round_evidence_contract,
                      reasoning_goals=reasoning_goals,
                      reasoning_guard=reasoning_guard,
                      decision_contract=decision_contract,
                      critic_conflict_objection=critic_conflict_objection,
                      validation_prompt=validation_prompt)
        result, first = author_delegate_action(
            **common, max_revisions=max_revisions - 1,
            author_system=author_system, critic_system=critic_system,
            naturalize_assignment_prose=True)
        if result is not None:
            return result, {**first, "prose_generation_mode": "naturalized_reviewed"}
        result, last = author_delegate_action(
            **common, max_revisions=0, naturalize_assignment_prose=False,
            compiled_prose_review=True,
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
        last["naturalization_failure_count"] = len(first.get("failures", []))
        return result, last
    # Separate runtime-specific prose instructions from the shared O1
    # deterministic structure/Guard. Existing Base callers are unchanged.
    author_system = author_system or _AUTHOR_SYSTEM
    critic_system = critic_system or _CRITIC_SYSTEM
    # Trusted Main can author/review against a compact evidence-only prompt while
    # validating identifier reuse against the original exact O1 prompt.
    validation_prompt = prompt if validation_prompt is None else validation_prompt
    def review_json(system, payload):
        call = lambda: complete_prose_review(critic, system, payload, structured=
            (naturalize_assignment_prose or compiled_prose_review)
            and all(a.get("semantic_contract") for a in assignments))
        return complete_main_request(call) if (naturalize_assignment_prose or compiled_prose_review) else call()

    def review_passes(review):
        if (naturalize_assignment_prose and all(a.get("semantic_contract") for a in assignments)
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
        if freeze_assignment_prose and trusted_reasoning_only:
            # Trusted Main Author sees public Main history and pending work,
            # never the private reference action or Critic dialogue.
            request = {
                "question_and_subagent_history": prompt,
                "pending_investigations": [
                    ({
                        "reference_instruction": item["target_instruction"],
                        **({"semantic_contract": item["semantic_contract"]}
                           if item.get("semantic_contract") else {}),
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
                    } if naturalize_assignment_prose else {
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
                    if naturalize_assignment_prose else
                    {"reasoning": "grounded explanation of next investigations"}
                ),
                **({
                    "round_evidence_contract":
                        round_evidence_contract["public"],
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
                       if naturalize_assignment_prose else
                       "Return only the reasoning field.")
                ),
            }
            if failures:
                if naturalize_assignment_prose:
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
                        failures, assignments, visible_prompt=prompt,
                    ) if naturalize_assignment_prose else [])
                ))
                if naturalize_assignment_prose:
                    request["repair_guidance"].extend(
                        hint for failed in failures[-2:]
                        for hint in failed.get("validated_repair_guidance", []))
        if freeze_assignment_prose and not trusted_reasoning_only:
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
            call = lambda: author.complete_json(
                author_system, json.dumps(request, ensure_ascii=False))
            candidate = complete_main_request(call) if naturalize_assignment_prose else call()
        except Exception as exc:
            failures.append({"stage": "author", "reason": str(exc)[:200]})
            continue
        previous_draft = deepcopy(candidate)
        if compiled_prose_review:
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
        # V10.4 only: reasoning-only JSON has no action choice to fix;
        # an explicitly authored complete action is still rejected below.
        authored_reasoning = (
            candidate.get("reasoning") if isinstance(candidate, dict) else None
        )
        if (decision_contract is not None and isinstance(candidate, dict)
                and "action" not in candidate):
            candidate = {**candidate, "action": "delegate_task"}
        if (freeze_assignment_prose and trusted_reasoning_only
                and naturalize_assignment_prose):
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
        if (freeze_assignment_prose and not naturalize_assignment_prose
                and isinstance(candidate, dict) and (
                candidate.get("action", "delegate_task") == "delegate_task"
        )):
            candidate = {
                "action": "delegate_task",
                "reasoning": candidate.get("reasoning"),
                "params": deepcopy(template["params"]),
            }
        # Default Trusted Main and legacy callers remain free to author the
        # task prose, subject to the original O1 Guard and critic.
        elif (not naturalize_assignment_prose
              and isinstance(candidate, dict)
              and candidate.get("action") == "delegate_task"):
            parameters = candidate.get("params")
            generated = (parameters.get("tasks")
                         if isinstance(parameters, dict) else None)
            if (isinstance(generated, list)
                    and len(generated) == len(assignments)
                    and all(isinstance(task, dict) for task in generated)):
                compiled_tasks = []
                for task, expected in zip(generated, assignments):
                    instruction = task.get("task_instruction")
                    context = task.get("context")
                    # The source scope and previously delivered results are
                    # facts known to Main. Preserve them programmatically;
                    # a prose author must not accidentally erase handoffs.
                    if isinstance(instruction, str) and expected["source_ids"]:
                        missing = [
                            sid for sid in expected["source_ids"]
                            if sid not in instruction + " " + str(context)
                        ]
                        if missing:
                            instruction = (instruction.rstrip()
                                + " Examine source(s): " + ", ".join(missing) + ".")
                    if isinstance(context, str) and expected["needs_upstream"]:
                        upstream = expected["context"]
                        if "Previously returned result:" not in context:
                            context = upstream + " " + context
                    compiled_tasks.append({
                        "task_instruction": instruction,
                        "context": context,
                        "model": expected["model"],
                        "tools": list(expected["tools"]),
                    })
                candidate = {
                    "action": "delegate_task",
                    "reasoning": candidate.get("reasoning"),
                    "params": {"tasks": compiled_tasks},
                }
        errors = action_issues(candidate, assignments, prompt=validation_prompt)
        if errors:
            failures.append({"stage": "guard", "errors": errors})
            continue
        if freeze_assignment_prose and reasoning_guard is not None:
            semantic_errors = reasoning_guard(candidate["reasoning"])
            if semantic_errors:
                failures.append({
                    "stage": "evidence_reasoning_guard",
                    "candidate": deepcopy(candidate),
                    "errors": semantic_errors,
                })
                continue
        try:
            if freeze_assignment_prose:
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
 if naturalize_assignment_prose else
 "only unsupported claims in authored reasoning.")
                        ),
                    } if freeze_assignment_prose
                    and trusted_reasoning_only else {}),
                    **({
                        "current_round_evidence_contract":
                            round_evidence_contract["public"],
                    } if trusted_reasoning_only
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
                    } if (naturalize_assignment_prose or compiled_prose_review) else {}),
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
                           if (naturalize_assignment_prose or compiled_prose_review) else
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
            else:
                review_payload = {
                    "current_main_visible_prompt": prompt,
                    "assignment_prose_goals_in_required_order": [{
                        "target_instruction": item["target_instruction"],
                        "expected_context": item["context"],
                        "needs_upstream": item["needs_upstream"],
                        "output_fields": item["output_fields"],
                    } for item in assignments],
                    "candidate_prose_only": {
                        "reasoning": candidate["reasoning"],
                        "tasks": [{
                            "task_instruction": task["task_instruction"],
                            "context": task["context"],
                        } for task in candidate["params"]["tasks"]],
                    },
                    "fixed_tool_and_model_fields_checked_by_code": True,
                }
            critic_calls += 1
            review = review_json(
                critic_system, json.dumps(review_payload, ensure_ascii=False)
            )
        except Exception as exc:
            failures.append({
                "stage": "critic_backend", "reason": str(exc)[:200],
                "candidate": deepcopy(candidate),
                "diagnostic": getattr(exc, "diagnostic", {}),
            })
            continue
        # Reviewers can miscompute even a trivial set overlap. If a
        # rejection disputes a publicly witnessed intersection, request
        # another INDEPENDENT judgment against the SAME public evidence.
        # Never auto-pass or erase a genuine unsupported Author claim.
        if (freeze_assignment_prose and trusted_reasoning_only
                and round_evidence_contract is not None
                and not review_passes(review)
                and (round_evidence_contract["public"].get(
                    "observed_identifier_set_relations"
                ) or (naturalize_assignment_prose and any(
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
        if (freeze_assignment_prose and (naturalize_assignment_prose or compiled_prose_review)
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
        if freeze_assignment_prose and reasoning_goals and (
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
        if not freeze_assignment_prose and _review_only_frozen_tool_objection(review):
            try:
                critic_calls += 1
                review = review_json(
                    critic_system + "\nSECOND REVIEW: ignore all frozen tool "
                    "routing, judge only grounded Task prose.\n",
                    json.dumps(
                        _tool_neutral_review_payload(
                            prompt, assignments, candidate,
                        ), ensure_ascii=False,
                    ),
                )
            except Exception as exc:
                failures.append({
                    "stage": "critic_scope_rereview_backend",
                    "reason": str(exc)[:200],
                })
                continue
        if review_passes(review):
            return deepcopy(candidate), {
                "status": "accepted",
                "mode": ("llm_reviewed_contract_frozen"
                         if freeze_assignment_prose else "llm_reviewed"),
                "assignment_contract_frozen": freeze_assignment_prose,
                "authored_fields": (
                    ["reasoning"] if freeze_assignment_prose
                    and not naturalize_assignment_prose else
                    ["reasoning", "task_instruction", "context"]
                ),
                "naturalized_task_prose": naturalize_assignment_prose and all(
                    task["task_instruction"].strip() != item["target_instruction"].strip()
                    for task, item in zip(candidate["params"]["tasks"], assignments)),
                "style_warnings": [f"task_{i}_reference_copy" for i, (task, item) in enumerate(
                    zip(candidate["params"]["tasks"], assignments))
                    if task["task_instruction"].strip() == item["target_instruction"].strip()],
                "attempts": revision + 1, "review": review,
                "reviewed": True, "failures": failures,
                "critic_calls": critic_calls,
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
                } if trusted_reasoning_only else {}),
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
                         if naturalize_assignment_prose else []})
    return None, {
        "status": "failed",
        "mode": ("llm_reviewed_contract_frozen"
                 if freeze_assignment_prose else "llm_reviewed"),
        "attempts": max_revisions + 1, "failures": failures,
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
