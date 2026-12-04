"""Prompt contracts for trusted Main action and prose review."""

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


_COMPLETE_AUTHOR_SYSTEM = """Write one concise, naturally phrased
Orchestra-o1 Main-Agent COMPLETE rationale. The final answer is already
teacher-verified and must NOT be changed. Only use earlier public Sub-Agent
Finish Results; never mention private Oracle, revision feedback, a Critic,
or future observations. Explain why those results are sufficient to answer.
Return JSON: {"reasoning": "one or two evidence-grounded sentences"}.
"""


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


