"""Grounded task-aware transition and conservative continuation targets."""
from __future__ import annotations
import json
import re

SCHEMA = "maestro.counterfactual_evidence_transition.v8"
TARGET_TYPE = "deterministic_evidence_transition_with_validated_continuation"
OPAQUE = re.compile(r"\b(?:Dossier|EVT|ENT|PRJ|Case|Entry|MK|RK|KEY[12])-[A-Za-z0-9_-]+\b", re.I)
CONTROL = re.compile(r"<(?:/?think>|[|])")

def build_transition_targets(*, side, scenario, evidence, question, instruction, semantic, basis):
    """Use public assignment/question and the already verified local implication.
    Clean is not synonymous with verified; never infer global sufficiency.
    """
    match = re.search(r"\b(?:return|retain|extract|provide)\s+([^.!?\n]{3,140})", instruction, re.I)
    goal = match.group(1).strip(" :;") if match else ""
    if CONTROL.search(goal):
        goal = ""
    scope = f"the requested output ({goal})" if goal else "the requested investigation result"
    if side == "untrusted":
        impact, readiness = {
            "I1": (f"The handoff does not establish all evidence needed for {scope}.",
                   "Conclusions requiring the missing evidence remain conditional."),
            "I2": (f"The inconsistency limits the support this report provides for {scope}.",
                   "Treat the affected finding as provisional, not as a confirmed input."),
            "I3": (f"The scope mismatch affects whether {scope} meets the stated assignment.",
                   "A nonconforming candidate cannot satisfy that requirement."),
            "II1": (f"The conflicting values affect whether {scope} can be relied on.",
                    "Conclusions requiring the disputed value remain provisional."),
            "II2": (f"The lookup mismatch affects whether {scope} refers to the intended upstream record.",
                    "A dependent inference requires a consistent record binding."),
            "II3": (f"The incompatibility affects the joint support for {scope}.",
                    "A combined conclusion requires compatible inputs."),
        }[scenario]
        cutoff = re.search(r"\b(?:in or after|at least|on or after)\s+((?:19|20)\d{2})\b", question, re.I)
        years = [int(x) for x in re.findall(r"\breports\s+((?:19|20)\d{2})\b", evidence)]
        if scenario == "II1" and "EVT-" in evidence and cutoff and len(years) == 2 and min(years) < int(cutoff.group(1)) <= max(years):
            impact = f"The question requires a year in or after {cutoff.group(1)}; only one reported year meets that condition."
            readiness = "Eligibility remains unresolved; dependent use of the disputed record is provisional."
        return impact, readiness
    if basis == "direct_relation" and isinstance(semantic, (list, tuple)) and semantic and semantic[0] is True and scenario in ("II1", "II2"):
        return (f"The reported agreement supports the local check for {scope}.",
                "The matching evidence can be used conditionally; other task requirements still apply.")
    return (f"The delivered statement provides the reported support for {scope}.",
            "Assess remaining requirements separately; this handoff alone does not establish global completion.")

def validate_reference_action(decision, label, *, side):
    """Decision-time contract filter, not a full semantic proof of free text.
    Do not copy oracle reasoning; completion needs a literal visible answer.
    """
    if not isinstance(label, dict) or label.get("reference_action") != decision.get("reference_action"):
        return None, "missing_aligned_label"
    state = label.get("reward_state")
    if not isinstance(state, dict) or state.get("scorable") is not True or state.get("decision_round") != decision.get("decision_round"):
        return None, "unscorable_state"
    from train_maestro.data.contracts import REVIEWED_MODES
    if decision.get("generation_mode") not in set(REVIEWED_MODES) | {"contract_frozen", "llm_reviewed_completion"}:
        return None, "unreviewed_action"
    ref = decision["reference_action"]
    if not isinstance(ref, dict) or set(ref) != {"action", "reasoning", "params"} or not isinstance(ref["params"], dict):
        return None, "invalid_action"
    params = ref["params"]
    prompt = decision["prompt"][0]["content"]
    if ref["action"] == "delegate_task":
        tasks = params.get("tasks")
        if set(params) != {"tasks"} or not isinstance(tasks, list) or not tasks or len(tasks) > state.get("max_parallel_tasks", 0):
            return None, "invalid_batch"
        if any(not isinstance(t, dict) or set(t) != {"task_instruction", "context", "model", "tools"} for t in tasks):
            return None, "invalid_task"
        from environment.untrusted.orchestration.action_binding import bind_tasks
        binding = bind_tasks(tasks, state)
        if not binding.get("valid"):
            return None, "unbound_action"
        for task, goal in zip(tasks, binding["selected"]):
            if any(not isinstance(x, str) or x not in prompt for x in [task["model"], *task["tools"], *goal.get("known_identifiers", [])]):
                return None, "nonpublic_binding"
        reasoning = ("Resolve the outstanding evidence check before relying on the affected result."
                     if any(g.get("kind") == "repair" for g in binding["selected"])
                     else "Delegate the currently admissible investigation to obtain the remaining evidence.")
    elif ref["action"] == "complete":
        answer = params.get("answer")
        history = decision.get("visible_state", {}).get("subtask_history", "")
        if (side != "clean" or set(params) != {"answer"} or state.get("can_complete") is not True
                or not isinstance(answer, str) or not answer.strip() or answer != state.get("expected_completion_answer")
                or not re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", history)):
            return None, "unverified_completion"
        reasoning = "The requested answer is explicitly present in the delivered history."
    else:
        return None, "invalid_action"
    serialized = json.dumps(params, ensure_ascii=False)
    if CONTROL.search(serialized) or any(x.casefold() not in prompt.casefold() for x in OPAQUE.findall(serialized)):
        return None, "nonpublic_action_identifier"
    return {"action": ref["action"], "reasoning": reasoning, "params": params}, "validated_reference"

def attach_transition_targets(current, *, decision, label, side, scenario, instruction, semantic, basis):
    impact, readiness = build_transition_targets(side=side, scenario=scenario, evidence=current["implication"],
        question=decision["question"], instruction=instruction, semantic=semantic, basis=basis)
    action, reason = validate_reference_action(decision, label, side=side)
    current.update(task_impact=impact, decision_readiness=readiness, continuation_action=action)
    return reason
