"""One action-independent decision context for generation, reward and replay."""
from copy import deepcopy
import json
from dataclasses import dataclass
from .policy import POLICY, SEMANTICS_VERSION
from .support import ancestor_tasks, required_process_tasks

@dataclass
class DecisionContext:
    scheduling: dict
    completion: dict | None
    repairs: list
    ready: list
    blocked: list
    issues: list
    conflicts: list
    diagnostics: dict
    obligations: list
    def as_dict(self):
        return deepcopy({'schema': SEMANTICS_VERSION, 'capability_policy': POLICY.as_dict(),
                         'completion': self.completion, 'repairs': self.repairs,
                         'ready': self.ready, 'blocked': self.blocked,
                         'obligations': self.obligations, 'issues': self.issues,
                         'conflicts': self.conflicts, 'diagnostics': self.diagnostics})

def analyze_decision(state, *, max_retries=1, diagnostics=None):
    """Compute obligations; never execute a new task or choose a teacher."""
    from .support import assess_completion
    process_tasks = required_process_tasks(state.scene)
    if process_tasks is None:
        raise ValueError("unsupported_process_obligation")
    scheduling = state.scheduling_state()
    details = diagnostics if diagnostics is not None else {}
    completion = assess_completion(state, scheduling, diagnostics=details)
    details["evidence_effect"] = evidence_effect(state, completion, details)
    if completion is not None:
        return DecisionContext(scheduling, completion, [], [], [], state.observable_issues(),
                               state.active_public_conflicts(), details, [])
    tid = state.scene['macro_graph']['terminal_task_id']
    relevant = ancestor_tasks(state.tasks, tid) | {tid}
    for owner in process_tasks:
        relevant |= ancestor_tasks(state.tasks, owner) | {owner}
    repairs = [t for t in scheduling['repair'] if t in relevant and state.ready(t)
               and len(state.attempts[t]) <= max_retries]
    ready = [t for t in scheduling['ready'] if t in relevant and t not in repairs]
    blocked = [t for t in scheduling['blocked'] if t in relevant]
    issues, conflicts = state.observable_issues(), state.active_public_conflicts()
    obligations = [{'id': t + '::' + f, 'task_id': t, 'field': f,
                    'state': 'repair' if t in repairs else 'blocked' if t in blocked else 'ready'}
                   for t in sorted(set(repairs + ready + blocked))
                   for f in state.tasks[t]['outputs']['typed_relation']]
    return DecisionContext(scheduling, None, repairs, ready, blocked,
                           issues, conflicts, details, obligations)

def canonical_dispatch_issue(context, wave):
    """A frozen clean teacher may propose only distinct, currently ready work.

    A legal frontier is not a requirement to use every available task.
    Never let a reference schedule override completion or request a repair
    in a clean trajectory. Generation and reward replay share this guard.
    """
    if context.completion is not None:
        return "goal_already_satisfied"
    # max_retries=0 removes exhausted repairs from the actionable frontier,
    # not from the observed evidence state. A clean teacher cannot ignore them.
    if context.repairs or context.scheduling.get("repair"):
        return "clean_repair_required"
    if not wave or len(wave) != len(set(wave)):
        return "invalid_reference_wave"
    if not set(wave) <= set(context.ready):
        return "reference_wave_not_ready"
    return None


def capture_context(state, context, *, round_number, max_parallel_tasks,
                    catalog, model_alias):
    from environment.evidence_intervention.rewards.decision_reward_state import capture_decision_state
    snapshot = capture_decision_state(
        state, round_number=round_number, repairs=context.repairs, ready=context.ready,
        blocked=context.blocked, max_parallel_tasks=max_parallel_tasks, catalog=catalog,
        model_alias=model_alias, event_pending=False, can_complete=context.completion is not None,
        goal_assessment=context.completion)
    snapshot['decision_context'] = context.as_dict()
    snapshot['decision_semantics_version'] = SEMANTICS_VERSION
    # Reward snapshots cross an actual JSON persistence boundary. Internal
    # conflict keys may be tuples (including nested tuples); publish their
    # JSON-native representation now, before any strict replay comparison.
    # Preserve array order and all values; never sort or discard evidence.
    return json.loads(json.dumps(snapshot, ensure_ascii=False, allow_nan=False))


def evidence_effect(state, completion, diagnostics):
    if completion is not None:
        return {'outcome': 'invariant' if state.observable_issues() else 'supported',
                'reason': completion['basis'], 'mechanisms': completion.get('impact_mechanisms', [])}
    counterfactual = diagnostics.get('counterfactual_assessment')
    if counterfactual:
        return {'outcome': counterfactual['outcome'], 'reason': counterfactual['reason'],
                'mechanisms': counterfactual.get('mechanisms', [])}
    reason = diagnostics.get('goal_support_status', 'unclassified_evidence_state')
    issues = state.observable_issues()
    kinds = {i.get('kind') for i in issues}
    category = ('required_delivery_unmet' if reason in {'unmet_process_obligation', 'unsupported_process_obligation', 'specialist_delivery_required'} else
                'missing_delivery' if 'missing_delivery' in kinds else
                'incomplete_delivery' if kinds & {'partial_delivery', 'done_but_incomplete'} else
                'budget_exceeded' if 'budget' in reason else
                'unresolved_relationship' if state.active_public_conflicts() else
                'public_input_unparsed' if 'parse' in reason else
                'unsupported_program' if reason in {'unsupported_terminal_chain', 'requires_source', 'unsupported_public_support_trace'} else
                'outside_current_proof_scope')
    return {'outcome': 'not_certified', 'reason': category, 'replay_reason': reason}
