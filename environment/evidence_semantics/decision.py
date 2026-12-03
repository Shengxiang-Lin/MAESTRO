"""One action-independent decision context for generation, reward and replay."""
from copy import deepcopy
from dataclasses import dataclass
from .policy import POLICY, SEMANTICS_VERSION
from .support import ancestor_tasks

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
    from environment.evidence_intervention.inspection.goal_assessment import assess_completion
    scheduling = state.scheduling_state()
    details = diagnostics if diagnostics is not None else {}
    completion = assess_completion(state, scheduling, diagnostics=details)
    if completion is not None:
        return DecisionContext(scheduling, completion, [], [], [], state.observable_issues(),
                               state.active_public_conflicts(), details, [])
    tid = state.scene['macro_graph']['terminal_task_id']
    relevant = ancestor_tasks(state.tasks, tid) | {tid}
    for process in state.scene.get('problem_spec', {}).get('macro_plan', {}).get('process_obligations', []):
        owner = process.get('task_id')
        if owner in state.tasks:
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
    return DecisionContext(scheduling, completion, [] if completion else repairs,
                           [] if completion else ready, [] if completion else blocked,
                           issues, conflicts, details, [] if completion else obligations)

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
    return snapshot
