"""One capability contract, separate from answer derivability and task status."""
from dataclasses import asdict, dataclass
SEMANTICS_VERSION = 'maestro.evidence_semantics.v2'
PUBLIC_OPERATORS = frozenset({'join', 'project', 'unique', 'filter_eq',
                             'filter_gte', 'group_count', 'goal_compute', 'goal_format'})
@dataclass(frozen=True)
class MainCapabilityPolicy:
    version: str = 'bounded_public_ir.v2'
    allow_local_derivation: bool = True
    max_hypotheses: int = 16
    max_operators: int = 32
    max_input_rows: int = 512
    max_intermediate_rows: int = 4096
    def __post_init__(self):
        if type(self.allow_local_derivation) is not bool or any(
                type(v) is not int or v < 1 for v in
                (self.max_hypotheses, self.max_operators, self.max_input_rows, self.max_intermediate_rows)):
            raise ValueError('invalid_main_capability_policy')
    def as_dict(self):
        return asdict(self)
POLICY = MainCapabilityPolicy()


def has_current_canonical_semantics(scene, episode):
    """Admit only a current typed goal and explicitly current canonical provenance."""
    goal = scene.get("problem_spec", {}).get("macro_plan", {}).get("goal_spec")
    return (isinstance(goal, dict) and bool(goal)
            and isinstance(episode, dict)
            and episode.get("public_goal_resolution") is True
            and episode.get("evidence_semantics_version") == SEMANTICS_VERSION)


def required_delivery_owners(plan, task_ids):
    """Resolve a frozen process contract, independent of answer computation.

    Missing obligations mean no additional delivery requirement. Invalid
    entries, unknown owners and duplicated obligations fail closed.
    """
    obligations = plan.get("process_obligations", [])
    if not isinstance(obligations, list):
        return None
    allowed = set(task_ids)
    required = set()
    for item in obligations:
        if (not isinstance(item, dict) or set(item) != {"kind", "task_id"}
                or item["kind"] != "required_delivery"
                or not isinstance(item["task_id"], str)
                or item["task_id"] not in allowed or item["task_id"] in required):
            return None
        required.add(item["task_id"])
    return required
