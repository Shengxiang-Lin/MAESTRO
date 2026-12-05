"""One capability contract, separate from answer derivability and task status."""
from dataclasses import asdict, dataclass
SEMANTICS_VERSION = 'maestro.evidence_semantics.v2'
CANONICAL_EPISODE_FORMAT = 'maestro.canonical_episode.v1'
PUBLIC_OPERATORS = frozenset({'join', 'project', 'unique', 'filter_eq',
                             'filter_gte', 'group_count', 'goal_compute', 'goal_format'})
@dataclass(frozen=True)
class MainCapabilityPolicy:
    version: str = 'specialist_execution_boundary.v1'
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


def specialist_tools(task):
    """Frozen Macro/Oracle tool contract, not a guess from generated prose.

    The compiler assigns source acquisition tools and nontrivial computation
    tools through the same required_tools field. Tool-free comparison,
    projection and formatting may still be resolved by Main.
    """
    return tuple(task.get("required_tools", ()))


def terminal_specialist_tools(scene):
    graph = scene["macro_graph"]
    terminal = next(task for task in graph["tasks"]
                    if task["task_id"] == graph["terminal_task_id"])
    return specialist_tools(terminal)


def permits_local_completion(scene, *, policy=POLICY):
    """Verifier derivability is independent of Main's execution capability."""
    return policy.allow_local_derivation and not terminal_specialist_tools(scene)



def has_current_canonical_semantics(scene, episode):
    """Admit only a current typed goal and explicitly current canonical provenance."""
    goal = scene.get("problem_spec", {}).get("macro_plan", {}).get("goal_spec")
    return (isinstance(goal, dict) and bool(goal)
            and isinstance(episode, dict)
            and episode.get("format") == CANONICAL_EPISODE_FORMAT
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
