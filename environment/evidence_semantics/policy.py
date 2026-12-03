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
