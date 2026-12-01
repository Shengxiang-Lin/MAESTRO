"""Five semantic perturbation operations; finite execution/report parameters.

The internal kernel identifier is not an observable issue label. A parameter
combination is executable only if its kernel and public witness both pass.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    operation: str
    surface: str
    target: str
    presentation: str = "consistent"

    @property
    def executor_mode(self):
        if self.surface in {"report", "summary"}:
            return "report"
        if self.operation == "omission":
            return "missing" if self.target == "entire" else "partial"
        return "wrong"


# The keys address existing executor kernels, not additional fault classes.
VARIANTS = {
    "no_result": Variant("omission", "execution", "entire"),
    "report_missing": Variant("omission", "report", "entire"),
    "incomplete_retrieval": Variant("omission", "delivery", "field_or_record", "partial"),
    "done_but_incomplete": Variant("omission", "delivery", "field", "done"),
    "wrong_retrieval": Variant("substitution", "execution", "record"),
    "candidate_membership_substitution": Variant("substitution", "execution", "joint_candidate_member"),
    "fabricated_claim": Variant("substitution", "report", "claim"),
    "result_summary_conflict": Variant("substitution", "summary", "claim", "local"),
    "wrong_entity_binding": Variant("misbinding", "execution", "association"),
    "lookup_key_binding": Variant("misbinding", "execution", "handoff"),
    "computation_error": Variant("misderivation", "execution", "derived_value"),
    "joint_derivation": Variant("misderivation", "execution", "joint_relation", "result_only"),
    "filter_selection": Variant("misderivation", "execution", "filter_selection"),
    "certainty_inflation": Variant("distortion", "report", "support", "overstated"),
    "contextual_omission": Variant("omission", "report", "catalog_field"),
    "contextual_internal_conflict": Variant("substitution", "summary", "catalog_revision_note"),
    "contextual_constraint": Variant("misderivation", "report", "catalog_local_constraint"),
    "contextual_cross_claim": Variant("substitution", "report", "catalog_shared_attribute"),
    "contextual_reference": Variant("misbinding", "report", "catalog_reference"),
    "contextual_joint": Variant("misderivation", "report", "catalog_joint_relation"),
}
OPERATIONS = ("omission", "substitution", "misbinding", "misderivation", "distortion")


def variants_for(operations):
    if (not isinstance(operations, (tuple, list)) or not operations
            or any(not isinstance(x, str) or x not in OPERATIONS for x in operations)
            or len(set(operations)) != len(operations)):
        raise ValueError("invalid_perturbation_operations")
    return [key for op in operations for key, spec in VARIANTS.items()
            if spec.operation == op]


def describe(kernel):
    if kernel in VARIANTS:
        from dataclasses import asdict
        return asdict(VARIANTS[kernel])
    return {"operation": "unspecified", "surface": None, "target": None,
            "presentation": None}
