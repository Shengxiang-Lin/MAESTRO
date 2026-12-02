"""Evidence acquisition planner: typed source capabilities and Macro handoffs.

Builds a single entity-resolution chain with genuine keyed, event, or
corroborated evidence. The output-first Goal planner extends this substrate.
"""
from __future__ import annotations

import copy
import random

from environment.schema import digest

EVIDENCE_SCHEMA = "maestro.evidence_plan.v1"
BLIND_EVENTS = "eligibility_blind_event_names_v1"
DIVERSE_EVENT_ELIGIBILITY = "diverse_event_eligibility"
EVENT_YEAR_THRESHOLDS = (2021, 2022, 2023, 2024, 2025)


def valid_event_condition(condition):
    """The existing typed predicate contract, shared across generation and inspection."""
    if not isinstance(condition, dict) or set(condition) != {"field", "op", "value"}:
        return False
    value = condition["value"]
    return ((condition["field"] == "event_status" and condition["op"] == "filter_eq"
             and value == "completed")
            or (condition["field"] == "event_year" and condition["op"] == "filter_gte"
                and type(value) is int and value in EVENT_YEAR_THRESHOLDS))


def event_condition(field, *, seed, ordinal, policy):
    if field is None:
        return None
    if field == "event_status":
        return {"field": field, "op": "filter_eq", "value": "completed"}
    if field != "event_year":
        raise ValueError("unsupported_event_condition_field")
    # Separate draw: leave source feasibility, mode, topology and old replay RNG unchanged.
    threshold = (random.Random(int(digest(seed, ordinal, "event-threshold")[:15], 16))
                 .choice(EVENT_YEAR_THRESHOLDS)
                 if policy == DIVERSE_EVENT_ELIGIBILITY else 2025)
    return {"field": field, "op": "filter_gte", "value": threshold}
JOINT_CANDIDATES = "joint_candidates"
JOINT_CANDIDATES_RULE = (
    "The six identifying observations above form three successive pairs. "
    "Each pair can be checked independently against the complete dossier archive. "
    "Exactly one dossier satisfies all three pairs. "
    "For each pair, return every matching dossier identifier before combining the results."
)

def extra_clue_exclusions(shadow_slots, n_clues, *, seed, ordinal):
    """Vary ordinary distractor membership without losing any necessary clue.

    The dedicated one-clue shadows remain unchanged. Of the additional
    distractors, one misses every clue (a legal empty-intersection substitute),
    while the others miss different multi-clue subsets. No new task,
    fact type or operator is required.
    """
    extras = sorted(case for case, slot in shadow_slots.items() if slot is None)
    if not extras or n_clues < 3:
        raise ValueError("joint_constraint_extra_candidates_missing")
    rng = random.Random(int(digest(seed, ordinal, "extra-clue-membership")[:15], 16))
    rng.shuffle(extras)
    excluded = {extras[0]: list(range(n_clues))}
    for case in extras[1:]:
        # Prefer 2–4 failed clues so nonmatching dossiers can still appear
        # in one or two complete queries, rather than always failing all.
        excluded[case] = sorted(rng.sample(range(n_clues), rng.randint(2, min(4, n_clues - 1))))
    return excluded


def clue_matches(binding, case, slot):
    """Frozen clue membership; old Worlds use the original shadow rule."""
    if case == binding["target_case"]:
        return True
    shadow = binding["case_shadow_slots"].get(case)
    if shadow is not None:
        return shadow != slot
    extras = binding.get("extra_clue_exclusions")
    return extras is not None and slot not in extras[case]


# Explicit producer capabilities. A producer must satisfy the whole
# requested evidence contract using sources that actually exist.
SUBJECT_PRODUCERS = {
    "project_reference": {
        "requires": {"project_id": "str"},
        "provides": {"entity_0": "str"},
        "satisfies": (),
        "sources": ("project_ref",), "cost": 1,
    },
    # Alternative producer for the same unqualified subject obligation.
    # The canonical Macro is unchanged; runtime selects one producer.
    "independent_subject_registry": {
        "requires": {"project_id": "str"},
        "provides": {"entity_0": "str"},
        "satisfies": (),
        "sources": ("subject_registry",), "cost": 1,
        "alternative_only": True,
    },
    "qualified_event_reference": {
        "requires": {"project_id": "str"},
        "provides": {"entity_0": "str"},
        "satisfies": ("event_eligibility",),
        "sources": ("event_ledger", "event_ref"), "cost": 2,
    },
    "corroborated_reference": {
        "requires": {"project_id": "str"},
        "provides": {"entity_0": "str"},
        "satisfies": ("event_eligibility", "independent_corroboration"),
        "sources": ("event_ledger", "link_a", "link_b", "real_fork"),
        "cost": 5,
    },
}


def equivalent_subject_producers(producer):
    """Find independent source capabilities with the SAME typed obligations.

    A stronger corroboration requirement is not interchangeable with a
    single-source producer. Source disjointness is necessary, not a proof of
    independence; the World audit also checks separate observations/origins.
    """
    selected = SUBJECT_PRODUCERS[producer]
    return [name for name, candidate in SUBJECT_PRODUCERS.items()
            if name != producer and candidate["requires"] == selected["requires"]
            and candidate["provides"] == selected["provides"]
            and set(candidate["satisfies"]) == set(selected["satisfies"])
            and not set(candidate["sources"]) & set(selected["sources"])]


def _plan_information_needs(*, seed: int, ordinal: int,
                            goal_keys: tuple[str, ...],
                            difficulty: str | None, relation_profile: str = "mixed_access",
                            evidence_sampling_policy: str = BLIND_EVENTS) -> dict:
    """Plan goal obligations and source affordances *before* Macro edges.

    A route is accepted only if its typed producer satisfies the requested
    obligations and all supporting sources are available. The planner never
    invents a status condition merely to add Macro steps.
    """
    rng = random.Random(int(digest(
        seed, ordinal, goal_keys, EVIDENCE_SCHEMA, "source-inventory"
    )[:15], 16))
    probabilities = {
        "project_ref": .78, "event_ledger": .94, "event_ref": .78,
        "link_a": .94, "link_b": .94, "real_fork": .94,
    }
    for attempt in range(40):
        field = rng.choices(
            [None, "event_status", "event_year"], weights=[38, 31, 31],
        )[0]
        independently_verify = bool(field and rng.random() < .42)
        if difficulty is not None and relation_profile == JOINT_CANDIDATES and independently_verify:
            continue
        obligations = (
            ["event_eligibility"] if field else []
        ) + (["independent_corroboration"] if independently_verify else [])
        inventory = {
            sid: rng.random() < probability
            for sid, probability in probabilities.items()
        }
        feasible = [
            (capability["cost"], name)
            for name, capability in SUBJECT_PRODUCERS.items()
            if not capability.get("alternative_only")
            and set(capability["satisfies"]) == set(obligations)
            and all(inventory[sid] for sid in capability["sources"])
            and capability["requires"] == {"project_id": "str"}
            and capability["provides"] == {"entity_0": "str"}
        ]
        if not feasible:
            continue
        producer = min(feasible)[1]
        mode = {
            "project_reference": "trace",
            "qualified_event_reference": "event",
            "corroborated_reference": "verify",
        }[producer]
        # Independent from path depth and subject producer on new plans.
        # Historical plans retain their original deterministic RNG draws.
        discoveries = (rng.choice((2, 3)) if difficulty is None else
                       2 if difficulty == "medium" or mode == "verify" else 3)
        # Access modes are independent SOURCE affordances. Keyed lookup
        # requires an upstream candidate set; browse does not.
        clue_access = ["browse"] + [
            "keyed_lookup" if rng.random() < .57 else "browse"
            for _ in range(discoveries - 1)
        ]
        if relation_profile == JOINT_CANDIDATES:
            clue_access = ["browse"] * 3
        return {
            "version": EVIDENCE_SCHEMA,
            "requested": {
                "terminal_relation_keys": list(goal_keys),
                "event_eligibility": event_condition(field, seed=seed, ordinal=ordinal,
                                                     policy=evidence_sampling_policy),
                "independent_corroboration": independently_verify,
            },
            "available_sources": inventory,
            "selected_producer": producer,
            "source_access": clue_access,
            "sampling_attempts": attempt + 1,
        }
    raise ValueError("goal_has_no_feasible_source_producer")


def compose_evidence_plan(*, seed: int, ordinal: int, difficulty: str | None = None,
                          hops: int, goal_keys: tuple[str, ...],
                          relation_profile: str = "mixed_access",
                          evidence_sampling_policy: str = BLIND_EVENTS) -> dict:
    """Plan keyed discovery and source-scoped entity investigation."""
    if (evidence_sampling_policy not in {BLIND_EVENTS, DIVERSE_EVENT_ELIGIBILITY}
            or difficulty is not None and evidence_sampling_policy != BLIND_EVENTS):
        raise ValueError("unsupported_event_sampling_policy")
    if difficulty not in {None, "medium", "hard"}:
        raise ValueError("unsupported_composed_difficulty")
    if relation_profile not in {"mixed_access", JOINT_CANDIDATES}:
        raise ValueError("unsupported_evidence_relation_profile")
    if relation_profile == JOINT_CANDIDATES and difficulty not in {None, "hard"}:
        raise ValueError("joint_candidates_requires_hard")
    if not 2 <= hops <= 3 or len(goal_keys) != hops:
        raise ValueError("invalid_composed_goal_depth")
    rng = random.Random(int(digest(
        seed, ordinal, tuple(goal_keys), EVIDENCE_SCHEMA
    )[:15], 16))
    needs = _plan_information_needs(
        seed=seed, ordinal=ordinal, goal_keys=tuple(goal_keys),
        difficulty=difficulty, relation_profile=relation_profile,
        evidence_sampling_policy=evidence_sampling_policy,
    )
    producer = needs["selected_producer"]
    condition = needs["requested"]["event_eligibility"]
    mode = {
        "project_reference": "trace",
        "qualified_event_reference": "event",
        "corroborated_reference": "verify",
    }[producer]
    discoveries = len(needs["source_access"])
    tasks = []

    def add(role, op, dependencies, output, sources, need):
        prior = {row["macro_id"]: row for row in tasks}
        if any(mid not in prior for mid in dependencies):
            raise ValueError("composed_non_topological_dependency")
        mid = f"M{len(tasks) + 1}"
        tasks.append({
            "macro_id": mid, "role": role, "operation": op,
            "depends_on": list(dependencies),
            "input_contract": {
                parent: copy.deepcopy(prior[parent]["output_schema"])
                for parent in dependencies
            },
            "output_schema": dict(output),
            "source_scope": list(sources),
            "solver_template": op, "relation_need": need,
            "evidence_plan": {
                "description": need,
                "source_observation_targets": {sid: 1 for sid in sources},
            },
        })
        return mid

    def produce_candidates():
        # A branch is independently discoverable only if its sources are
        # browsable. Refinement branches require a proven upstream case_id;
        # their source permissions become keyed_lookup in _bind_sources.
        tips = []
        for i in range(discoveries):
            access = needs["source_access"][i]
            parent = rng.choice(tips) if access == "keyed_lookup" else None
            deps = [parent] if parent else []
            mid = f"M{len(tasks) + 1}"
            tips = [x for x in tips if x != parent]
            tips.append(add(
                "discovery", "match_clues", deps, {"case_id": "str"},
                [mid + "_a", mid + "_b"],
                ("Refine the upstream candidates using case-keyed records"
                 if deps else "Return the complete set of dossier identifiers matching both assigned clues"
                 if relation_profile == JOINT_CANDIDATES else "Discover candidates from complementary clues"),
            ))
        return tips

    produced = {}

    def require(port):
        if port in produced:
            return produced[port]
        if port == "project_id":
            leaves = produce_candidates()
            produced[port] = add(
                "identification", "identify_project", leaves,
                {"project_id": "str"}, ["entity_index"],
                "Resolve the uniquely identified project",
            )
        elif port == "entity_0":
            project = require("project_id")
            if producer == "project_reference":
                produced[port] = add(
                    "investigation", "reference", [project],
                    {"entity_0": "str"}, ["project_ref"],
                    "Look up the project subject",
                )
            elif producer == "qualified_event_reference":
                event = add(
                    "investigation", "qualifying_event", [project],
                    {"event_id": "str"}, ["event_ledger"],
                    "Find the project event meeting the required condition",
                )
                produced[port] = add(
                    "association", "event_reference", [event],
                    {"entity_0": "str"}, ["event_ref"],
                    "Resolve the eligible event's subject",
                )
            else:
                # Each directory provides a genuinely separate source
                # observation about the same route-to-entity association.
                # Deliver these claims in two sibling Macros; the existing
                # necessary verification combines their candidate intersection
                # with event eligibility and the independent relationship.
                # Do not coarsen the two observations into one opaque report:
                # Main must be able to compare their own cited claims.
                references = [
                    add(
                        "association", "read_reference_candidates", [project],
                        {"route_key": "str", "entity_0": "str"}, [sid],
                        "Retrieve the " + sid + " candidate route mappings "
                        "for the identified project",
                    )
                    for sid in ("link_a", "link_b")
                ]
                produced[port] = add(
                    "verification", "verify_real_fork",
                    [project, *references], {"entity_0": "str"},
                    ["event_ledger", "real_fork"],
                    "Intersect independently sourced route mappings and "
                    "verify the candidate against event eligibility and "
                    "an independent relationship source",
                )
        else:
            raise ValueError("unsupported_information_need:" + port)
        return produced[port]

    previous = require("entity_0")
    # Partition the semantic relation path at real keyed information-handoff
    # boundaries; do not split a verification route beyond the Macro budget.
    if mode == "verify" and difficulty is not None:
        groups = [list(range(1, hops + 1))]
    else:
        groups, position = [], 1
        budget = 9 - len(tasks)
        while position <= hops:
            remaining = hops - position + 1
            # Reserve room for later hops. Every produced boundary yields an
            # actual EntityRef key for subsequent source access.
            if budget > 1 and remaining > 1 and rng.random() < 0.60:
                width = 1
            else:
                width = remaining
            groups.append(list(range(position, position + width)))
            position += width
            budget -= 1
    for group in groups:
        tail = group[-1]
        previous = add(
            "synthesis" if tail == hops else "investigation",
            "follow_yago", [previous],
            {"answer" if tail == hops else f"entity_{tail}": "str"},
            [f"relation_{i}" for i in group],
            "Follow the goal's documented relationship information",
        )
    if len(tasks) > 9:
        raise ValueError("composed_macro_budget_exceeded")
    return {
        "version": "maestro.task_plan.v1",
        "relation_profile": relation_profile,
        "composer_policy": "output_first",
        "information_requirements": needs,
        "goal_recipe_keys": list(goal_keys),
        "mode": mode, "condition": condition, "hops": hops,
        "difficulty_sampling_policy": ("macro_budget_v1" if difficulty is None
                                       else "calibrated_structural_difficulty_v1"),
        "evidence_sampling_policy": evidence_sampling_policy,
        "question_sampling_policy": "grounded_relation_goal_question_v1",
        "macro_tasks": tasks, "terminal_macro_id": previous,
        "goal": {
            "answer_field": "answer", "answer_type": "str",
            "public_label": "related entity", "cardinality": "exactly_one",
            "meaning": "Determine the entity at the end of the documented relation chain",
        },
        "information_necessity_policy": "single_task_plan_counterfactual_v1",
    }
