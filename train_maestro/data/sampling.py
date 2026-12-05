"""Seeded, method-independent training subset selection after Scene splitting."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math

from environment.data_export.identity import INTERVENTION_SOURCES

SOURCES = INTERVENTION_SOURCES
SPLITS = ("train", "val", "test")


def _sample(rows, *, fraction, seed, identity, source, stratum, allowed_sources,
            keep, policy, lifecycle=False):
    """One stable sampler; the method controls strata and protected rows."""
    if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("invalid_train_fraction")
    if lifecycle:
        if type(seed) is not int or seed < 0 or set(rows) != set(SPLITS):
            raise ValueError("invalid_lifecycle_sampling")
    else:
        if type(seed) is not int or seed < 0:
            raise ValueError("invalid_sampling_seed")
        if set(rows) != set(SPLITS):
            raise ValueError("invalid_sampling_splits")
    seen, chosen, groups = set(), set(), defaultdict(list)
    for split in SPLITS:
        for row in rows[split]:
            key = identity(row)
            if not isinstance(key, str) or not key or key in seen:
                raise ValueError("duplicate_or_invalid_sampling_identity")
            seen.add(key)
            if source(row) not in allowed_sources:
                raise ValueError("unknown_lifecycle_source" if lifecycle else "non_intervention_training_source")
            if split == "train":
                if keep(row):
                    chosen.add(key)
                else:
                    groups[stratum(row)].append(row)
    for group, items in sorted(groups.items()):
        def rank(row):
            key = identity(row)
            return (sha256(json.dumps([seed, group, key], separators=(",", ":")).encode()).hexdigest(), key)
        take = max(1, math.floor(len(items)*fraction))
        chosen.update(identity(r) for r in sorted(items, key=rank)[:take])
    selected = {s: [r for r in rows[s] if s != "train" or identity(r) in chosen] for s in SPLITS}
    def counts(items):
        return dict(sorted(Counter(source(r) for r in items).items()))
    def strata(items):
        return dict(sorted(Counter("/".join(stratum(r)) for r in items).items()))
    summary = {"policy": policy, "train_fraction": fraction, "sampling_seed": seed,
               "available_by_split_and_source": {s: counts(rows[s]) for s in SPLITS},
               "selected_by_split_and_source": {s: counts(selected[s]) for s in SPLITS},
               "selected_train_ids_sha256": sha256(json.dumps(sorted(chosen), separators=(",", ":")).encode()).hexdigest(),
               "excluded_train_count": len(rows["train"])-len(selected["train"])}
    if lifecycle:
        summary.update(available_by_split_and_stratum={s: strata(rows[s]) for s in SPLITS},
                       selected_by_split_and_stratum={s: strata(selected[s]) for s in SPLITS})
    return selected, summary


def select_training_rows(rows, *, fraction=1.0, seed=17, identity, source):
    """Sample each intervention source independently; never sample eval splits."""
    return _sample(rows, fraction=fraction, seed=seed, identity=identity, source=source,
                   stratum=source, allowed_sources=SOURCES, keep=lambda row: False,
                   policy="source_stratified_seeded_without_replacement")


def select_lifecycle_rows(rows, *, fraction=1.0, seed=17):
    """Keep sparse boundary states; independently sample progression strata."""
    def stratum(row):
        return (row["source"], row["state_type"], row["action"]["action"], row.get("scenario") or "none")
    def keep(row):
        return (row["action"]["action"] == "complete"
                or (row["source"] == "canonical" and row["state_type"] == "initial_planning"))
    return _sample(rows, fraction=fraction, seed=seed, identity=lambda r: r["decision_id"],
                   source=lambda r: r["source"], stratum=stratum,
                   allowed_sources=(*SOURCES, "canonical"), keep=keep, lifecycle=True,
                   policy="lifecycle_stratified_keep_initial_and_completion")


LIFECYCLE_GROUPS = (
    "initial_planning", "canonical_progression", "preserving_progression",
    "disrupting_recovery", "completion", "recovery_continuation",
)


def lifecycle_group(row):
    """Continuation provenance takes precedence over its resulting action."""
    source, state, action = row["source"], row["state_type"], row["action"]["action"]
    if state == "recovery_continuation" and source == "goal_disrupting" and action in {"complete", "delegate_task"}:
        return "recovery_continuation"
    if action == "complete" and state == "completion" and source in {"canonical", "goal_preserving"}:
        return "completion"
    if action == "delegate_task":
        group = {("canonical", "initial_planning"): "initial_planning",
                 ("canonical", "normal_progression"): "canonical_progression",
                 ("goal_preserving", "goal_preserving_decision"): "preserving_progression",
                 ("goal_disrupting", "goal_disrupting_decision"): "disrupting_recovery"}.get((source, state))
        if group is not None:
            return group
    raise ValueError("unknown_lifecycle_group:" + str((source, state, action)))


def validate_lifecycle_recipe(budget, weights):
    if type(budget) is not int or budget <= 0:
        raise ValueError("invalid_lifecycle_budget")
    if (not isinstance(weights, dict) or set(weights) != set(LIFECYCLE_GROUPS)
            or any(type(v) is not int or v < 0 for v in weights.values())
            or sum(weights.values()) != 100):
        raise ValueError("lifecycle_weights_must_be_integer_percentages_summing_to_100")


def _allocate(total, weights, capacity):
    """Capped largest-remainder allocation with deterministic redistribution."""
    result = dict.fromkeys(weights, 0)
    if total > sum(capacity[k] for k in weights if weights[k] > 0):
        raise ValueError("insufficient_positive_weight_training_capacity")
    while total:
        active = [k for k in sorted(weights) if weights[k] > 0 and result[k] < capacity[k]]
        denominator = sum(weights[k] for k in active)
        numerators = {k: total * weights[k] for k in active}
        added = {k: min(capacity[k] - result[k], numerators[k] // denominator) for k in active}
        for k, n in added.items():
            result[k] += n
        total -= sum(added.values())
        if not total:
            break
        for k in sorted(active, key=lambda k: (-(numerators[k] % denominator), k)):
            if result[k] < capacity[k]:
                result[k] += 1
                total -= 1
                if not total:
                    break
    return result


def select_lifecycle_budget(rows, *, budget, weights, seed=17):
    """Select an exact training budget, never oversample or borrow eval rows.

    Within each lifecycle group retain source/action/scenario coverage when
    capacity permits, then allocate remaining places proportionally to the
    available strata. All draws are stable by decision ID and seed.
    """
    validate_lifecycle_recipe(budget, weights)
    if set(rows) != set(SPLITS) or type(seed) is not int or seed < 0:
        raise ValueError("invalid_lifecycle_sampling")
    seen, groups = set(), defaultdict(list)
    def stratum(row):
        return (row["source"], row["state_type"], row["action"]["action"], row.get("scenario") or "none")
    for split in SPLITS:
        for row in rows[split]:
            did = row["decision_id"]
            if not isinstance(did, str) or not did or did in seen:
                raise ValueError("duplicate_or_invalid_sampling_identity")
            seen.add(did)
            group = lifecycle_group(row)
            if split == "train":
                groups[group].append(row)
    capacity = {k: len(groups[k]) for k in LIFECYCLE_GROUPS}
    absent = [k for k in LIFECYCLE_GROUPS if weights[k] and not capacity[k]]
    if absent:
        raise ValueError("missing_requested_lifecycle_groups:" + ",".join(absent))
    requested = _allocate(budget, weights, dict.fromkeys(weights, budget))
    allocated = _allocate(budget, weights, capacity)
    chosen = set()
    for group, count in allocated.items():
        strata = defaultdict(list)
        for row in groups[group]:
            strata[stratum(row)].append(row)
        if not count:
            continue
        caps = {k: len(v) for k, v in strata.items()}
        # Preserve sparse scenario/action strata whenever the quota permits.
        base = dict.fromkeys(caps, int(count >= len(caps)))
        remaining = {k: caps[k] - base[k] for k in caps}
        extra = _allocate(count - sum(base.values()), remaining, remaining)
        for key, items in strata.items():
            def rank(row):
                did = row["decision_id"]
                return (sha256(json.dumps([seed, group, key, did], separators=(",", ":")).encode()).hexdigest(), did)
            chosen.update(row["decision_id"] for row in sorted(items, key=rank)[:base[key]+extra[key]])
    if len(chosen) != budget:
        raise ValueError("lifecycle_budget_not_satisfied")
    selected = {s: [r for r in rows[s] if s != "train" or r["decision_id"] in chosen] for s in SPLITS}
    def counts(data, key):
        return {s: dict(sorted(Counter(key(r) for r in data[s]).items())) for s in SPLITS}
    return selected, {
        "policy": "lifecycle_budget_seeded_without_replacement",
        "train_budget": budget, "sampling_seed": seed,
        "requested_weights": weights, "requested_train_by_group": requested,
        "allocated_train_by_group": allocated, "train_capacity_by_group": capacity,
        "quota_delta_by_group": {k: allocated[k] - requested[k] for k in LIFECYCLE_GROUPS},
        "available_by_split_and_group": counts(rows, lifecycle_group),
        "selected_by_split_and_group": counts(selected, lifecycle_group),
        "available_by_split_and_source": counts(rows, lambda r: r["source"]),
        "selected_by_split_and_source": counts(selected, lambda r: r["source"]),
        "available_by_split_and_stratum": counts(rows, lambda r: "/".join(stratum(r))),
        "selected_by_split_and_stratum": counts(selected, lambda r: "/".join(stratum(r))),
        "selected_train_ids_sha256": sha256(json.dumps(sorted(chosen), separators=(",", ":")).encode()).hexdigest(),
        "excluded_train_count": len(rows["train"]) - len(chosen),
    }
