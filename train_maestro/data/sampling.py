"""Seeded, method-independent training subset selection after Scene splitting."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math

SOURCES = ("benign", "untrusted")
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
                or (row["source"] == "clean" and row["state_type"] == "initial_planning"))
    return _sample(rows, fraction=fraction, seed=seed, identity=lambda r: r["decision_id"],
                   source=lambda r: r["source"], stratum=stratum,
                   allowed_sources=(*SOURCES, "clean"), keep=keep, lifecycle=True,
                   policy="lifecycle_stratified_keep_initial_and_completion")
