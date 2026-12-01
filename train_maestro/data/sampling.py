"""Seeded, method-independent training subset selection after Scene splitting."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math

SOURCES = ("benign", "untrusted")
SPLITS = ("train", "val", "test")


def select_training_rows(rows, *, fraction=1.0, seed=17, identity, source):
    """Sample each intervention source independently; never sample eval splits.

    Stable hash ranks implement uniform pseudorandom sampling without replacement
    independently of input order. Keep at least one row per nonempty source,
    using floor(fraction*n) otherwise. Do not manufacture absent strata.
    """
    if type(fraction) not in (int,float) or not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("invalid_train_fraction")
    if type(seed) is not int or seed < 0:
        raise ValueError("invalid_sampling_seed")
    if set(rows)!=set(SPLITS):
        raise ValueError("invalid_sampling_splits")
    seen=set()
    for split in SPLITS:
        for row in rows[split]:
            key=identity(row)
            if not isinstance(key,str) or not key or key in seen:
                raise ValueError("duplicate_or_invalid_sampling_identity")
            seen.add(key)
            if source(row) not in SOURCES:
                raise ValueError("non_intervention_training_source")
    def counts(items):
        return {k: v for k,v in sorted(Counter(source(r) for r in items).items())}
    groups=defaultdict(list)
    for r in rows["train"]:
        groups[source(r)].append(r)
    chosen=set()
    for group,items in sorted(groups.items()):
        def rank(row):
            key=identity(row)
            return (sha256(json.dumps([seed,group,key],separators=(",",":")).encode()).hexdigest(),key)
        take=max(1,math.floor(len(items)*fraction))
        chosen.update(identity(r) for r in sorted(items,key=rank)[:take])
    # Keep canonical order for deterministic export and preserve held-out rows.
    selected={s:[r for r in rows[s] if s!="train" or identity(r) in chosen] for s in SPLITS}
    summary={"policy":"source_stratified_seeded_without_replacement",
             "train_fraction":fraction,"sampling_seed":seed,
             "available_by_split_and_source":{s:counts(rows[s]) for s in SPLITS},
             "selected_by_split_and_source":{s:counts(selected[s]) for s in SPLITS},
             "selected_train_ids_sha256":sha256(json.dumps(sorted(chosen),separators=(",",":")).encode()).hexdigest(),
             "excluded_train_count":len(rows["train"])-len(selected["train"])}
    return selected,summary
