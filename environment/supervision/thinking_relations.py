"""Evidence relations supported by independently anchored public claims."""
from __future__ import annotations

from collections import defaultdict

from environment.evidence_intervention.orchestration.action_binding import _mentions
from environment.evidence_intervention.runtime.evidence_operators import align_claims

from .thinking_context import _literal, _location, _report_key, _safe

def _shared_public_source(left, right):
    # Explicit fact references are public only when present on both actual
    # result surfaces. Never compare private evidence_origin_id metadata.
    a, b = left["claim"], right["claim"]
    refs = set(a.get("fact_refs", [])) & set(b.get("fact_refs", []))
    refs = sorted(r for r in refs if r in left["report"]["result"]
                  and r in right["report"]["result"])
    if refs:
        return "same cited fact reference " + refs[0]
    sid = a.get("source_id")
    if (sid and sid == b.get("source_id")
            and _mentions(left["report"]["task"], sid)
            and _mentions(right["report"]["task"], sid)):
        return "same named source " + sid
    return None


def evidence_relations(snapshot, anchored, relevant_ids, selected, public):
    """Use aligned public assertions, not hidden provenance or truth labels.

    Equal values indicate agreement, not independent corroboration. Different
    values are discrepancies even if the two reports share an origin.
    Preserve positive relationships and conflicts under separate budgets.
    """
    groups = defaultdict(list)
    seen = set()
    for edge in (snapshot or {}).get("claim_relations", []):
        left, right = anchored.get(edge["from"]), anchored.get(edge["to"])
        if left is None or right is None:
            continue
        a, b = left["claim"], right["claim"]
        if not align_claims(a, b)["comparable"]:
            continue
        key = tuple(sorted((edge["from"], edge["to"])))
        same_slot = _report_key(left["report"]) == _report_key(right["report"])
        prefix = "- " + a["subject"] + " / " + a["attribute"] + ": "
        # Do not rely on the edge label to decide equality. The producer
        # calls different-origin conflicts 'contradicts', not 'contradiction';
        # same-origin pairs can also disagree.
        if a["value"] != b["value"]:
            line = (prefix + _literal(a["value"]) + " (" + _location(left) + ") != "
                    + _literal(b["value"]) + " (" + _location(right)
                    + "); disagreement unresolved.")
            kind = "conflict"
        elif same_slot:
            # Result/Summary repetition in one report is not an independent
            # observation. Do not spend the normal relation budget on it.
            continue
        else:
            line = (prefix + _literal(a["value"]) + " is reported by both "
                    + _location(left) + " and " + _location(right)
                    + "; agreement, not proof of independent verification.")
            kind = "agreement"
        if len(line) <= 450 and _safe(line, public) and line not in seen:
            groups[kind].append((line, key))
            seen.add(line)
        shared = None if same_slot else _shared_public_source(left, right)
        if shared:
            line = ("- " + _location(left) + " and " + _location(right)
                    + " refer to the " + shared
                    + "; do not count these as independent confirmations.")
            if len(line) <= 350 and _safe(line, public) and line not in seen:
                groups["shared_source"].append((line, key))
                seen.add(line)

    # Same-subject dependency links only if the actual downstream instruction
    # explicitly names the parent field or subject. Same entity alone is not
    # proof that a value was used, nor is dependency a truth judgment.
    for edge in (snapshot or {}).get("claim_dependency_edges", []):
        left = anchored.get(edge["parent_claim_id"])
        right = anchored.get(edge["child_claim_id"])
        if left is None or right is None:
            continue
        a, b = left["claim"], right["claim"]
        if (a["subject"] != b["subject"] or _report_key(left["report"]) >= _report_key(right["report"])
                or left["report"]["round"] >= right["report"]["round"]):
            continue
        if not (_mentions(right["report"]["task"], a["attribute"])
                or _mentions(right["report"]["task"], a["subject"])):
            continue
        line = (f"- {_location(left)} ({a['attribute']}) and {_location(right)} "
                f"({b['attribute']}) concern {a['subject']}; "
                "the later task references the earlier subject or field.")
        if len(line) <= 350 and _safe(line, public) and line not in seen:
            groups["dependency"].append((line, (edge["parent_claim_id"], edge["child_claim_id"])))
            seen.add(line)
    limits = {"conflict": 4, "agreement": 3, "shared_source": 2, "dependency": 3}
    def priority(item):
        _, pair = item
        return (-sum(anchored[cid]["task_id"] in relevant_ids for cid in pair),
                -max(anchored[cid]["report"]["round"] for cid in pair), item[0])
    return {k: sorted(groups[k], key=priority)[:cap] for k, cap in limits.items()}
