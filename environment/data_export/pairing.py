"""Method-agnostic Trusted/Untrusted decision alignment.

Pairs are *counterfactual decision contexts*, not preference comparisons:
a clean decision and a fault-conditioned decision share an original Scene,
decision round and verified Clean Reference, but their prompts/optimal
actions can differ. No private injected fault label enters a policy prompt.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from .source_io import digest, read_jsonl
from .identity import canonical_case_id, pair_group_id

PAIR_SCHEMA = "maestro.counterfactual_decision_pair"

PAIR_VIEW = "views/decision_pairs.jsonl"
VIEW_FILES = (PAIR_VIEW,)


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("paired_data:" + code)


def annotate_and_pair(cases: list[dict], decisions: list[dict]) -> list[dict]:
    """Attach non-prompt trust metadata and build exact Untrusted-to-Trusted pairs.

    Mutates decision rows only to add metadata. Existing prompt, visible
    history and reference action are never modified. A missing same-round
    clean decision is a hard failure, not an implicit nearest-round match.
    """
    case_index = {row["case_id"]: row for row in cases}
    _require(len(case_index) == len(cases), "duplicate_case")
    clean_by_round = {}
    for row in decisions:
        source = row.get("source")
        _require(source in {"canonical", "goal_preserving", "goal_disrupting"}, "unexpected_source")
        # Reliability and decision impact are orthogonal. An irrelevant
        # erroneous claim remains untrusted evidence, even in a Benign sample.
        trust = ("untrusted" if source == "goal_disrupting" or
                 (source == "goal_preserving" and (case_index[row["case_id"]].get("fault") or {}).get("atoms"))
                 else "trusted")
        _require(case_index.get(row["case_id"], {}).get("source") == source, "decision_case_source_mismatch")
        _require(not ({"stage", "sample_type"} & row.keys()), "retired_decision_metadata")
        for field, expected in (
            ("trust_label", trust),
            ("pair_group_id", pair_group_id(row["scene_id"], row["decision_round"])),
        ):
            _require(field not in row or row[field] == expected,
                     "conflicting_" + field)
            row[field] = expected
        if source == "canonical":
            key = (row["scene_id"], row["decision_round"])
            _require(key not in clean_by_round, "duplicate_clean_decision_round")
            _require(row["case_id"] == canonical_case_id(row["scene_id"]),
                     "clean_case_identity")
            clean_by_round[key] = row

    for row in decisions:
        if row["source"] != "goal_preserving":
            continue
        baseline = clean_by_round.get((row["scene_id"], row["decision_round"]))
        case = case_index.get(row["case_id"], {})
        _require(baseline is not None and case.get("source") == "goal_preserving", "benign_missing_reference")
        clean = case_index[baseline["case_id"]]
        _require(case.get("clean_reference_id") == clean["clean_reference_id"]
                 and case.get("clean_case_id") == baseline["case_id"]
                 and case.get("intervention", {}).get("decision_round") == row["decision_round"]
                 and row["prompt"] != baseline["prompt"], "benign_reference_mismatch")
        for field, expected in (("paired_clean_case_id", baseline["case_id"]),
                                ("paired_clean_decision_id", baseline["decision_id"]),
                                ("clean_reference_id", clean["clean_reference_id"])):
            _require(field not in row or row[field] == expected, "conflicting_" + field)
            row[field] = expected
    pairs = []
    seen = set()
    for row in decisions:
        if row["source"] != "goal_disrupting":
            continue
        scene, number = row["scene_id"], row["decision_round"]
        baseline = clean_by_round.get((scene, number))
        _require(baseline is not None, "missing_same_round_clean_decision")
        faulty = case_index.get(row["case_id"])
        clean = case_index.get(baseline["case_id"])
        _require(faulty is not None and clean is not None,
                 "missing_paired_case")
        _require(faulty.get("source") == "goal_disrupting"
                 and clean.get("source") == "canonical", "incorrect_pair_kinds")
        _require(faulty.get("scene_id") == scene
                 and clean.get("scene_id") == scene, "cross_scene_pair")
        ref = clean.get("clean_reference_id")
        _require(isinstance(ref, str) and bool(ref)
                 and faulty.get("clean_reference_id") == ref,
                 "clean_reference_mismatch")
        _require((faulty.get("intervention") or {}).get("decision_round") == number,
                 "fork_decision_round_mismatch")
        _require((faulty.get("recovery") or {}).get("decision_accepted") is True,
                 "nonpublished_fault_decision")
        _require(row["decision_id"] not in seen, "duplicate_untrusted_decision")
        seen.add(row["decision_id"])

        for field, expected in (
            ("paired_clean_case_id", baseline["case_id"]),
            ("paired_clean_decision_id", baseline["decision_id"]),
            ("clean_reference_id", ref),
        ):
            _require(field not in row or row[field] == expected,
                     "conflicting_" + field)
            row[field] = expected

        pairs.append({
            "schema": PAIR_SCHEMA,
            "pair_id": "pair:" + row["decision_id"],
            "scene_id": scene,
            "pair_group_id": row["pair_group_id"],
            "decision_round": number,
            "clean_reference_id": ref,
            "canonical_case_id": baseline["case_id"],
            "canonical_decision_id": baseline["decision_id"],
            "intervention_case_id": row["case_id"],
            "intervention_decision_id": row["decision_id"],
            "pair_type": "same_scene_round_clean_vs_faulty_feedback",
            "prompt_changed": baseline["prompt"] != row["prompt"],
            "reference_action_changed": (
                baseline["reference_action"] != row["reference_action"]
            ),
            "preference_label": None,
        })
    return pairs


def verify_paired_views(root: Path, cases: list[dict],
                        decisions: list[dict], *, manifest: dict | None = None,
                        verify_hashes: bool = False) -> None:
    """Fail closed for broken views, bad links, modified labels or hashes."""
    root = Path(root)
    expected_decisions = deepcopy(decisions)
    expected_pairs = annotate_and_pair(cases, expected_decisions)
    _require(expected_decisions == decisions, "unverified_decision_metadata")
    if manifest is not None:
        declared = manifest.get("derived_file_sha256") or {}
        _require(set(declared) == set(VIEW_FILES), "manifest_view_file_set")
        _require(manifest.get("paired_decisions") == len(expected_pairs),
                 "manifest_pair_count")
        if verify_hashes:
            _require(digest(root / PAIR_VIEW) == declared[PAIR_VIEW],
                     "view_hash_changed:" + PAIR_VIEW)
    _require(read_jsonl(root / PAIR_VIEW) == expected_pairs,
             "view_mismatch:" + PAIR_VIEW)
