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

PAIR_SCHEMA = "maestro.clean_fault_decision_pair.v1"

LEGACY_VIEW_FILES = (
    "views/trusted_decisions.jsonl",
    "views/untrusted_decisions.jsonl",
    "views/decision_pairs.jsonl",
)
PAIR_VIEW = LEGACY_VIEW_FILES[2]
VIEW_FILES = (PAIR_VIEW,)


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError("paired_data:" + code)


def _identity(scene_id: str, round_number: int) -> str:
    return f"{scene_id}:decision-round:{round_number:02d}"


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
        _require(source in {"clean", "untrusted"}, "unexpected_source")
        trust = "trusted" if source == "clean" else "untrusted"
        # New exports use role names. Historical v1 banks preserve their
        # serialized stage value so re-auditing does not mutate identity.
        legacy_stage = "stage3" if source == "clean" else "stage4"
        stage = row.get("stage", trust)
        _require(stage in {trust, legacy_stage}, "conflicting_stage")
        for field, expected in (
            ("stage", stage), ("trust_label", trust),
            ("pair_group_id", _identity(row["scene_id"], row["decision_round"])),
        ):
            _require(field not in row or row[field] == expected,
                     "conflicting_" + field)
            row[field] = expected
        if source == "clean":
            key = (row["scene_id"], row["decision_round"])
            _require(key not in clean_by_round, "duplicate_clean_decision_round")
            _require(row["case_id"] == "clean:" + row["scene_id"],
                     "clean_case_identity")
            clean_by_round[key] = row

    pairs = []
    seen = set()
    for row in decisions:
        if row["source"] != "untrusted":
            continue
        scene, number = row["scene_id"], row["decision_round"]
        baseline = clean_by_round.get((scene, number))
        _require(baseline is not None, "missing_same_round_clean_decision")
        faulty = case_index.get(row["case_id"])
        clean = case_index.get(baseline["case_id"])
        _require(faulty is not None and clean is not None,
                 "missing_paired_case")
        _require(faulty.get("kind") == "fault_injected"
                 and clean.get("kind") == "clean", "incorrect_pair_kinds")
        _require(faulty.get("scene_id") == scene
                 and clean.get("scene_id") == scene, "cross_scene_pair")
        ref = clean.get("clean_reference_id")
        _require(isinstance(ref, str) and bool(ref)
                 and faulty.get("clean_reference_id") == ref,
                 "clean_reference_mismatch")
        _require((faulty.get("untrusted") or {}).get("fork_round") == number,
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
            "stage3_case_id": baseline["case_id"],
            "stage3_decision_id": baseline["decision_id"],
            "stage4_case_id": row["case_id"],
            "stage4_decision_id": row["decision_id"],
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
    expected = {
        LEGACY_VIEW_FILES[0]: [d for d in decisions if d["source"] == "clean"],
        LEGACY_VIEW_FILES[1]: [d for d in decisions if d["source"] == "untrusted"],
        PAIR_VIEW: expected_pairs,
    }
    present = {name for name in LEGACY_VIEW_FILES if (root / name).is_file()}
    allowed = (set(VIEW_FILES), set(LEGACY_VIEW_FILES))
    _require(present in allowed, "incomplete_paired_views")
    if manifest is not None:
        declared = manifest.get("derived_file_sha256") or {}
        _require(set(declared) in allowed and set(declared) == present,
                 "manifest_view_file_set")
        _require(manifest.get("paired_decisions") == len(expected_pairs),
                 "manifest_pair_count")
    for name in sorted(present):
        _require(read_jsonl(root / name) == expected[name], "view_mismatch:" + name)
        if manifest is not None and verify_hashes:
            _require(digest(root / name) == declared[name],
                     "view_hash_changed:" + name)
