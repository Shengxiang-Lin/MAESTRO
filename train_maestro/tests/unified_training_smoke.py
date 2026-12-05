"""CPU-only round trip from the real offline Environment pilot.

Never mark template labels as reviewed or bypass the production audit. The
fixture-only SFT mode allowance and explicit GRPO fallback flag are scoped to
this temporary test; no prepared fixture dataset is published or retained.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

from environment.data_export.audit import audit_output
from environment.data_export.identity import INTERVENTION_SOURCES
from environment.persistence import file_digest, read_jsonl, write_json_atomic
from train_maestro.data.contracts import REVIEWED_MODES
from train_maestro.data.prepare_grpo import convert, prepare
from train_maestro.data.sampling import SPLITS
from train_maestro.evidence import data as sft
from train_maestro.policy.global_judge_context import load_global_contexts
from train_maestro.policy.grpo_runtime import (
    load_dataset_rows, verify_prepared_global_context, verify_workproduct_audit,
)
from train_maestro.policy.trl_reward_adapter import load_private_states, select_scorable_rows


def require(condition, reason):
    if not condition:
        raise RuntimeError("unified_training_smoke:" + reason)


def run(source_dir):
    with TemporaryDirectory(prefix="maestro-training-smoke-") as temporary:
        root = Path(temporary)
        source = root / "unified"
        shutil.copytree(source_dir, source)
        quality = audit_output(source, verify_manifest=True, require_production=True)
        original_hash = file_digest(source / "manifest.json")
        decisions = read_jsonl(source / "decisions.jsonl")
        labels = read_jsonl(source / "private/decision_labels.jsonl")
        teachers = {row["decision_id"]: row for row in labels}
        by_id = {row["decision_id"]: row for row in decisions}
        cases = read_jsonl(source / "cases.jsonl")
        thinking = read_jsonl(source / "views/thinking.jsonl")
        supervision = read_jsonl(source / "views/orchestration_supervision.jsonl")
        from environment.data_export.splits import make_splits
        split = make_splits([c["scene_id"] for c in cases if c["source"] == "canonical"], seed=17)
        mapping = split["scene_to_split"]
        modes = {d["generation_mode"] for d in decisions}
        require(not modes & REVIEWED_MODES, "fixture_must_not_claim_llm_review")
        excluded, _ = sft.build_rows(decisions, thinking, supervision, labels, cases,
                                     mapping, include_canonical=True)
        require(not any(excluded.values()), "reviewed_only_sft_admitted_fixture")
        try:
            convert(decisions, teachers, mapping)
        except ValueError as exc:
            require("No reward-compatible training decisions" in str(exc), "wrong_review_gate_error")
        else:
            raise RuntimeError("unified_training_smoke:reviewed_only_grpo_admitted_fixture")

        # The real exporters still execute all data/manifest/private-context
        # checks. Only this test admits its explicitly non-reviewed language.
        sft_dir, grpo_dir = root / "sft", root / "grpo"
        with patch.object(sft, "REVIEWED_MODES", frozenset(modes)):
            sft_summary = sft.prepare_dataset(source, sft_dir, include_canonical=True)
        require(sft.verify_dataset(sft_dir) == sft_summary, "sft_manifest")
        grpo_summary = prepare(source_dir=source, output_dir=grpo_dir,
                               split_map=sft_dir / "splits.json",
                               include_fallback=True, max_prompt_tokens=65536)
        require(not grpo_summary["reviewed_only"], "fixture_grpo_review_flag")
        require(json.loads((sft_dir / "splits.json").read_text()) ==
                json.loads((grpo_dir / "splits.json").read_text()) == split, "shared_scene_split")
        require(sft_summary["manifest_sha256"] == grpo_summary["source_manifest_sha256"]
                == original_hash, "source_identity")
        sft_sources, grpo_sources = set(), set()
        for name in SPLITS:
            rows = read_jsonl(sft_dir / (name + ".jsonl"))
            require(len(rows) == sft_summary["counts"][name] and bool(rows), "sft_count:" + name)
            for row in rows:
                decision = by_id[row["decision_id"]]
                require(row["prompt"] == decision["prompt"] and row["action"] == decision["reference_action"]
                        and row["scene_id"] == decision["scene_id"]
                        and mapping[row["scene_id"]] == name, "sft_alignment")
                require(not {"reward_state", "ground_truth", "world", "private_context"} & row.keys(),
                        "sft_private_fields")
                sft_sources.add(row["source"])

        require(set(INTERVENTION_SOURCES) | {"canonical"} <= sft_sources, "sft_source_coverage")
        train = grpo_dir / "train.parquet"
        require(verify_prepared_global_context(train) == grpo_summary["private_context_file_sha256"],
                "grpo_context_hashes")
        require(verify_workproduct_audit(train) == grpo_summary["workproduct_audit"], "workproduct_audit")
        states = load_private_states(grpo_dir / "private/decision_reward_states.jsonl")
        all_rows, sample_ids = [], set()
        for name in SPLITS:
            if not grpo_summary["counts"][name]:
                import pyarrow.parquet as pq
                require(pq.read_metadata(grpo_dir / (name + ".parquet")).num_rows == 0, "empty_eval_schema")
                continue
            rows = load_dataset_rows(grpo_dir / (name + ".parquet"))
            selected, report = select_scorable_rows(rows, states)
            require(len(rows) == len(selected) == grpo_summary["counts"][name] and not report["excluded"],
                    "grpo_reward_alignment:" + name)
            for row in rows:
                info = json.loads(row["extra_info_json"])
                decision = by_id[info["decision_id"]]
                sample = info["sample_id"]
                require(sample not in sample_ids, "duplicate_grpo_sample")
                sample_ids.add(sample)
                require(row["prompt"] == decision["prompt"] and mapping[decision["scene_id"]] == name
                        and info["scene_id"] == decision["scene_id"] and info["case_id"] == decision["case_id"],
                        "grpo_prompt_alignment")
                require(states[sample] == teachers[info["decision_id"]]["reward_state"], "grpo_state_drift")
                grpo_sources.add(info["source"])
            all_rows.extend(rows)
        require(grpo_sources == set(INTERVENTION_SOURCES), "grpo_source_coverage")
        require(sample_ids == set(states), "grpo_state_coverage")
        contexts, _ = load_global_contexts(
            scenes_path=grpo_dir / "private/scenes.jsonl",
            claim_states_path=grpo_dir / "private/claim_state_supervision.jsonl",
            private_states=states, rows=all_rows,
        )
        require(set(contexts) == sample_ids, "global_context_coverage")
        for sample, context in contexts.items():
            require(context["decision_round"] == states[sample]["decision_round"], "global_context_round")
        require(file_digest(source / "manifest.json") == original_hash
                and audit_output(source, verify_manifest=True, require_production=True) == quality,
                "unified_source_changed")
        return {"status": "pass", "mode": "offline_template_interface_only",
                "unified_decisions": quality["decision_count"], "sft_counts": sft_summary["counts"],
                "grpo_counts": grpo_summary["counts"], "global_contexts": len(contexts),
                "sft_sources": sorted(sft_sources), "grpo_sources": sorted(grpo_sources),
                "scene_split_counts": split["counts"], "fixture_modes": sorted(modes),
                "reviewed_only_gate_verified": True, "original_banks_required": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.source_dir)
    write_json_atomic(args.report, result, trailing_newline=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
