"""Frozen public rollout records and evaluator-only sidecar for native verl."""
from __future__ import annotations

import json
from pathlib import Path

from environment.data_export.identity import INTERVENTION_DATA_SOURCES
from train_maestro.policy import grpo_runtime as runtime
from train_maestro.policy.global_judge import build_global_judge_prompt
from train_maestro.policy.global_judge_context import load_global_contexts
from train_maestro.policy.trl_reward_adapter import (
    load_private_states, select_scorable_rows, prompt_lookup,
)


def public_rows(rows):
    if any(row.get("data_source") not in INTERVENTION_DATA_SOURCES for row in rows):
        raise ValueError("invalid_verl_intervention_source")
    return [
        {
            "prompt": row["prompt"],
            "data_source": row["data_source"],
            "reward_model": {"style": "rule", "ground_truth": ""},
            "extra_info": {"sample_id": json.loads(row["extra_info_json"])["sample_id"]},
        }
        for row in rows
    ]


def prepare(train_file, tokenizer, max_prompt, *, pilot_rows=0):
    train_file = Path(train_file)
    if train_file.name != "train.parquet":
        raise ValueError("verl uses independent GRPO train.parquet; run pipeline.sh stage2-data")
    runtime.verify_prepared_global_context(train_file)
    root = train_file.parent
    private = root / "private"
    states = load_private_states(private / "decision_reward_states.jsonl")
    result, refs, audits = {}, {}, {}
    for split in ("train", "val"):
        rows, alignment = select_scorable_rows(
            runtime.load_dataset_rows(root / (split + ".parquet")), states
        )
        if pilot_rows:
            rows = rows[:pilot_rows]
        runtime.check_prompt_lengths(rows, tokenizer, max_prompt)
        prompts = prompt_lookup(rows)
        contexts, audit = load_global_contexts(
            scenes_path=private / "scenes.jsonl",
            claim_states_path=private / "claim_state_supervision.jsonl",
            private_states=states, rows=rows,
        )
        if refs.keys() & prompts.keys():
            raise ValueError("Train/validation decision overlap")
        refs.update({
            sid: build_global_judge_prompt(prompt, contexts[sid])
            for sid, prompt in prompts.items()
        })
        result[split] = public_rows(rows)
        audits[split] = {"alignment": alignment, "selected": len(rows), "context": audit}
    return result, refs, audits


def write_prepared(root, rows, refs, judge):
    import pyarrow as pa
    import pyarrow.parquet as pq
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for split, records in rows.items():
        pq.write_table(pa.Table.from_pylist(records), root / (split + ".parquet"))
    # This file is read only by the reward worker, never by the policy dataset.
    sidecar = root / "judge_context.json"
    with sidecar.open("x", encoding="utf-8") as f:
        json.dump({"prompts": refs, "judge": judge}, f, ensure_ascii=False)
    sidecar.chmod(0o600)
