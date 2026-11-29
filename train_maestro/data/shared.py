"""One CER pair dataset with private GRPO metadata joined by decision ID."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from environment.data_export.private_context import verify_private_context
from environment.data_export.source_io import digest
from environment.data_export.splits import load_splits
from train_maestro.data.contracts import iter_jsonl
from train_maestro.data.prepare_grpo import SPLITS, convert, load_unified, validate_selected_claims
from train_maestro.evidence.data import DATA_FILES, SCHEMA as CER_SCHEMA, TRANSITION_SCHEMA, prepare_dataset

MANIFEST = "shared_manifest.json"
SCHEMA = "maestro.shared_training_dataset.v1"
CONTEXT_FILES = ("private/scenes.jsonl", "private/claim_state_supervision.jsonl")
REWARD_FILES = (*CONTEXT_FILES, "private/decision_reward_states.jsonl",
                "private/grpo_metadata.jsonl")
ALL_FILES = (*DATA_FILES, *REWARD_FILES)


def read_pairs(root):
    root = Path(root)
    mapping = json.loads((root / "splits.json").read_text())["scene_to_split"]
    groups = {}
    pair_ids, decision_ids = set(), set()
    for split in SPLITS:
        pairs = list(iter_jsonl(root / f"{split}.jsonl"))
        if not pairs:
            raise ValueError(f"Empty shared CER {split}")
        for row in pairs:
            did = row["sides"]["untrusted"]["decision_id"]
            if (row["schema"] not in (CER_SCHEMA, TRANSITION_SCHEMA) or row["pair_id"] in pair_ids
                    or did in decision_ids or mapping.get(row["scene_id"]) != split
                    or not did.startswith("stage4:")):
                raise ValueError("Invalid shared CER pair identity or split")
            pair_ids.add(row["pair_id"])
            decision_ids.add(did)
        groups[split] = pairs
    return groups


def align_rewards(pairs, decisions, teachers, mapping):
    """Select reviewed, scorable Untrusted members of the exact CER pairs."""
    by_id = {d["decision_id"]: d for d in decisions}
    matched, pair_by_decision = [], {}
    for split in SPLITS:
        for pair in pairs[split]:
            side = pair["sides"]["untrusted"]
            did = side["decision_id"]
            d = by_id.get(did)
            if (not d or d["source"] != "untrusted" or d["scene_id"] != pair["scene_id"]
                    or d["decision_round"] != pair["decision_round"]
                    or d["prompt"] != side["prompt"] or mapping.get(d["scene_id"]) != split):
                raise ValueError("CER / canonical GRPO decision mismatch: " + did)
            if did in pair_by_decision:
                raise ValueError("Duplicate shared decision: " + did)
            matched.append(d)
            pair_by_decision[did] = pair["pair_id"]
    rows, states, quality = convert(matched, teachers, mapping, progress=True)
    metadata = []
    for split in SPLITS:
        for row in rows[split]:
            did = row["extra_info"]["decision_id"]
            # Store reward-only columns, not a second policy prompt.
            metadata.append({k: v for k, v in row.items() if k != "prompt"}
                            | {"pair_id": pair_by_decision[did], "split": split})
    counts = {split: len(pairs[split]) for split in SPLITS}
    alignment = {
        "cer_pairs": counts,
        "grpo_samples": quality["selected_counts"],
        "cer_only_pairs": {s: counts[s] - quality["selected_counts"][s] for s in SPLITS},
        "canonical_untrusted_outside_cer": sum(
            d["source"] == "untrusted" and d["decision_id"] not in pair_by_decision for d in decisions),
        "quality": quality,
    }
    return rows, states, metadata, alignment


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def verify_shared(root):
    """Verify all immutable text and reward files before training."""
    root = Path(root)
    path = root / MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"Missing shared dataset manifest: {path}; run pipeline.sh dataset")
    m = json.loads(path.read_text(encoding="utf-8"))
    if (m.get("schema") != SCHEMA or m.get("reward_mode") != "global"
            or m.get("decision_source") != "untrusted"
            or set(m.get("file_sha256", {})) != set(ALL_FILES)):
        raise ValueError("Invalid shared dataset manifest")
    for name, expected in m["file_sha256"].items():
        p = root / name
        if not p.is_file() or digest(p) != expected:
            raise ValueError("Shared dataset checksum mismatch: " + name)
    return m


def prepare_shared(source, output, *, seed=17, split_map=None, variant="v7"):
    source, output = Path(source).resolve(), Path(output).resolve()
    # Keep existing v7 files byte-identical, including their token cache keys.
    cer = prepare_dataset(source, output, seed=seed, split_map=split_map, variant=variant)
    if (output / MANIFEST).exists():
        m = verify_shared(output)
        if m["source_manifest_sha256"] != cer["manifest_sha256"]:
            raise ValueError("Shared dataset source mismatch")
        print(f"[MAESTRO/Dataset] Reusing shared dataset: {output}", flush=True)
        return m
    decisions, teachers, scenes, source_manifest = load_unified(source, progress=True)
    private = verify_private_context(source, decisions=decisions)
    split = load_splits(output / "splits.json", scenes)
    rows, states, metadata, alignment = align_rewards(
        read_pairs(output), decisions, teachers, split["scene_to_split"])
    validate_selected_claims(source, rows)
    if (output / "private").exists():
        raise ValueError("Existing private directory without shared manifest; inspect it or use a fresh data path")
    if digest(source / "manifest.json") != cer["manifest_sha256"]:
        raise ValueError("Unified source changed during shared preparation")
    for name, expected in source_manifest["base_file_sha256"].items():
        if digest(source / name) != expected:
            raise ValueError("Unified source changed during shared preparation: " + name)
    with TemporaryDirectory(prefix=".shared-", dir=output) as temp:
        tmp = Path(temp)
        (tmp / "private").mkdir()
        for name in CONTEXT_FILES:
            expected = private["file_sha256"][name]
            shutil.copyfile(source / name, tmp / name)
            if digest(tmp / name) != expected:
                raise ValueError("Private context checksum mismatch: " + name)
        write_jsonl(tmp / "private/decision_reward_states.jsonl", states)
        write_jsonl(tmp / "private/grpo_metadata.jsonl", metadata)
        hashes = {name: digest(output / name) for name in DATA_FILES}
        hashes.update({name: digest(tmp / name) for name in REWARD_FILES})
        m = {"schema": SCHEMA, "source_manifest_sha256": cer["manifest_sha256"],
             "reward_mode": "global", "decision_source": "untrusted",
             "file_sha256": hashes, **alignment}
        (tmp / MANIFEST).write_text(json.dumps(m, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        (tmp / "private").rename(output / "private")
        (tmp / MANIFEST).rename(output / MANIFEST)
    print(f"[MAESTRO/Dataset] Prepared shared dataset: {output}", flush=True)
    return m


def grpo_rows(path):
    """Project reward-compatible rows from the same CER JSONL."""
    path = Path(path)
    root, split = path.parent, path.stem
    if split not in SPLITS or path.suffix != ".jsonl":
        raise ValueError("Shared GRPO input must be train/val/test.jsonl")
    manifest = verify_shared(root)
    rows, metadata = [], {}
    for entry in iter_jsonl(root / "private/grpo_metadata.jsonl"):
        if entry["split"] != split:
            continue
        did = entry["extra_info"]["decision_id"]
        if did in metadata or "prompt" in entry:
            raise ValueError("Invalid shared reward metadata: " + did)
        metadata[did] = entry
    for pair in iter_jsonl(path):
        side = pair["sides"]["untrusted"]
        did = side["decision_id"]
        info = metadata.pop(did, None)
        if info is None:
            continue
        if (info["pair_id"] != pair["pair_id"]
                or info["extra_info"]["scene_id"] != pair["scene_id"]
                or info["extra_info"]["step_index"] != pair["decision_round"]):
            raise ValueError("Shared reward metadata / CER pair mismatch: " + did)
        rows.append({"prompt": side["prompt"], "data_source": info["data_source"],
                     "reward_model": info["reward_model"], "extra_info": info["extra_info"]})
    if metadata or len(rows) != manifest["grpo_samples"][split]:
        raise ValueError("Incomplete shared GRPO metadata join")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--split-map")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--variant", choices=("v7", "v8"), default="v7")
    args = p.parse_args(argv)
    m = prepare_shared(args.source_dir, args.output_dir, seed=args.seed, split_map=args.split_map, variant=args.variant)
    print(json.dumps(m, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
