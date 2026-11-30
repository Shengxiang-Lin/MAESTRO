"""Archival offline Thinking diagnostic for previously frozen unified data."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from tqdm.auto import tqdm
from environment.data_export.audit import audit_output
from environment.data_export.decision_supervision import VIEW, build, _inputs
from environment.data_export.private_context import CLAIM_FILE, SCENE_FILE, verify_private_context
from environment.data_export.source_io import digest, read_jsonl
from environment.supervision.thinking import SCHEMA, _hash_json, _index, construct

def run(root, output, *, limit_per_state=None, progress=True):
    root, output = Path(root).resolve(), Path(output).resolve()
    if limit_per_state is not None and limit_per_state < 1:
        raise ValueError("invalid_analysis_limit")
    if output == root or root in output.parents or output in root.parents or output.exists():
        raise ValueError("analysis_output_must_be_fresh_and_separate")
    audit_output(root, verify_manifest=True, progress=progress)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if "thinking_supervision" in manifest:
        raise ValueError("thinking_already_stage_owned_use_unified_view")
    verify_private_context(root, require_complete=True)
    # Reconstruct full rows from canonical sources after the manifest audit.
    # Both historical full and current compact views are supported.
    rows, _ = build(*_inputs(root))
    scenes = _index(read_jsonl(root / SCENE_FILE), lambda x: x["task_id"])
    labels = _index(read_jsonl(root / "private/decision_labels.jsonl"), lambda x: x["decision_id"])
    snapshots = _index(read_jsonl(root / CLAIM_FILE),
                       lambda x: (x["round_sample_id"], x["main_can_act_from_round"]))
    counts, selected = Counter(), []
    for row in sorted(rows, key=lambda r: _hash_json(r["decision_id"])):
        key = (row["source"], row["state_type"])
        if limit_per_state is not None and counts[key] >= limit_per_state:
            continue
        selected.append(row)
        counts[key] += 1
    signature = {
        "schema": SCHEMA, "input_manifest_sha256": digest(root / "manifest.json"),
        "input_view_sha256": digest(root / VIEW),
        "selection_sha256": _hash_json([r["decision_id"] for r in selected]),
        "limit_per_state": limit_per_state,
        "constructor_sha256": digest(Path(__file__).resolve().parents[1] / "supervision/thinking.py"),
        "relation_and_witness_sha256": {
            "identifiers.py": digest(Path(__file__).resolve().parents[1] / "identifiers.py"),
            "task_contract.py": digest(Path(__file__).resolve().parents[1] / "trusted/main/task_contract.py"),
            "visible_claim_extraction.py": digest(Path(__file__).resolve().parents[1] / "untrusted/inspection/visible_claim_extraction.py"),
            "evidence_operators.py": digest(Path(__file__).resolve().parents[1] / "untrusted/runtime/evidence_operators.py"),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".structured-analysis-", dir=output.parent) as temp:
        stage = Path(temp) / "publication"
        stage.mkdir()
        audit_path = stage / "structured_analysis.jsonl"
        full_path = stage / "full_response_supervision.jsonl"
        distribution, reasons, coverage = Counter(), Counter(), defaultdict(Counter)
        completed = Counter()
        with (
            audit_path.open("w", encoding="utf-8") as audit,
            full_path.open("w", encoding="utf-8") as full,
            tqdm(total=len(selected), desc="Construct structured Thinking",
                 unit="decision", dynamic_ncols=True, disable=not progress) as bar,
        ):
            if progress:
                bar.set_postfix(constructed=0, requires_review=0, refresh=False)
            for row in selected:
                item = construct(row, labels[row["decision_id"]],
                                 snapshots.get((row["case_id"], row["decision_round"])),
                                 scene=scenes[row["scene_id"]])
                distribution[(row["source"], row["state_type"], item["status"])] += 1
                if item["status"] == "constructed":
                    diag = item["diagnostics"]
                    kind = row["state_type"]
                    coverage[kind]["rows_with_anchored_claims"] += bool(diag["anchored_claims"])
                    coverage[kind]["rows_with_emitted_claims"] += bool(diag["emitted_claims"])
                    coverage[kind]["rows_with_conflict_pairs"] += bool(diag["emitted_conflict_pairs"])
                    for metric in ("agreement_pairs", "shared_source_pairs", "dependency_links", "joint_witnesses"):
                        coverage[kind]["rows_with_" + metric] += bool(diag["emitted_" + metric])
                    for metric in ("direct_results", "literal_results", "historical_links", "historical_joints"):
                        coverage[kind]["rows_with_" + metric] += bool(diag["emitted_" + metric])
                    coverage[kind]["rows_with_any_explicit_evidence"] += bool(diag["emitted_claims"] or diag["emitted_direct_results"] or diag["emitted_agreement_pairs"] or diag["emitted_conflict_pairs"] or diag["emitted_historical_links"] or diag["emitted_historical_joints"] or diag["emitted_joint_witnesses"] or diag["emitted_dependency_links"] or diag["emitted_shared_source_pairs"])
                    coverage[kind]["rows_with_global_claims"] += bool(diag["global_claims_emitted"])
                    coverage[kind]["rows_with_task_requirements"] += diag["task_requirements"]
                    coverage[kind]["rows_with_task_progress"] += bool(diag["progress_statements"])
                    coverage[kind]["rows_with_repair_focus"] += bool(diag["repair_focus_statements"])
                    coverage[kind]["mixed_repair_progress"] += diag["mixed_repair_progress"]
                    thinking = item.pop("thinking")
                    coverage[kind]["thinking_chars"] += len(thinking)
                    full.write(json.dumps({
                        "schema": SCHEMA, "decision_id": row["decision_id"],
                        "scene_id": row["scene_id"], "source": row["source"],
                        "state_type": row["state_type"], "prompt": row["prompt"],
                        "target": {"thinking": thinking, "action": row["reference_action"]},
                    }, ensure_ascii=False) + "\n")
                else:
                    reasons[item["reason"]] += 1
                audit.write(json.dumps(item, ensure_ascii=False) + "\n")
                completed[item["status"]] += 1
                if progress:
                    bar.set_postfix(constructed=completed["constructed"],
                                    requires_review=completed["requires_review"], refresh=False)
                bar.update(1)
        constructed = sum(v for (_, _, status), v in distribution.items() if status == "constructed")
        hashes = {p.name: digest(p) for p in (audit_path, full_path)}
        report = {"schema": SCHEMA, "selected": len(selected),
                  "constructed": constructed, "requires_review": len(selected) - constructed,
                  "llm_calls": 0,
                  "distribution": [{"source": s, "state_type": k, "status": t, "count": n}
                                   for (s, k, t), n in sorted(distribution.items())],
                  "review_reasons": dict(reasons),
                  "coverage_by_state": {k: dict(v) for k, v in sorted(coverage.items())},
                  "file_sha256": hashes,
                  "limits": "Deterministic construction from reviewed action reasoning and conservative public claim anchors, not independently verified Thinking correctness. No hidden future values, training splits, tokenizer or live tools."}
        (stage / "manifest.json").write_text(json.dumps({**signature, "file_sha256": hashes}, indent=2) + "\n", encoding="utf-8")
        (stage / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise ValueError("analysis_output_already_exists")
        stage.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit-per-state", type=int)
    parser.add_argument("--no-progress", action="store_true", help="Disable stderr progress bars")
    args = parser.parse_args(argv)
    print(json.dumps(run(args.input_dir, args.output_dir,
                         limit_per_state=args.limit_per_state,
                         progress=not args.no_progress), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
