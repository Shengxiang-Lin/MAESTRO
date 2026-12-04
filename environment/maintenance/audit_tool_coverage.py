"""Audit actual assigned tools in Unified, sampled SFT and effective SFT."""
import argparse
import json
from pathlib import Path
from hashlib import sha256

from environment.persistence import read_jsonl
from environment.tool_coverage import canonical_tool_coverage, row_tool_coverage


def audit(unified, sft_dir=None, length_report=None):
    unified = Path(unified)
    report = {"unified": canonical_tool_coverage(
        read_jsonl(unified / "private/scenes.jsonl"), read_jsonl(unified / "decisions.jsonl"))}
    if length_report is not None and sft_dir is None:
        raise ValueError("length_report_requires_sft_dir")
    if sft_dir is not None:
        from train_maestro.evidence.data import verify_dataset
        sft = Path(sft_dir)
        verify_dataset(sft)
        report["sft"] = {}
        rows = {}
        for split in ("train", "val", "test"):
            rows[split] = read_jsonl(sft / (split + ".jsonl"))
            report["sft"][split] = row_tool_coverage(rows[split], action_key="action")
        if length_report is not None:
            selection = json.loads(Path(length_report).read_text())["splits"]
            report["effective_sft"] = {}
            for split, bank in rows.items():
                info = selection[split]
                ids = {r["decision_id"] for r in bank}
                excluded = {r["decision_id"] for r in info["excluded"]}
                if not excluded <= ids or len(bank) != info["original_samples"]:
                    raise ValueError("length_report_dataset_mismatch:" + split)
                retained = [r for r in bank if r["decision_id"] not in excluded]
                digest = sha256(json.dumps([r["decision_id"] for r in retained],
                                ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
                if len(retained) != info["retained_samples"] or digest != info["selected_ids_sha256"]:
                    raise ValueError("length_report_selection_mismatch:" + split)
                report["effective_sft"][split] = row_tool_coverage(retained, action_key="action")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--sft-dir", type=Path)
    parser.add_argument("--length-report", type=Path)
    parser.add_argument("--output", type=Path, help="Save full JSON and print compact summary")
    args = parser.parse_args(argv)
    from environment.console import emit_report
    emit_report("Tool Coverage", audit(args.input_dir, args.sft_dir, args.length_report), args.output)


if __name__ == "__main__":
    main()
