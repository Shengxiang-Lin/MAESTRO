"""Read-only comparison of independently published accepted witness catalogs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from environment.console import add_report_output, emit_report
from environment.evidence_intervention.scenario.contrast import CATALOG, ContrastIndex, load_catalog
from environment.persistence import file_digest


def audit(batch_dir):
    batch = Path(batch_dir)
    banks = {}
    for partition in ("goal_preserving", "goal_disrupting"):
        root = batch / partition
        signature = json.loads((root / "manifest.json").read_text())
        summary = json.loads((root / "summary.json").read_text())
        meta = summary.get("contrast_catalog")
        # Archived accepted catalogs retain their original summary contract.
        if meta is None:
            old = summary.get("goal_contrast") or {}
            meta = {"file": old.get("catalog"), "sha256": old.get("catalog_sha256")}
        path = root / CATALOG
        if meta.get("file") != CATALOG or meta.get("sha256") != file_digest(path):
            raise ValueError("contrast_catalog_checksum_mismatch:" + partition)
        raw = json.loads(path.read_text())
        if raw.get("stage") != "accepted" or raw.get("partition") != partition:
            raise ValueError("accepted_contrast_catalog_required:" + partition)
        peer = "goal_disrupting" if partition == "goal_preserving" else "goal_preserving"
        catalog, _ = load_catalog(path, input_sha256=signature["input_sha256"], partition=peer)
        if len(catalog["entries"]) != summary["main_training_turns"]:
            raise ValueError("contrast_catalog_publication_count_mismatch:" + partition)
        banks[partition] = catalog
    left, right = banks["goal_preserving"], banks["goal_disrupting"]
    if left["canonical_input_sha256"] != right["canonical_input_sha256"]:
        raise ValueError("contrast_catalog_canonical_bank_mismatch")
    rows = [{"contrast_case_id": e["case_id"], "question_id": e["scene_id"],
             "contrast_goal_id": e["goal_id"], "goal_partition": e["partition"],
             "contrast_descriptors": e["descriptors"]} for e in right["entries"]]
    report, pairs = ContrastIndex(left).pair(rows)
    return {"status": "done", "private_only": True, "stage": "accepted",
            "canonical_input_sha256": left["canonical_input_sha256"],
            "reference_partition": "goal_preserving", "compared_partition": "goal_disrupting",
            **report, "matched_pairs": pairs}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, required=True)
    add_report_output(parser)
    args = parser.parse_args(argv)
    emit_report("Goal Contrast", audit(args.batch_dir), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
