"""Offline WorkProduct consistency audit; never send private products to Judge."""
from collections import Counter
from environment.data_export.evidence_context import verify, TRUSTED, UNTRUSTED
from environment.data_export.source_io import read_jsonl
from environment.data_export.identity import decision_id_prefix


def audit_workproducts(source, manifest, rows):
    meta = verify(source, manifest)
    scenes = {s["task_id"]: s for s in read_jsonl(source / "private/scenes.jsonl")}
    tasks = {(sid, t["task_id"]): t for sid, scene in scenes.items()
             for t in scene["macro_graph"]["tasks"]}
    trusted = {}
    for item in read_jsonl(source / TRUSTED):
        key = (item["scene_task_id"], item["macro_task_id"])
        task = tasks[key]
        fields = task.get("outputs", {}).get("typed_relation", [])
        if (item["output_schema"] != fields or item["depends_on"] != task.get("depends_on", [])
                or item["authorized_source_ids"] != task.get("source_ids", [])):
            raise ValueError("trusted workproduct contract mismatch")
        trusted[key] = item
    if set(trusted) != set(tasks):
        raise ValueError("incomplete trusted workproduct bank")
    snapshots = {(s["round_sample_id"], s["main_can_act_from_round"]): s
                 for s in read_jsonl(source / "private/claim_state_supervision.jsonl")}
    products = {p["decision_id"]: p for p in read_jsonl(source / UNTRUSTED)}
    stats = Counter()
    for split, subset in rows.items():
        for row in subset:
            info = row["extra_info"]
            if info["decision_id"].startswith(decision_id_prefix("goal_preserving")) and info["decision_id"] not in products:
                # Benign interventions preserve executed WorkProducts; the
                # exporter verified the edited delivery and replayed its state.
                # Do not fabricate a fault attempt for a truthful report.
                if (info["case_id"], info["step_index"]) not in snapshots:
                    raise ValueError("benign workproduct claim snapshot missing")
                stats["goal_preserving_decisions"] += 1
                continue
            product = products[info["decision_id"]]
            if (product["scene_id"], product["case_id"], product["decision_round"]) != (
                    info["scene_id"], info["case_id"], info["step_index"]):
                raise ValueError("workproduct decision identity mismatch")
            task = tasks[(product["scene_id"], product["macro_task_id"])]
            parents = product["used_parent_versions"]
            if (type(product["attempt_version"]) is not int or product["attempt_version"] < 1
                    or not isinstance(parents, dict)
                    or any(k not in task.get("depends_on", []) or type(v) is not int or v < 1
                           for k, v in parents.items())):
                raise ValueError("invalid workproduct dependency/version contract")
            available, missing = set(product["available_fields"]), set(product["missing_fields"])
            fields = set(task.get("outputs", {}).get("typed_relation", []))
            # Partial delivery uses a sentinel for omitted rows, not a schema field.
            missing_fields = missing - ({"remaining_rows"} if product.get("status") == "partial" else set())
            if available & missing or not (available | missing_fields) <= fields:
                raise ValueError("invalid workproduct field contract")
            values = [item["values"] for item in product["rows"]]
            if any(not isinstance(value, dict) for value in values):
                raise ValueError("invalid typed workproduct row")
            if not available <= {field for value in values for field in value}:
                raise ValueError("workproduct available field lacks a row")
            snapshot = snapshots[(info["case_id"], info["step_index"])]
            claims = [c for c in snapshot["claim_nodes"]
                      if c.get("report_task_id") == product["macro_task_id"]
                      and c.get("observed_in_round") == product["observed_round"]]
            # Report text can intentionally differ from the simulated product.
            # Absence/mismatch is diagnostic only, never a policy fault label.
            delivered = {c.get("original_field", c.get("attribute")) for c in claims}
            stats["selected_attempts"] += 1
            stats["split_" + split] += 1
            stats["with_parent_versions"] += bool(parents)
            stats["with_missing_fields"] += bool(missing)
            stats["with_public_claims"] += bool(claims)
            stats["missing_field_mentioned_in_claims"] += bool(missing & delivered)
            stats["available_fields_without_parsed_claim"] += bool(available - delivered)
    return {"source_file_sha256": meta["file_sha256"],
            "trusted_contracts_verified": len(trusted), "counts": dict(stats),
            "use": "offline_contract_audit_only; no private values or fault identities in Judge"}
