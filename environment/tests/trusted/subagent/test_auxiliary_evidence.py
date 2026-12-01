import unittest
from copy import deepcopy

from environment.trajectory_synthesis.subagent.auxiliary_evidence import (
    analyze_record_context, render_context_claim, visible_context_claims, validate_published_context,
)
from environment.evidence_intervention.inspection.visible_claim_extraction import extract_visible_claims


class AuxiliaryEvidenceTests(unittest.TestCase):
    def fixture(self):
        task = {"task_id": "p", "source_ids": ["ledger"], "outputs": {"typed_relation": ["event_id"]},
                "operator_chain": [{"op": "scan", "source_id": "ledger"},
                                   {"op": "filter_gte", "field": "event_year"}]}
        child = {"task_id": "q", "depends_on": ["p"], "input_schema": {"input_0": ["event_id"]}}
        atoms = {"ledger:F1": {"source_id": "ledger", "values": {"event_id": "EVT-1", "event_year": 2025, "event_name": "Concert"}},
                 "ledger:F2": {"source_id": "ledger", "values": {"event_id": "EVT-2", "event_year": 2024, "event_name": "Exhibition"}},
                 "ledger:F3": {"source_id": "ledger", "values": {"event_id": "EVT-3", "event_year": 2026, "description": "Hidden"}}}
        scene = {"question": "Find the identifier of the eligible event.",
                 "macro_graph": {"tasks": [task, child], "terminal_task_id": "q"},
                 "world": {"sources": {"ledger": {"observations": list(atoms.values())}}}}
        product = [{"values": {"event_id": "EVT-1"}, "source_fact_refs": ["ledger:F1"]}]
        steps = [{"operation": "scan", "source_id": "ledger", "supporting_fact_refs": ["ledger:F1", "ledger:F2"]},
                 {"operation": "project", "source_id": None, "supporting_fact_refs": ["ledger:F1"]}]
        return scene, task, product, steps, atoms

    def test_context_is_acquired_selected_and_not_a_handoff_field(self):
        args = self.fixture()
        before = deepcopy(args)
        result = analyze_record_context(*args)
        self.assertIn("description", result["direct_source_fields"])
        self.assertNotIn("description", result["acquired_fields"])
        self.assertIn("event_year", result["producer_constraint_fields"])
        claims = result["public_context_claims"]
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0]["attribute"], "event_name")
        self.assertEqual(claims[0]["value"], "Concert")
        self.assertEqual(result["context_candidates"][0]["acquired_alternative_count"], 1)
        self.assertEqual(args, before)
        clause = render_context_claim(claims[0])
        self.assertEqual(visible_context_claims(clause, "ledger"), claims)
        self.assertEqual(visible_context_claims(clause, "other"), [])
        public = {"macro_task_id": "p", "finish_result": {"status": "done", "result": "EVT-1", "summary": clause},
                  "record_context_claims": claims, "report_authoring": {"context_claims_published": 1}}
        validate_published_context(public, claims)
        extracted, _ = extract_visible_claims(public, output_fields=["event_id"], source_id="ledger")
        self.assertTrue(any(c["attribute"] == "event_name" and not c["declared_output_field"] for c in extracted))
        tampered = deepcopy(public)
        tampered["finish_result"]["summary"] = clause.replace("Concert", "Exhibition")
        with self.assertRaisesRegex(ValueError, "record_context_drift"):
            validate_published_context(tampered, claims)
        tampered["finish_result"]["summary"] = "Missing context"
        with self.assertRaisesRegex(ValueError, "record_context_drift"):
            validate_published_context(tampered, claims)

    def test_no_context_for_ambiguous_or_unacquired_record(self):
        args = self.fixture()
        args[3][0]["supporting_fact_refs"] = ["ledger:F2"]
        self.assertEqual(analyze_record_context(*args)["public_context_claims"], [])
        args = self.fixture()
        args[2].append(deepcopy(args[2][0]))
        self.assertEqual(analyze_record_context(*args)["public_context_claims"], [])
        args = self.fixture()
        args[0]["question"] = "What is the event name?"
        self.assertEqual(analyze_record_context(*args)["public_context_claims"], [])


    def test_audit_frozen_scene_cli_is_read_only(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from contextlib import redirect_stdout
        import io
        import json
        from environment.__main__ import main
        from environment.persistence import write_jsonl_atomic, file_digest
        from environment.tests.question_fixtures import current_scene
        from environment.trajectory_synthesis.subagent.realize import realize_scene
        scene = current_scene(0)
        before = deepcopy(scene)
        teacher = realize_scene(scene)["macro_tasks"]
        self.assertEqual(scene, before)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            scenes = root / "scenes.jsonl"
            reports = root / "subtasks.jsonl"
            output = root / "audit.json"
            write_jsonl_atomic(scenes, [scene])
            rows = []
            for record in teacher:
                row = deepcopy(record)
                claims = row.get("record_context_claims", [])
                row["report_authoring"] = {"status": "accepted"}
                row["finish_result"] = {"status": "done", "result": "Reviewed result",
                                        "summary": " ".join(render_context_claim(c) for c in claims)}
                rows.append(row)
            write_jsonl_atomic(reports, rows)
            inputs = {"scenes": file_digest(scenes), "reports": file_digest(reports)}
            args = ["audit-evidence-opportunities", "--scenes", str(scenes),
                    "--reports", str(reports), "--output", str(output)]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 0)
            data = json.loads(output.read_text())
            self.assertEqual(data["input_sha256"], inputs)
            self.assertEqual(data["counts"]["macros"], len(teacher))
            self.assertEqual(data["counts"]["reports_available"], len(teacher))
            self.assertEqual(data["counts"]["explicit_context_claims_already_visible"],
                             data["counts"]["proposed_context_claims"])
            self.assertEqual(file_digest(scenes), inputs["scenes"])
            self.assertEqual(file_digest(reports), inputs["reports"])
            with self.assertRaisesRegex(ValueError, "fresh_output"):
                main(args)
