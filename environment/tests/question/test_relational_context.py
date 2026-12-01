"""Regression: relational context is frozen, executable and goal-invariant."""
import unittest
from copy import deepcopy

from environment.schema import digest
from environment.tests.question_fixtures import current_scene
from environment.task_construction.planning.task_plan import SALT, validate_spec
from environment.task_construction.planning.contextual_evidence import contextual_evidence_plan
from environment.task_construction.execution.contextual_evidence import (
    strip_context, acquired_context, audit_context_world,
)
from environment.task_construction.execution.program_ir import evaluate_program
from environment.task_construction.auditing.quality import compile_and_validate, validate_replay


class RelationalContextTests(unittest.TestCase):
    def test_frozen_context_preserves_program_and_all_handoffs(self):
        old = current_scene(0)
        spec = deepcopy(old["problem_spec"])
        spec["macro_plan"]["contextual_evidence_plan"] = contextual_evidence_plan(spec["macro_plan"])
        spec["knowledge_contract_hash"] = digest(spec["macro_plan"], spec["knowledge_witness"],
                                                 spec["seed"], spec["ordinal"], SALT)
        self.assertEqual(validate_spec(spec), [])
        scene = compile_and_validate(spec, old["question"])
        for field in ("gold_program", "macro_graph", "gold_answer", "gold_trace", "task_feedback", "public"):
            self.assertEqual(scene[field], old[field], field)
        self.assertEqual(strip_context(scene["world"]["sources"]), old["world"]["sources"])
        self.assertEqual(validate_replay(scene)["status"], "valid")
        audit = scene["difficulty_audit"]["contextual_evidence_audit"]
        self.assertTrue(audit["passed"])
        self.assertTrue(audit["goal_execution_invariant"])
        self.assertGreater(audit["selected_context_records"], 0)
        execution = evaluate_program(scene["gold_program"], sources=scene["world"]["sources"])
        records = acquired_context(scene, execution)
        for rec in records.values():
            self.assertTrue(all(c in rec["acquired"] for c in rec["selected"]))
        tampered = deepcopy(scene)
        obs = next(o for src in tampered["world"]["sources"].values() for o in src["observations"]
                   if o.get("contextual_records"))
        obs["contextual_records"][0]["values"]["indexed_pages"] = 999
        report = audit_context_world(spec, tampered["world"]["sources"])
        self.assertFalse(report["passed"])
        self.assertIn("context_local_record_contract", report["issues"])
        self.assertEqual(validate_replay(tampered)["status"], "invalid")

    def test_source_pairs_require_same_subject_and_exact_parent_reference(self):
        from environment.task_construction.execution.contextual_evidence import materialize_context
        plan = {"source_schemas": {"entity_index": {"project_id": "str"},
                                   "project_ref": {"project_id": "str"}},
                "macro_tasks": [{"macro_id": "M1", "source_scope": ["entity_index"], "depends_on": []},
                                {"macro_id": "M2", "source_scope": ["project_ref"], "depends_on": ["M1"]}]}
        plan["contextual_evidence_plan"] = contextual_evidence_plan(plan)
        spec = {"seed": 17, "ordinal": 1, "macro_plan": plan}
        def observation(sid, n, pid):
            return {"values": {"project_id": pid}, "fact_refs": [sid + ":F" + str(n)],
                    "evidence_origin_id": sid + ":origin" + str(n)}
        bank = {"entity_index": {"observations": [observation("entity_index", 1, "P1"),
                                                  observation("entity_index", 2, "P2"),
                                                  observation("entity_index", 3, "P2")]},
                "project_ref": {"observations": [observation("project_ref", 1, "P1"),
                                                 observation("project_ref", 2, "P2"),
                                                 observation("project_ref", 3, "P3")]}}
        before = deepcopy(bank)
        materialize_context(spec, bank)
        self.assertEqual(strip_context(bank), before)
        self.assertTrue(audit_context_world(spec, bank)["passed"])
        parent = bank["entity_index"]["observations"][0]["contextual_records"][0]
        child, ambiguous, absent = [o["contextual_records"][0] for o in bank["project_ref"]["observations"]]
        self.assertEqual(child["values"]["catalog_section"], parent["values"]["catalog_section"])
        rel = child["reference_relations"][0]
        self.assertEqual(rel["parent_fact_ref"], "entity_index:F1")
        self.assertEqual(rel["referenced_revision"], parent["values"]["catalog_revision"])
        self.assertEqual(rel["combined_indexed_pages"], parent["values"]["indexed_pages"] + child["values"]["indexed_pages"])
        self.assertEqual(ambiguous["reference_relations"], [])
        self.assertEqual(absent["reference_relations"], [])
        rel["parent_fact_ref"] = "entity_index:F2"
        self.assertFalse(audit_context_world(spec, bank)["passed"])


    def test_typed_frozen_scene_preserves_native_values_and_execution(self):
        from environment.task_construction.planning.contextual_evidence import typed_contextual_evidence_plan
        from environment import typed_evidence as typed
        old=current_scene(0)
        spec=deepcopy(old["problem_spec"])
        spec["macro_plan"]["contextual_evidence_plan"]=typed_contextual_evidence_plan(
            spec["macro_plan"],spec["seed"],spec["ordinal"])
        spec["knowledge_contract_hash"]=digest(spec["macro_plan"],spec["knowledge_witness"],
                                               spec["seed"],spec["ordinal"],SALT)
        self.assertEqual(validate_spec(spec),[])
        scene=compile_and_validate(spec,old["question"])
        for key in ("gold_program","macro_graph","gold_answer","gold_trace","task_feedback","public"):
            self.assertEqual(scene[key],old[key],key)
        self.assertEqual(strip_context(scene["world"]["sources"]),old["world"]["sources"])
        self.assertEqual(validate_replay(scene)["status"],"valid")
        audit=scene["difficulty_audit"]["contextual_evidence_audit"]
        self.assertTrue(audit["goal_execution_invariant"])
        self.assertTrue(audit["profile_counts"])
        for source in scene["world"]["sources"].values():
            for obs in source["observations"]:
                for record in obs.get("contextual_records",[]):
                    self.assertIn(record["profile"],typed.PROFILES)
                    for field in set(record["values"])&set(typed.NATIVE_TYPES):
                        self.assertEqual(record["values"][field],obs["values"][field])
