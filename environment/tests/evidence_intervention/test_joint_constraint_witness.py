import unittest
from environment.evidence_intervention.inspection.joint_constraints import (
    candidate_sets, constraint_witness, violation, member_variants,
)
from environment.tests.task_fixtures import current_scene
from environment.evidence_intervention.runtime.faults import run_attempt
from environment.task_construction.execution.program_ir import relation_rows
from environment.evidence_intervention.runtime.atomic_faults import AtomicFault
from environment.evidence_intervention.reporting.surface import render_records


class JointConstraintTests(unittest.TestCase):
    def test_native_candidate_substitution_and_public_only_witness(self):
        scene = current_scene(0, relation_profile="joint_candidates")
        tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
        from environment.evidence_intervention.inspection.joint_constraints import candidate_group
        group = candidate_group(scene, tasks)
        self.assertEqual(len(group), 3)
        reports, products, sources_by_task = {}, {}, {}
        for tid in group:
            task = tasks[tid]
            sources = {sid: scene["world"]["sources"][sid] for sid in task["source_ids"]}
            sources_by_task[tid] = sources
            clean, _ = run_attempt(task, parents=[], sources=sources)
            products[tid] = clean
            reports[tid] = {"task_instruction": "Return all matching dossier identifiers",
                            "finish_result": {"status": "done",
                                              "result": render_records(relation_rows(clean))}}
        sets = candidate_sets(scene, tasks, reports)
        self.assertIsNone(violation(sets))
        tid = group[0]
        self.assertIsNone(constraint_witness(scene, tid, tasks, reports))
        clean = products[tid]
        outcomes = set()
        for i, _ in enumerate(member_variants(clean, sources_by_task[tid])):
            mutated, _ = run_attempt(tasks[tid], parents=[], sources=sources_by_task[tid],
                fault=AtomicFault("candidate_membership_substitution", tid, 1,
                                  variant_index=i).as_legacy_fault())
            old, new = relation_rows(clean), relation_rows(mutated)
            self.assertEqual(len(old), len(new))
            self.assertEqual(sum(a != b for a, b in zip(old, new)), 1)
            changed = dict(reports)
            changed[tid] = {**reports[tid], "finish_result": {"status": "done",
                                "result": render_records(new)}}
            witness = constraint_witness(scene, tid, tasks, changed)
            if witness:
                outcomes.add(witness["constraint_outcome"])
                for peer in group:
                    other = constraint_witness(scene, peer, tasks, changed)
                    self.assertEqual(other["evidence"], witness["evidence"])
                missing = dict(changed)
                missing.pop(group[1])
                self.assertIsNone(constraint_witness(scene, tid, tasks, missing))
        self.assertEqual(outcomes, {"empty", "non_unique"})


if __name__ == "__main__":
    unittest.main()
