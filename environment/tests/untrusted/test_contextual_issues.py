"""Exact public contextual records and single-attribute witness regressions."""
import unittest
from copy import deepcopy

from environment.trusted.subagent.catalog_context import (
    render_catalog, parse_catalog, validate_catalog_publication,
)
from environment.untrusted.inspection.contextual_issues import (
    contextual_issues, contextual_mutations, apply_contextual_mutation,
)


class ContextualWitnessTests(unittest.TestCase):
    def fixture(self):
        p = {"subject_field": "project_id", "subject": "P1", "source_fact_ref": "entity_index:F1",
             "values": {"catalog_section": "General catalog", "catalog_revision": 3,
                        "document_pages": 20, "indexed_pages": 12}, "reference_relations": []}
        c = {"subject_field": "project_id", "subject": "P1", "source_fact_ref": "project_ref:F1",
             "values": {"catalog_section": "General catalog", "catalog_revision": 6,
                        "document_pages": 15, "indexed_pages": 8},
             "reference_relations": [{"parent_source": "entity_index", "parent_fact_ref": "entity_index:F1",
                                     "referenced_revision": 3, "combined_indexed_pages": 20}]}
        def report(tid, row):
            return {"macro_task_id": tid, "finish_result": {"status": "done", "result": "unchanged goal result",
                        "summary": "Returned the requested identifier.\n" + render_catalog([row])},
                    "catalog_records": [row], "report_authoring": {"catalog_records_published": 1}}
        return {"p": report("p", p), "c": report("c", c)}, {"p": {"depends_on": []}, "c": {"depends_on": ["p"]}}

    def test_all_six_are_observable_and_do_not_modify_handoff(self):
        reports, tasks = self.fixture()
        self.assertEqual(contextual_issues(reports, tasks, "c"), [])
        variants = contextual_mutations(reports["c"])
        self.assertEqual({m["scenario"] for m in variants}, {"I1", "I2", "I3", "II1", "II2", "II3"})
        before = deepcopy(reports)
        for mutation in variants:
            changed = apply_contextual_mutation(reports["c"], mutation)
            self.assertEqual(changed["finish_result"]["result"], reports["c"]["finish_result"]["result"])
            self.assertEqual(changed["finish_result"]["status"], "done")
            branch = {**reports, "c": changed}
            issues = contextual_issues(branch, tasks, "c")
            self.assertEqual([x["issue_type"] for x in issues], [mutation["scenario"]])
            if mutation["scenario"].startswith("II"):
                self.assertEqual(contextual_issues({"c": changed}, tasks, "c"), [])
                self.assertEqual(issues[0]["parent_task_ids"], ["p"])
        self.assertEqual(reports, before)

    def test_publication_detects_missing_or_forged_context(self):
        reports, _ = self.fixture()
        c = reports["c"]
        validate_catalog_publication(c, c["catalog_records"])
        self.assertEqual(parse_catalog(c["finish_result"]["summary"])["records"], c["catalog_records"])
        bad = apply_contextual_mutation(c, contextual_mutations(c)[0])
        with self.assertRaisesRegex(ValueError, "catalog_context_drift"):
            validate_catalog_publication(bad, c["catalog_records"])
        bad["finish_result"]["summary"] = "Returned."
        with self.assertRaisesRegex(ValueError, "catalog_context_drift"):
            validate_catalog_publication(bad, c["catalog_records"])

    def test_reference_comparison_requires_same_scope_and_received_parent(self):
        reports, tasks = self.fixture()
        mutation = next(m for m in contextual_mutations(reports["c"]) if m["scenario"] == "II3")
        reports["c"] = apply_contextual_mutation(reports["c"], mutation)
        reports["p"]["finish_result"]["summary"] = reports["p"]["finish_result"]["summary"].replace('"subject":"P1"', '"subject":"P2"')
        self.assertEqual(contextual_issues(reports, tasks, "c"), [])
