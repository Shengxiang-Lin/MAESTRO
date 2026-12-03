"""Offline cross-goal matching cannot create a label or an unseen field."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from environment.evidence_intervention.scenario.contrast import (
    ContrastIndex, descriptors, entry, load_catalog, make_catalog,
)


def candidate(i, partition, field="event_year", scene=None, goal=None, surface="summary"):
    return {"contrast_case_id": i, "question_id": scene or i,
            "contrast_goal_id": goal or i, "goal_partition": partition,
            "contrast_descriptors": [{"fields": [field], "scenario": "I2", "operation": "substitution",
                                      "kind": "intra_report_conflict", "scope": "intra_report",
                                      "relation": "contextual_I2", "surface": surface}]}


class GoalContrastTests(unittest.TestCase):
    def test_strong_attribute_semantic_and_one_to_one(self):
        left = [
            candidate("p1", "goal_preserving"),
            candidate("p2", "goal_preserving", field="event_status"),
            candidate("p3", "goal_preserving", field="project_name"),
        ]
        right = [
            candidate("d1", "goal_disrupting"),
            candidate("d2", "goal_disrupting", field="event_status", surface="report"),
            candidate("d3", "goal_disrupting", field="event_name"),
            candidate("d4", "goal_disrupting"),
        ]
        cat = make_catalog(left, input_sha256=["hash"], partition="goal_preserving", stage="accepted")
        index = ContrastIndex(cat)
        self.assertEqual([index.match(entry(r))[0] for r in right], [0, 1, 2, 0])
        report, pairs = index.pair(right)
        self.assertEqual(report["by_level"], {"strong": 1, "attribute": 1, "semantic": 1})
        self.assertEqual(report["same_field_pairs"], 2)
        self.assertEqual(report["unmatched_rows"], 1)
        self.assertEqual(len({p["reference_case_id"] for p in pairs}), 3)
        self.assertEqual(index.pair(list(reversed(right))), (report, pairs))
        self.assertIsNone(index.match(entry(candidate("d", "goal_disrupting", scene="p1"))))
        self.assertIsNone(index.match(entry(candidate("d", "goal_disrupting", goal="p1"))))
        self.assertIsNone(index.match(entry(candidate("d", "goal_preserving"))))
        self.assertIsNone(index.match(entry(candidate("d", "goal_disrupting", field="unknown_field"))))

    def test_catalog_rejects_wrong_bank_or_partition(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "catalog.json"
            catalog = make_catalog([candidate("p", "goal_preserving")], input_sha256=["same"],
                                   partition="goal_preserving", stage="eligible")
            path.write_text(json.dumps(catalog))
            loaded, digest = load_catalog(path, input_sha256=["same"], partition="goal_disrupting")
            self.assertEqual(loaded, catalog)
            self.assertEqual(len(digest), 64)
            for kwargs in ({"input_sha256": ["other"], "partition": "goal_disrupting"},
                           {"input_sha256": ["same"], "partition": "goal_preserving"}):
                with self.assertRaisesRegex(ValueError, "opposite_partition"):
                    load_catalog(path, **kwargs)

    def test_field_descriptors_are_visible_and_scenario_bound(self):
        realized = {"scenario_id": "I2", "witness_scope": "intra_report"}
        perturbation = {"operation": "substitution", "surface": "summary"}
        issue = {"kind": "intra_report_conflict", "issue_type": "I2",
                 "contextual_issue": {"field": "event_year", "affected_fields": ["event_year", "event_id"],
                                      "issue_type": "I2"}}
        d = descriptors([issue], [], realized, perturbation)
        self.assertEqual(d[0]["fields"], ["event_year"])
        self.assertEqual(descriptors([dict(issue, issue_type="I3")], [], realized, perturbation), [])
        self.assertEqual(descriptors([{"kind": "intra_report_conflict", "issue_type": "I2",
                                       "evidence": "A task asks for event_id"}], [], realized, perturbation), [])
        self.assertEqual(descriptors([{"kind": "intra_report_conflict", "issue_type": "I2",
             "evidence": "The returned Result and Summary explicitly disagree about event year for EVT-123: Result states 2024, Summary states 2025."}],
             [], realized, perturbation)[0]["fields"], ["event_year"])
