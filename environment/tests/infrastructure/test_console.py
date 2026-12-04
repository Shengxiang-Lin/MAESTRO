"""Terminal summaries are compact and do not confuse capacity with publication."""
import io
import unittest
from contextlib import redirect_stdout

from environment.console import TASK, TRAJECTORY, INTERVENTION, announce, summarize


class ConsoleTests(unittest.TestCase):
    def render(self, phase, summary):
        buf = io.StringIO()
        with redirect_stdout(buf):
            announce(phase, config="config.yaml", output="batch")
            summarize(phase, summary, "batch/summary.json")
        return buf.getvalue()

    def test_task_and_canonical_counts(self):
        out = self.render(TASK, {"status":"done","requested":50,"accepted":46,"rejected":4,
                                 "quality":{"replay_pass":46,"replay_fail":0}})
        self.assertIn("requested=50 | accepted=46 | rejected=4",out)
        self.assertIn("pass=46 | fail=0",out)
        out = self.render(TRAJECTORY,{"status":"partial","main_accepted_scenes":43,
                                      "subagent_accepted_scenes":44})
        self.assertIn("PARTIAL",out)
        self.assertIn("subagent=44 | canonical=43",out)

    def test_capacity_is_not_publication(self):
        result={"status":"done","mode":"capacity_only","input_scenes":43,
                "candidate_trials":13208,"main_training_turns":0,
                "capacity":{"unique_visible_candidates":1250,"capped_capacity":725,
                            "target":250,"structural_target_gap":0,
                            "eligible_by_scenario":{"I1":282,"II3":138}}}
        out=self.render(INTERVENTION+" / Goal-preserving",result)
        self.assertIn("CAPACITY ONLY",out)
        self.assertIn("capped=725",out)
        self.assertIn("II3=138",out)
        self.assertNotIn("Publication",out)
        self.assertNotIn("decisions=0",out)
        self.assertIn("batch/summary.json",out)

    def test_published_decisions_are_distinct_from_eligible(self):
        out=self.render(INTERVENTION+" / Goal-disrupting",
                        {"status":"done","mode":"llm","main_training_turns":237,
                         "capacity":{"target":250,"capped_capacity":725,"target_gap":13,
                                     "review_attempts":266},
                         "published_scenario_types":{"I1":40,"II1":28}})
        self.assertIn("decisions=237",out)
        self.assertIn("target_gap=13",out)
        self.assertIn("review_attempts=266",out)
        self.assertNotIn("CAPACITY ONLY",out)

    def test_report_summary_does_not_mutate_or_dump_full_json(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from environment.console import emit_report
        report = {
            "status": "fail", "errors": ["target_gap"], "quality_warnings": ["review"],
            "limits": "LONG PRIVATE REPORT DESCRIPTION",
            "accepted_questions": 49, "trusted_scenes": 43,
            "thinking_status_counts": {"constructed": 1354, "requires_review": 2},
            "execution_coverage": {"canonical_dispatch_mismatch_count": 0},
        }
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "acceptance.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                emit_report("Batch Acceptance", report, target)
            self.assertEqual(json.loads(target.read_text()), report)
            output = buf.getvalue()
            self.assertIn("FAIL", output)
            self.assertIn("target_gap", output)
            self.assertIn("WARNING", output)
            self.assertIn("constructed=1,354", output)
            self.assertNotIn(report["limits"], output)
            buf = io.StringIO()
            with redirect_stdout(buf):
                emit_report("Batch Acceptance", report)
            self.assertEqual(json.loads(buf.getvalue()), report)

    def test_export_summary_omits_hashes(self):
        from environment.console import report_summary
        buf = io.StringIO()
        with redirect_stdout(buf):
            report_summary("Unified Export", {"scene_count": 43, "decision_count": 1356,
                           "base_file_sha256": {"decisions.jsonl": "privatehash"}}, "manifest.json")
        self.assertIn("decisions=1,356", buf.getvalue())
        self.assertNotIn("privatehash", buf.getvalue())
