"""Private evidence export must never replace public reports or accept a wrong branch."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from environment.data_export.evidence_context import collect, publish, verify
from environment.data_export.source_io import digest
from environment.trajectory_synthesis.main.trajectory_builder import clean_reference_identity
from environment.trajectory_synthesis.subagent.report.surface import reviewed_public_view


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")


class EvidenceContextTests(unittest.TestCase):
    def test_exact_private_products_and_tamper_rejection(self):
        scene={"task_id":"s","world":{},"macro_graph":{
            "tasks":[{"task_id":"m","depends_on":[],"source_ids":["src"],
                      "outputs":{"typed_relation":["answer"]}}],
            "reference_waves":[["m"]]}}
        report={"scene_task_id":"s","macro_task_id":"m","depends_on":[],
                "authorized_source_ids":["src"],"output_schema":["answer"],
                "answer":[{"answer":3}],
                "answer_with_provenance":[{"values":{"answer":3},"source_fact_refs":["src:F1"]}],
                "finish_result":{"status":"done","result":"3","summary":"This macro returned 3."},
                "report_authoring":{"status":"accepted"}}
        reviewed=reviewed_public_view(report)
        ref=clean_reference_identity(scene,{"m":reviewed})["clean_reference_id"]
        clean={"clean_reference_id":ref,"trajectory":[{"attempt":1,"action":"delegate_task",
                "result":{"subtask_results":[{"finish_result":reviewed["finish_result"]}]}}]}
        branch={"trajectory":[]}
        event={"task_id":"m","actual_execution_round":1,"kind":"wrong_value"}
        cases=[{"source":"canonical","scene_id":"s","case_id":"s-clean","clean_reference_id":ref,"clean":clean},
               {"source":"goal_disrupting","scene_id":"s","case_id":"f","clean_reference_id":ref,
                "intervention":{"episode":branch},"fault":{"applied_events":[event]}}]
        decisions=[{"scene_id":"s","source":"canonical","case_id":"s-clean","decision_id":"c","decision_round":1},
                   {"scene_id":"s","source":"goal_disrupting","case_id":"f","decision_id":"u","decision_round":2}]
        journal={"round_sample_id":"f","status":"single_turn_accepted","episode":branch,
                 "private_audit":{"fault_events_applied":[event],"runtime":{"attempt_versions":{
                     "m":[{"version":1,"status":"done","used_parent_versions":{},
                           "runtime":{},"rows":[{"values":{"answer":4},"source_fact_refs":["src:F1"]}]}]}}}}
        with TemporaryDirectory() as tmp:
            root=Path(tmp); reports=root/"reports.jsonl"; stage4=root/"goal_disrupting"
            write(reports,[report]); write(stage4/"round_index.jsonl",[{"round_sample_id":"f"}])
            (stage4/"manifest.json").write_text(json.dumps({"input_sha256":["scene",digest(reports)]}))
            jp=stage4/"journal/000000.json"; jp.parent.mkdir()
            jp.write_text(json.dumps(journal))
            manifest={}
            write(root/"decisions.jsonl",decisions)
            write(root/"cases.jsonl",cases)
            publish(root,scenes={"s":scene},cases=cases,decisions=decisions,
                    reports_path=reports,goal_disrupting_dir=stage4,manifest=manifest)
            self.assertEqual(verify(root,manifest)["untrusted_attempts"],1)
            self.assertEqual(report["finish_result"]["summary"],"This macro returned 3.")
            # Independent banks can publish different fault variants at the
            # very same candidate slot. Read each journal by its local ID.
            from environment.data_export.goal_partition import qualify_preserving_export
            from copy import deepcopy
            preserving = root / "goal_preserving"
            second = deepcopy(journal)
            second["episode"] = {"trajectory": ["other"]}
            second["private_audit"]["runtime"]["attempt_versions"]["m"][0]["rows"][0]["values"]["answer"] = 5
            write(preserving / "round_index.jsonl", [{"round_sample_id": "f"}])
            (preserving / "manifest.json").write_text(json.dumps({"input_sha256": ["scene", digest(reports)]}))
            second_path = preserving / "journal/000000.json"
            second_path.parent.mkdir()
            second_path.write_text(json.dumps(second))
            other_case = {**cases[1], "source": "goal_preserving",
                          "intervention": {"episode": second["episode"]},
                          "fault": {"atoms": ["example"], "applied_events": [event]}}
            other_decision = {**decisions[1], "source": "goal_preserving", "decision_id": "b"}
            qualified_cases, qualified_decisions, _, _ = qualify_preserving_export(
                [other_case], [other_decision], [], [])
            _, products = collect({"s": scene}, cases + qualified_cases,
                                  decisions + qualified_decisions, reports, stage4,
                                  goal_preserving_dir=preserving)
            self.assertEqual({p["case_id"]: p["rows"][0]["values"]["answer"] for p in products},
                             {"f": 4, "goal_preserving:f": 5})
            self.assertEqual({p["decision_id"] for p in products}, {"u", "b"})
            journal["episode"]={"trajectory":["changed"]}
            jp.write_text(json.dumps(journal))
            with self.assertRaisesRegex(ValueError,"publication_mismatch"):
                collect({"s":scene},cases,decisions,reports,stage4)
            (root/"private/trusted_evidence.jsonl").write_text("tampered")
            with self.assertRaisesRegex(ValueError,"checksum_changed"):
                verify(root,manifest)
