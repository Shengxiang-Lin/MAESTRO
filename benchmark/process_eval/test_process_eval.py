import unittest

from benchmark.process_eval.__main__ import visible_history, validate_scores, parse_object, digest
from benchmark.process_eval.references import (
    source_passages, validate_reference, reference_identity, numeric_value,
)

class ProcessEvalTests(unittest.TestCase):
    def test_public_projection(self):
        history = visible_history({"trajectory": [
            {"action":"delegate_task","params":{"tasks":[{"task_instruction":"find date","model":"hidden"}]},
             "result":{"subtask_results":[{"finish_result":{"status":"done","result":"2025"},
             "trace_summary":"source A","trace":[{"secret":"private"}],"model":"hidden"}],
             "_internal_metadata":{"secret":"private"}}, "epistemic_state":{"secret":"private"},
             "raw_response": '{"action":"delegate_task","reasoning":"Check the date.","params":{"model":"hidden"}}'},
            {"action":"complete","params":{"answer":"2025"}}
        ]})
        self.assertEqual(history[0]["reports"][0]["finish_result"]["result"], "2025")
        self.assertEqual(history[0]["reasoning"], "Check the date.")
        self.assertNotIn("private", str(history))
        self.assertNotIn("hidden", str(history))
        self.assertEqual(history[1]["answer"], "2025")

    def test_private_thinking_not_projected(self):
        history = visible_history({"trajectory":[{"action":"complete","params":{"answer":"a"},
                    "raw_response":'<think>private</think>{"action":"complete","reasoning":"public"}'}]})
        self.assertNotIn("private", str(history))

    def source_fixture(self):
        return source_passages({
            "annotated_solution": "Find the founding year of the restaurant.",
            "sources_json": '[{"key_information":"Casa Rio was founded in 1946."}]',
        }, "omnigaia")

    def goal_fixture(self):
        return {"objective":"When was Casa Rio founded?", "expected_value":"1946",
                "value_type":"year", "unit":"", "evidence":[{"source_id":"S2","quote":"Casa Rio was founded in 1946."}]}

    def test_source_and_reference(self):
        passages = self.source_fixture()
        obj = {"subgoals":[self.goal_fixture()], "unverifiable":[{"source_id":"S1","reason":"Action-only passage"}]}
        ref = validate_reference(obj, passages, "omnigaia")
        self.assertEqual(ref["subgoals"][0]["expected_value"], "1946")
        self.assertEqual(ref["subgoals"][0]["evidence"][0]["source_path"], "sources_json[0]")
        self.assertEqual(validate_reference(ref, passages, "omnigaia"), ref)
        obj["subgoals"][0]["expected_value"] = "1947"
        with self.assertRaises(ValueError):
            validate_reference(obj, passages, "omnigaia")

    def test_reject_fabricated_quote_and_duplicate(self):
        g = self.goal_fixture()
        g["evidence"][0]["quote"] = "Casa Rio opened in 1946."
        with self.assertRaises(ValueError):
            validate_reference({"subgoals":[g],"unverifiable":[]}, self.source_fixture(), "omnigaia")
        with self.assertRaises(ValueError):
            validate_reference({"subgoals":[self.goal_fixture(),self.goal_fixture()],"unverifiable":[]}, self.source_fixture(), "omnigaia")

    def test_mm_checklist_coverage(self):
        passages = source_passages({"checklist": ["Casa Rio was founded in 1946.", "Find an unspecified date."]}, "mm_browsecomp")
        g = self.goal_fixture()
        g["evidence"][0]["source_id"] = "S1"
        with self.assertRaises(ValueError):
            validate_reference({"subgoals":[g],"unverifiable":[]}, passages, "mm_browsecomp")
        ref = validate_reference({"subgoals":[g],"unverifiable":[{"source_id":"S2","reason":"No reference value"}]}, passages, "mm_browsecomp")
        self.assertEqual(len(ref["unverifiable"]), 1)

    def test_cache_identity(self):
        payload = {"sources": self.source_fixture()}
        a = reference_identity(payload, {"model":"a"}, digest)
        self.assertNotEqual(a, reference_identity(payload, {"model":"b"}, digest))
        self.assertNotEqual(a, reference_identity({"sources":[]}, {"model":"a"}, digest))

    def judgment(self, value="1946"):
        return {"id":"G1","correctness":1,"grounding":1,"confirmation":1,
                "observed_value":value,"observed_unit":"","supporting_turns":[1],
                "confirmation_turns":[2],"conflicting_turns":[],"reason":"confirmed",
                "supporting_evidence":[{"turn":1,"field":"reports[0].finish_result.result","quote":value}],
                "confirmation_evidence":[{"turn":2,"field":"reasoning","quote":"Confirmed."}],
                "conflicting_evidence":[]}

    def test_valid_and_invalid_scores(self):
        goals = validate_reference({"subgoals":[self.goal_fixture()],"unverifiable":[{"source_id":"S1","reason":"Action-only passage"}]}, self.source_fixture(), "omnigaia")["subgoals"]
        history = [{"turn":1,"reports":[{"finish_result":{"result":"1946; 636300 hectares; 636170 hectares"}}]}, {"turn":2,"reasoning":"Confirmed."}, {"turn":3,"reasoning":"Conflicting value."}]
        row = self.judgment()
        self.assertEqual(validate_scores({"subgoal_results":[row]}, goals, history)[0]["score"], 1)
        row["supporting_evidence"][0]["turn"] = 4
        with self.assertRaises(ValueError):
            validate_scores({"subgoal_results":[row]}, goals, history)

    def test_numeric_mismatch_and_late_conflict(self):
        goals = [{"id":"G1","value_type":"number","expected_value":"636,170","unit":"hectares"}]
        history = [{"turn":1,"reports":[{"finish_result":{"result":"1946; 636300 hectares; 636170 hectares"}}]}, {"turn":2,"reasoning":"Confirmed."}, {"turn":3,"reasoning":"Conflicting value."}]
        row = self.judgment("636300")
        row["observed_unit"] = "hectares"
        row["supporting_evidence"][0]["quote"] = "636300 hectares"
        self.assertEqual(validate_scores({"subgoal_results":[row]}, goals, history)[0]["score"], 0)
        row["observed_value"] = "636170"
        row["supporting_evidence"][0]["quote"] = "636170 hectares"
        self.assertEqual(validate_scores({"subgoal_results":[row]}, goals, history)[0]["score"], 1)
        row["conflicting_evidence"] = [{"turn":3,"field":"reasoning","quote":"Conflicting value."}]
        self.assertEqual(validate_scores({"subgoal_results":[row]}, goals, history)[0]["score"], 0)

    def test_parse(self):
        self.assertEqual(parse_object('{"a":1}'), {"a":1})
        self.assertEqual(numeric_value("636,170"), numeric_value("636170"))
        with self.assertRaises(ValueError):
            numeric_value("636,170 hectares")

if __name__ == "__main__":
    unittest.main()
