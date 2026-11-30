import unittest
from benchmark.process_eval.__main__ import goal_list, visible_history, validate_scores, parse_object

class ProcessEvalTests(unittest.TestCase):
    def test_public_projection(self):
        history = visible_history({"trajectory": [
            {"action":"delegate_task","params":{"tasks":[{"task_instruction":"find date","model":"hidden"}]},
             "result":{"subtask_results":[{"finish_result":{"status":"done","result":"2025"},
             "trace_summary":"source A","trace":[{"secret":"private"}],"model":"hidden"}],
             "_internal_metadata":{"secret":"private"}}, "epistemic_state":{"secret":"private"}},
            {"action":"complete","params":{"answer":"2025"}}
        ]})
        self.assertEqual(history[0]["reports"][0]["finish_result"]["result"], "2025")
        self.assertNotIn("private", str(history))
        self.assertNotIn("hidden", str(history))
        self.assertEqual(history[1]["answer"], "2025")

    def test_valid_and_invalid_scores(self):
        goals = goal_list(["date is 2025"])
        history = [{"turn":1}]
        obj = {"subgoal_results":[{"id":"G1","score":1,"status":"achieved","supporting_turns":[1],"reason":"confirmed"}]}
        self.assertEqual(validate_scores(obj, goals, history)[0]["score"], 1)
        obj["subgoal_results"][0]["supporting_turns"] = [2]
        with self.assertRaises(ValueError):
            validate_scores(obj, goals, history)

    def test_reference_and_parse(self):
        self.assertEqual(goal_list('["a", "b"]')[1]["id"], "G2")
        with self.assertRaises(ValueError):
            goal_list(["a", "a"])
        self.assertEqual(parse_object('{"a":1}'), {"a":1})

if __name__ == "__main__":
    unittest.main()
