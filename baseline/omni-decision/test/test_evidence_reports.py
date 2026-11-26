import unittest
from evidence_reports import tool_observations, review_batches, planner_report_metadata, source_spans, numbered_reports


class ObservationTests(unittest.TestCase):
    def test_real_o1_trace_observations_and_tool_params(self):
        sub = {"trace":[
            {"observation":{"question":"not evidence","expected_answer":"NEVER"},
             "action":{"action":"GoogleSearchAction","params":{"query":"width"}}},
            {"observation":{"action":"GoogleSearchAction","success":True,
                            "output":{"answer":"68 mm","url":"https://example.org"}},
             "action":{"action":"finish","params":{"result":"60"}}}]}
        sources = tool_observations(sub,"r1.1")
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["params"], {"query":"width"})
        self.assertIn("68 mm", sources[0]["text"])
        self.assertNotIn("NEVER", sources[0]["text"])
        self.assertNotIn("60", sources[0]["text"])

    def test_long_observation_is_split_without_losing_source_text(self):
        text = "evidence\n" * 5000
        sources = tool_observations({"trace":[{"observation":{
            "action":"browse","success":True,"output":text}}]},"r1.1")
        windows = list(review_batches([{"id":"r1.1","observations":sources}]))
        self.assertEqual("".join(o["text"] for w in windows for r in w
                                 for o in r["observations"]), text)
        self.assertEqual(len({o["id"] for o in sources}), len(sources))
        self.assertEqual(len(windows), 1)

    def test_joint_review_keeps_same_round_reports_together(self):
        a = {"id":"r1.1","result":"A","summary":"first"}
        b = {"id":"r1.2","result":"B","summary":"second"}
        self.assertEqual(list(review_batches([a, b])), [[a, b]])

    def test_span_roundtrip(self):
        text = "First sentence.  Second sentence.\n\n" + "z" * 1601
        spans = source_spans(text)
        self.assertEqual("".join(spans.values()), text)
        self.assertTrue(all(len(s) <= 800 for s in spans.values()))
        wire = numbered_reports([{"id":"r1","observations":[{"id":"o1","text":text}]}])
        self.assertNotIn("text", wire[0]["observations"][0])
        self.assertEqual(wire[0]["observations"][0]["spans"], spans)

    def test_planner_does_not_receive_raw_reports_or_sources(self):
        self.assertEqual(planner_report_metadata({"id":"r1","task":"date","status":"done",
                                         "result":"guess","observations":["raw"]}),
                         {"id":"r1","task":"date","status":"done"})


if __name__ == "__main__":
    unittest.main()
