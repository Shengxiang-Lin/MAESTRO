import unittest
from ledger import EvidenceLedger


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.l = EvidenceLedger()
        self.l.add_needs([{"id":"n1","description":"brand"},
                          {"id":"n2","description":"year","depends_on":["n1"]}])

    def apply(self, rid, val, key="n1", label="sufficient", reason=""):
        self.l.apply({"updates":[{"need_id":key,"report_id":rid,
            "value":val,"quote":val,"verdict":label,"reason":reason}]},
            [{"id":rid,"result":val}])

    def test_open_need_revision_removes_only_spurious_dependencies(self):
        self.l.revise_needs([
            {"need_id":"n1","kind":"supplementary","reason":"Optional background"},
            {"need_id":"n2","depends_on":[],"reason":"Independently supported value"}])
        self.assertEqual(self.l.needs["n2"]["depends_on"], [])
        self.assertFalse(self.l.needs["n1"]["blocking"])
        self.apply("r1","1948","n2")
        self.assertTrue(self.l.ready())

    def test_revision_cannot_drop_live_prerequisite_or_rewrite_fact(self):
        with self.assertRaises(ValueError):
            self.l.revise_needs([{"need_id":"n1","kind":"supplementary","reason":"bad"}])
        self.apply("r1","A")
        with self.assertRaises(ValueError):
            self.l.revise_needs([{"need_id":"n1","kind":"supplementary","reason":"bad"}])

    def test_latest_partial_reason_visible_without_raw_source(self):
        self.apply("r1","unknown",label="partial",reason="Required source not retrieved")
        digest = self.l.control_view()["latest_judgments"]["n1"]
        self.assertEqual(digest["reason"], "Required source not retrieved")
        self.assertEqual(digest["state"], "partial")

    def test_conflict_resolution(self):
        self.apply("r1","Toyota")
        self.apply("r2","1937","n2")
        self.assertTrue(self.l.ready())
        self.apply("r3","Honda")
        self.assertFalse(self.l.ready())
        self.assertFalse(self.l.usable("n2"))
        self.apply("r4","Honda",label="resolve",reason="clear emblem")
        self.assertFalse(self.l.ready())
        self.apply("r5","1948","n2")
        self.assertTrue(self.l.ready())

    def test_partial(self):
        self.apply("r1","maybe",label="partial")
        self.assertFalse(self.l.usable("n1"))

    def test_unknown_report(self):
        with self.assertRaises(ValueError):
            self.l.apply({"updates":[{"need_id":"n1","report_id":"future",
                "value":"x","quote":"x","verdict":"sufficient"}]}, [])
        self.assertFalse(self.l.usable("n1"))

    def test_unsupported_quote(self):
        self.l.apply({"updates":[{"need_id":"n1","report_id":"r1",
            "value":"x","quote":"x","verdict":"sufficient"}]},
            [{"id":"r1","result":"y"}])
        self.assertFalse(self.l.usable("n1"))

    def test_reopen_and_snapshot(self):
        self.apply("r1","A")
        self.apply("r2","B","n2")
        snapshot = self.l.view()
        snapshot["facts"]["n1"]["value"] = "C"
        self.assertTrue(self.l.ready())
        self.l.reopen(["n1"],"insufficient")
        self.assertFalse(self.l.ready())

    def test_required_fact_and_computation_cannot_be_optional_by_accident(self):
        self.l.add_needs([{"id":"n3","description":"final computation",
                           "blocking":False,"kind":"computation","depends_on":["n2"]}])
        self.apply("r1","A")
        self.apply("r2","1994","n2")
        self.assertFalse(self.l.ready())
        self.apply("r3","42","n3")
        self.assertTrue(self.l.ready())

    def test_explicit_supplementary_need_can_remain_open(self):
        self.l.add_needs([{"id":"n3","description":"background",
                           "blocking":False,"kind":"supplementary"}])
        self.apply("r1","A")
        self.apply("r2","1994","n2")
        self.assertTrue(self.l.ready())

    def test_pending_requires_fresh_critic_after_prerequisite_closes(self):
        self.apply("r1","1994","n2")
        self.apply("r2","A")
        self.assertFalse(self.l.usable("n2"))
        self.assertEqual(len(self.l.pending_candidates()), 1)
        self.l.recheck({"rechecks":[{"evidence_id":"e1","verdict":"sufficient",
                                      "reason":"Year belongs to confirmed entity A"}]})
        self.assertTrue(self.l.ready())
        self.assertEqual(self.l.facts["n2"]["dependencies"], {"n1":"a"})

    def test_pending_wrong_entity_is_not_promoted(self):
        self.apply("r1","1994","n2")
        self.apply("r2","B")
        self.l.recheck({"rechecks":[{"evidence_id":"e1","verdict":"partial",
                                      "reason":"Year refers to A, not B"}]})
        self.assertFalse(self.l.usable("n2"))
        self.assertEqual(self.l.pending_candidates(), [])

    def test_pending_preserves_entity_context_but_planner_does_not_see_it(self):
        self.l.apply({"updates":[{"need_id":"n2","report_id":"r1","value":"1994",
                                  "quote":"1994","verdict":"sufficient"}]},
                     [{"id":"r1","result":"Book B was published in 1994"}])
        self.apply("r2","Book A")
        candidate = self.l.pending_candidates()[0]
        self.assertIn("Book B", candidate["source_context"])
        self.assertNotIn("Book B", str(self.l.control_view()))
        self.l.recheck({"rechecks":[{"evidence_id":"e1","verdict":"partial",
                                      "reason":"Original source describes Book B, not Book A"}]})
        self.assertFalse(self.l.usable("n2"))
        self.assertNotIn("source_context", self.l.evidence[0])

    def test_dependent_conflict_is_retired_when_entity_changes(self):
        self.apply("r1","Book A")
        self.apply("r2","1994","n2")
        self.apply("r3","1995","n2")
        self.assertIn("n2", self.l.conflicts)
        self.apply("r4","Book B")
        self.apply("r5","Book B",label="resolve",reason="Image confirms B")
        self.assertNotIn("n2", self.l.conflicts)
        self.assertFalse(self.l.usable("n2"))
        self.apply("r6","2001","n2")
        self.assertTrue(self.l.ready())
        self.assertEqual(self.l.facts["n2"]["dependencies"], {"n1":"book b"})

    def test_recheck_omissions_remain_pending_and_unknown_is_atomic(self):
        self.apply("r1","1994","n2")
        self.apply("r2","A")
        before = self.l.view()
        self.l.recheck({"rechecks":[]})
        self.assertEqual(before, self.l.view())
        with self.assertRaises(ValueError):
            self.l.recheck({"rechecks":[{"evidence_id":"unknown","verdict":"sufficient","reason":"x"}]})
        self.assertEqual(before, self.l.view())

    def test_reopened_evidence_does_not_automatically_restore_fact(self):
        self.apply("r1","1994","n2")
        self.l.reopen(["n2"], "insufficient source")
        self.apply("r2","A")
        self.assertEqual(self.l.pending_candidates(), [])
        self.assertFalse(self.l.usable("n2"))

    def test_returning_to_previous_entity_does_not_revive_disputed_fact(self):
        self.apply("r1","Book A")
        self.apply("r2","1994","n2")
        self.apply("r3","1995","n2")
        self.apply("r4","Book B")
        self.apply("r5","Book B",label="resolve",reason="Image confirms B")
        self.apply("r6","Book A")
        self.apply("r7","Book A",label="resolve",reason="Original image confirms A")
        self.assertFalse(self.l.usable("n2"))
        self.assertFalse(self.l.ready())

    def test_raw_source_required_and_summary_is_not_evidence(self):
        report = {"id":"r1","result":"60 mm","trace_summary":"60 mm",
                  "observations":[{"id":"r1:o1:1","text":"Width: 68 mm",
                                    "success":True,"tool":"search"}]}
        update = {"need_id":"n1","report_id":"r1","source_id":"r1:o1:1",
                  "value":"60 mm","quote":"60 mm","verdict":"sufficient"}
        self.l.apply({"updates":[update]}, [report])
        self.assertFalse(self.l.usable("n1"))
        update.update(value="68 mm",quote="68 mm")
        self.l.apply({"updates":[update]}, [report])
        self.assertTrue(self.l.usable("n1"))
        self.assertEqual(self.l.evidence[-1]["source"]["id"], "r1:o1:1")

    def test_failed_tool_cannot_supply_sufficient_evidence(self):
        report = {"id":"r1","observations":[{"id":"o1","text":"1994","success":False}]}
        self.l.apply({"updates":[{"need_id":"n1","report_id":"r1","source_id":"o1",
                                  "value":"1994","quote":"1994","verdict":"sufficient"}]}, [report])
        self.assertFalse(self.l.usable("n1"))

    def test_numeric_computation_cannot_be_supported_by_input_only(self):
        self.l.add_needs([{"id":"n3","description":"Final requested calculation",
                           "kind":"computation","depends_on":["n2"]}])
        self.apply("r1","A")
        self.apply("r2","24","n2")
        report = {"id":"r3","observations":[{"id":"o1","text":"The age is 24.",
                   "success":True}]}
        update = {"need_id":"n3","report_id":"r3","source_id":"o1","value":"7180",
                  "quote":"The age is 24.","verdict":"sufficient"}
        self.l.apply({"updates":[update]}, [report])
        self.assertFalse(self.l.usable("n3"))
        self.assertEqual(self.l.evidence[-1]["state"], "partial")
        report["observations"][0]["text"] = "Computed result: 7,180"
        update["quote"] = "Computed result: 7,180"
        self.l.apply({"updates":[update]}, [report])
        self.assertTrue(self.l.ready())

    def test_computation_numeric_check_respects_sign_and_token_boundaries(self):
        from ledger import numeric_result_supported
        self.assertFalse(numeric_result_supported("77", ["-77"]))
        self.assertFalse(numeric_result_supported("77", ["177"]))
        self.assertFalse(numeric_result_supported("77", ["77.5"]))
        self.assertTrue(numeric_result_supported("-77", ["Result: −77"]))
        self.assertTrue(numeric_result_supported("0.005", ["5e-3"]))
        self.assertTrue(numeric_result_supported("7180", ["Result: 7180."]))
        self.assertFalse(numeric_result_supported("180", ["Result: 7,180"]))

    def test_control_view_excludes_partial_and_historical_events(self):
        for i in range(10):
            self.apply(f"r{i}","unknown",label="partial")
        self.apply("r10","A")
        control = self.l.control_view()
        self.assertEqual(len(control["evidence"]), 1)
        self.assertEqual(len(self.l.view()["evidence"]), 11)


if __name__ == "__main__":
    unittest.main()
