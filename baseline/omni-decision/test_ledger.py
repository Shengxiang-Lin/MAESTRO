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


if __name__ == "__main__":
    unittest.main()
