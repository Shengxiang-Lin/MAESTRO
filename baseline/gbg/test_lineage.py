"""Offline deterministic governance regression tests."""
import unittest

from lineage import LineageGraph


def report(rid, text, status="done", trace="Fresh observation"):
    return {"id": rid, "result": text, "status": status, "trace_summary": trace}


def atom(rid, text, important=True, uncertain=False):
    return {"report_id": rid, "quote": text, "kind": "factuality",
            "important": important, "uncertain": uncertain, "question": "What is the observed value?"}


def relations(cid, supports=(), contradicts=(), depends_on=()):
    return {"id": cid, "supports": list(supports), "contradicts": list(contradicts),
            "depends_on": list(depends_on)}


class LineageTests(unittest.TestCase):
    def setUp(self):
        self.g = LineageGraph()

    def add(self, rid, text, important=True, uncertain=False, **refs):
        ids = self.g.ingest([report(rid, text)], [atom(rid, text, important, uncertain)])
        self.g.screen(ids, [relations(ids[0], **refs)])
        return ids[0]

    def test_new_claim_unverified_and_policy(self):
        a = self.add("r1.1", "Honda", uncertain=True)
        b = self.add("r1.2", "Other detail", important=False)
        self.assertFalse(self.g.confirmed(a))
        self.assertEqual(self.g.candidates("speed", 2, 10), [])
        self.assertEqual(self.g.candidates("balanced", 2, 10), [a])
        self.assertEqual(self.g.candidates("strict", 2, 10), [a, b])
        self.assertEqual(self.g.projection([a])[0]["atoms"], [])

    def test_balanced_does_not_verify_every_important_fact(self):
        a = self.add("r1.1", "Honda")
        self.assertEqual(self.g.candidates("balanced", 2, 10), [])
        self.assertEqual(self.g.candidates("strict", 2, 10), [a])
        b = self.add("r2.1", "Founded in 1948", depends_on=[a])
        self.assertEqual(self.g.candidates("balanced", 2, 10), [a])
        self.assertFalse(self.g.confirmed(b))

    def test_balanced_conflict_has_priority(self):
        a = self.add("r1.1", "Honda", uncertain=True)
        b = self.add("r2.1", "Toyota", contradicts=[a])
        self.assertEqual(set(self.g.candidates("balanced", 2, 2)), {a,b})

    def test_unresolved_return_visible_without_releasing_claim(self):
        a = self.add("r1.1", "Honda", uncertain=True)
        self.g.adjudicate(a, report("r2.1", "Unknown"), "unresolved", "")
        row = self.g.projection()[-1]
        self.assertEqual(row["verification"], [{"claim_id":a,"verdict":"unresolved"}])
        self.assertEqual(row["atoms"], [])
        self.assertFalse(self.g.confirmed(a))

    def test_agreement_not_confirmation(self):
        a = self.add("r1.1", "Toyota")
        b = self.add("r2.1", "Toyota", supports=[a])
        self.assertFalse(self.g.confirmed(b))

    def test_verified_conflict_and_rollback(self):
        a = self.add("r1.1", "Toyota")
        self.g.adjudicate(a, report("r2.1", "Toyota"), "supported", "Toyota")
        child = self.add("r3.1", "1937", depends_on=[a])
        b = self.add("r4.1", "Honda", contradicts=[a])
        self.assertEqual(self.g.nodes[b]["state"], "red")
        self.assertFalse(self.g.usable(b))
        self.g.adjudicate(b, report("r5.1", "Honda"), "supported", "Honda")
        self.assertTrue(self.g.confirmed(b))
        self.assertFalse(self.g.usable(a))
        self.assertFalse(self.g.usable(child))
        text = str(self.g.projection())
        self.assertNotIn("Toyota", text)
        self.assertNotIn("1937", text)
        self.assertIn("Honda", text)

    def test_refuted_atom_is_removed_but_correction_released(self):
        a = self.add("r1.1", "Toyota")
        self.g.adjudicate(a, report("r2.1", "Honda"), "refuted", "Honda")
        self.assertNotIn("Toyota", str(self.g.projection()))
        self.assertIn("Honda", str(self.g.projection()))

    def test_missing_trace_cannot_confirm(self):
        a = self.add("r1.1", "Toyota")
        self.assertEqual(self.g.adjudicate(a, report("r2.1", "Toyota", trace=""),
                                         "supported", "Toyota"), "unresolved")
        self.assertFalse(self.g.confirmed(a))

    def test_retry_cap_and_risk_tag(self):
        a = self.add("r1.1", "Toyota")
        self.g.nodes[a]["attempts"] = 2
        self.assertEqual(self.g.candidates("strict", 2, 10), [])
        self.assertEqual(self.g.projection()[0]["atoms"][0]["status"], "high-risk-unverified")

    def test_unknown_quote_is_atomic_failure(self):
        with self.assertRaises(ValueError):
            self.g.ingest([report("r1.1", "A")], [atom("r1.1", "invented claim")])
        self.assertEqual(self.g.nodes, {})
        self.assertEqual(self.g.reports, {})

    def test_same_batch_conflict_symmetric(self):
        ids = self.g.ingest([report("r1.1", "A"), report("r1.2", "B")],
                            [atom("r1.1", "A"), atom("r1.2", "B")])
        self.g.screen(ids, [relations(ids[0], contradicts=[ids[1]]), relations(ids[1])])
        self.assertEqual(self.g.nodes[ids[1]]["contradicts"], [ids[0]])

    def test_future_dependency_rejected(self):
        ids = self.g.ingest([report("r1.1", "A"), report("r1.2", "B")],
                            [atom("r1.1", "A"), atom("r1.2", "B")])
        with self.assertRaises(ValueError):
            self.g.screen(ids, [relations(ids[0], depends_on=[ids[1]]),
                                relations(ids[1])])
        self.assertEqual(self.g.nodes[ids[0]]["depends_on"], [])

    def test_supported_restatement_quarantined_on_anchor_reversal(self):
        a = self.add("r1.1", "Toyota")
        self.g.adjudicate(a, report("r2.1", "Toyota"), "supported", "Toyota")
        b = self.add("r3.1", "Toyota", supports=[a])
        self.assertTrue(self.g.confirmed(b))
        c = self.add("r4.1", "Honda", contradicts=[a])
        self.g.adjudicate(c, report("r5.1", "Honda"), "supported", "Honda")
        self.assertFalse(self.g.usable(b))


if __name__ == "__main__":
    unittest.main()
