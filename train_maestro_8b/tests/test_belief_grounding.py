import unittest
from train_maestro_8b.belief.grounding import extract, grounded_span
from train_maestro_8b.belief.data import pair_matches, slot_changes
from environment.untrusted.reporting.surface import render_records


class GroundingTests(unittest.TestCase):
    def call(self, fields, result, values, summary="", status="done"):
        task={"task_id":"m","outputs":{"typed_relation":fields}}
        report={"finish_result":{"status":status,"result":result,"summary":summary}}
        nodes,_=extract(report,task=task,source_id="src",
                        candidates=[{"values":v,"source_fact_refs":["private:F1"]} for v in values])
        return nodes

    def test_natural_set_scalar_tuple_and_scope(self):
        ids=["Dossier-ab12","Dossier-cd34"]
        nodes=self.call(["case_id"],", ".join(ids),[{"case_id":i} for i in ids])
        self.assertEqual({n["subject"] for n in nodes},set(ids))
        self.assertTrue(all(not n["fact_refs"] for n in nodes))
        nodes=self.call(["entity_0"],"ENT-A12",[{"entity_0":"ENT-A12"}])
        self.assertEqual(nodes[0]["value"],"ENT-A12")
        text="Riverton Township (50.729792, -76.503149)"
        fields=["entity_final","latitude_a","longitude_a"]
        vals={"entity_final":"Riverton Township","latitude_a":50.729792,"longitude_a":-76.503149}
        nodes=self.call(fields,text,[vals])
        self.assertEqual({n["attribute"] for n in nodes},set(fields[1:]))
        for n in nodes:
            a,b=grounded_span(text,(0,len(text),{"result":(0,len(text))}),n)
            self.assertEqual(text[a:b],str(n["value"]))
        self.assertFalse(self.call(fields,"Other Township (50.729792, -76.503149)",[vals]))

    def test_public_override_and_null(self):
        fields=["entity_final","metric_a"]
        vals={"entity_final":"Stonehaven Township","metric_a":236}
        result=render_records([{"values":{**vals,"metric_a":None},"source_fact_refs":["src:F1"]}])
        nodes=self.call(fields,result,[vals],status="partial")
        self.assertEqual(len(nodes),1)
        self.assertIsNone(nodes[0]["value"])
        self.assertEqual(nodes[0]["delivery_status"],"partial")
        result=render_records([{"values":{"entity_final":"Bellwater Province"},"source_fact_refs":["src:F1"]}])
        nodes=self.call(["entity_final"],result,[{"entity_final":"Bellwater Province"}],
                        summary='Record 1: entity final = "Westmere Region".')
        self.assertEqual({n["value"] for n in nodes},{"Bellwater Province","Westmere Region"})
        self.assertEqual(len({n["subject"] for n in nodes}),1)

    def test_pair_metadata_without_fake_labels(self):
        c={"span":[0,1],"key":[1,"m","g","result"],"state":0,"value":1}
        a={"claims":[c],"prompt":"1"}
        b={"claims":[],"prompt":"missing"}
        self.assertEqual(pair_matches(a,b),[])
        self.assertEqual(slot_changes(a,b)[0]["kind"],"unmatched")
        b={"claims":[{**c,"state":3,"value":None}],"prompt":"null"}
        self.assertEqual(pair_matches(a,b),[{"clean":0,"faulty":0,"changed":True}])
        self.assertEqual(slot_changes(a,b)[0]["kind"],"missing")

    def test_empty_history_does_not_create_loss(self):
        import torch
        from train_maestro_8b.belief.model import EvidenceHead, evidence_loss
        head=EvidenceHead(8,16)
        a,b=[torch.randn(6,8,requires_grad=True) for _ in range(2)]
        empty={"claims":[],"relations":[]}
        full={"claims":[{"state":0}],"relations":[]}
        row={"histories":[empty,full],"weights":[1.,1.],"matches":[]}
        outputs=[head(a,torch.ones(6),[],[]),head(b,torch.ones(6),[(1,3)],[])]
        losses=evidence_loss(outputs,row,state_weight=torch.ones(4))
        losses["loss"].backward()
        self.assertTrue(torch.isfinite(losses["loss"]))
        self.assertGreater(float(b.grad.abs().sum()),0)
        self.assertIsNone(a.grad)
