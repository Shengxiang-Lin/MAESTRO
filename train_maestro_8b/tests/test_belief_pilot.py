import unittest
from train_maestro_8b.belief.data import claim_span, pair_matches, report_spans


class EvidenceDataTests(unittest.TestCase):
    def test_exact_surface_and_mask_ambiguous(self):
        text='Case-1 amount = 25; amount = 32'
        slot=(0,len(text),{"result":(0,len(text))})
        claim={"surface":"result","attribute":"amount","subject":"Case-1","value":25}
        a,b=claim_span(text,slot,claim)
        self.assertEqual(text[a:b],"amount = 25")
        self.assertIsNone(claim_span(text+"; amount = 25",(0,len(text)+13,{"result":(0,len(text)+13)}),claim))
        self.assertIsNone(claim_span(text,slot,{**claim,"value":2}))

    def test_pair_invariance_and_revision(self):
        c={"span":[0,1],"key":[1,"task","claim","result"],"state":0,"value":1}
        clean={"prompt":"1","claims":[c]}
        faulty={"prompt":"1","claims":[{**c,"state":2}]}
        self.assertEqual(pair_matches(clean,faulty),[{"clean":0,"faulty":0,"changed":True}])
        self.assertEqual(pair_matches(clean,clean),[{"clean":0,"faulty":0,"changed":False}])
        self.assertEqual(pair_matches(clean,{"prompt":"2","claims":[{**c,"value":2}]}),[])


class EvidenceGradientTests(unittest.TestCase):
    def test_all_losses_backpropagate(self):
        import torch
        from train_maestro_8b.belief.model import EvidenceHead,evidence_loss
        head=EvidenceHead(8,16)
        a,b=[torch.randn(6,8,requires_grad=True) for _ in range(2)]
        edges=[{"a":0,"b":1,"labels":[0,0,1,-1]}]
        hist={"claims":[{"state":0},{"state":2}],"relations":edges}
        row={"histories":[hist,hist],"weights":[1.,1.],"matches":[{"clean":0,"faulty":0,"changed":False},{"clean":1,"faulty":1,"changed":True}]}
        outputs=[head(x,torch.ones(6),[(0,2),(2,4)],edges) for x in (a,b)]
        losses=evidence_loss(outputs,row)
        losses["loss"].backward()
        for x in (a,b):
            self.assertGreater(float(x.grad.abs().sum()),0)
            self.assertGreater(float(x.grad[-1].abs().sum()),0)
        self.assertGreater(float(head.relation[-1].weight.grad.abs().sum()),0)


if __name__=="__main__":
    unittest.main()
