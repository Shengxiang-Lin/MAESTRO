import unittest
import torch
from train_maestro_8b.evidence.objectives import candidate_indices, row_objective, sequence_score
from train_maestro_8b.evidence.implication import delivery, example, local_consistency


def report(status, result=None, summary="", trace=""):
    return {"task_instruction":"Return amount.", "finish_result":
            {"status":status, "result":result, "summary":summary} if status != "missing" else None,
            "trace_summary":trace}


def side(r):
    return {"reports":{"m":r}, "locations":{"m":(1,1)}}


class CERTests(unittest.TestCase):
    def test_two_direction_ranking(self):
        scores = {(0,0):torch.tensor(-1.,requires_grad=True),
                  (1,1):torch.tensor(-1.,requires_grad=True),
                  (0,1):torch.tensor(-3.,requires_grad=True),
                  (1,0):torch.tensor(-2.,requires_grad=True)}
        loss,pred,cf,margins = row_objective(scores, 2, True)
        self.assertEqual(margins.tolist(), [2.,1.])
        self.assertAlmostEqual(float(pred),1.)
        loss.backward()
        self.assertLess(scores[0,0].grad.item(),0)
        self.assertGreater(scores[0,1].grad.item(),0)
        self.assertEqual(candidate_indices(2,False),[(0,0),(1,1)])
        self.assertEqual(candidate_indices(1,False),[(0,0)])

    def test_unknown_does_not_create_ranking(self):
        self.assertFalse(example("q",["answer",None],[1,None],"x")["contrastive_eligible"])
        self.assertFalse(example("q",["same","same"],[1,1],"x")["contrastive_eligible"])

    def test_missing_delivery_does_not_copy_clean_value(self):
        tasks={"m":{"outputs":{"typed_relation":["amount"]},"task_id":"m"}}
        x=delivery([side(report("done","25")),side(report("missing"))],tasks,"m")
        self.assertTrue(x["contrastive_eligible"])
        self.assertNotIn("25",x["answers"][1])
        self.assertIn("No usable",x["answers"][1])

    def test_work_conflict_not_assumed_absent(self):
        tasks={"m":{"task_id":"m","outputs":{"typed_relation":["amount"]}}}
        a=report("done","25","Result delivered.")
        b=report("done","25","I independently verified this finding against two separate sources.",
                 "Only one source was examined for this finding.")
        x=local_consistency([side(a),side(b)],tasks,"m")
        self.assertIsNone(x["answers"][0])
        self.assertIn("one was examined",x["answers"][1])
        self.assertNotIn("Recheck",x["answers"][1])
        self.assertFalse(x["contrastive_eligible"])

    def test_native_head_answer_boundary_and_gradient(self):
        from types import SimpleNamespace
        from contextlib import nullcontext
        from torch import nn
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb=nn.Embedding(10,4)
            def forward(self,input_ids,**kwargs):
                return SimpleNamespace(last_hidden_state=self.emb(input_ids))
        model=Toy()
        head=nn.Linear(4,10,bias=False)
        head.requires_grad_(False)
        ids=torch.tensor([1,2,3,4])
        actual=sequence_score(model,head,ids,2,attention_context=nullcontext)
        expected=-torch.nn.functional.cross_entropy(head(model.emb(ids[1:3])),ids[2:])
        self.assertTrue(torch.allclose(actual,expected))
        actual.backward()
        self.assertTrue(model.emb.weight.grad.abs().sum()>0)
        self.assertIsNone(head.weight.grad)
