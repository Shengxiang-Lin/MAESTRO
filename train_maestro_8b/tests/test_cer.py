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

    def test_exact_public_history_and_no_future(self):
        from environment.trusted.main.o1_compat import o1_history
        from environment.untrusted.state_machine import public_history_item
        from train_maestro_8b.evidence.grounding import bind_reports
        raw={**report("done","25"),"model":"model_1","steps_taken":1}
        future={**raw,"finish_result":{"status":"done","result":"999","summary":""}}
        scene={"question":"Question", "public":{}, "macro_graph":{"reference_waves":[["m"],["future"]]}}
        step=lambda n,r: {"attempt":n,"action":"delegate_task","result":{"subtask_results":[r]}}
        case={"clean":{"trajectory":[step(1,raw),step(2,future)]}}
        history=o1_history([{"attempt":1,"is_parallel_batch":True,"subtask_results":[public_history_item(raw,0)]}])
        decision={"source":"clean","decision_round":2,"visible_state":{"subtask_history":history},
                  "prompt":[{"content":"Question\n"+history}]}
        view=bind_reports(scene,case,decision)
        self.assertEqual(view["locations"],{"m":(1,1)})
        self.assertNotIn("999",view["context"])
        bad_history=history.replace('25','26')
        decision["visible_state"]["subtask_history"]=bad_history
        decision["prompt"][0]["content"]="Question\n"+bad_history
        with self.assertRaisesRegex(ValueError,"reconstruction_mismatch"):
            bind_reports(scene,case,decision)

    def test_multiple_filter_scopes_no_false_conflict(self):
        from train_maestro_8b.evidence.implication import scope
        tasks={"m":{"task_id":"m","outputs":{"typed_relation":["case_id"]},
                    "operator_chain":[{"op":"filter_eq","field":"cue","value":"departure"},
                                      {"op":"filter_eq","field":"cue","value":"correspondence"}]}}
        def filtered(value):
            r=report("done","Dossier-ab12",f'The executed filter retained a record with cue = "{value}".')
            r["task_instruction"]="Filter cue equals departure in A and cue equals correspondence in B."
            return side(r)
        self.assertIsNone(scope([filtered("departure"),filtered("correspondence")],tasks,"m"))
        x=scope([filtered("departure"),filtered("interview")],tasks,"m")
        self.assertTrue(x["contrastive_eligible"])
        self.assertIn("satisfy none",x["answers"][1])

    def test_checkpointed_pair_has_same_gradient(self):
        from types import SimpleNamespace
        from contextlib import nullcontext
        from torch import nn
        from train_maestro_8b.evidence.train import score_row
        class Decoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb=nn.Embedding(12,6)
            def forward(self,input_ids,**kwargs):
                return SimpleNamespace(last_hidden_state=self.emb(input_ids))
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.model=Decoder()
                self.lm_head=nn.Linear(6,12,bias=False)
                self.lm_head.requires_grad_(False)
            def get_base_model(self):
                return self
        model=Toy()
        item={"n":2,"rank":True,"candidates":{
            (0,0):([1,2,5,6],2),(0,1):([1,2,7],2),
            (1,0):([3,4,5,6],2),(1,1):([3,4,7],2)}}
        loss,*_=score_row(model,item,attention_backend="flash_attention_2")
        loss.backward()
        actual=model.model.emb.weight.grad.detach().clone()
        model.zero_grad()
        scores={k:sequence_score(model.model,model.lm_head,torch.tensor(ids),prefix,attention_context=nullcontext)
                for k,(ids,prefix) in item["candidates"].items()}
        expected,*_=row_objective(scores,2,True)
        expected.backward()
        self.assertTrue(torch.allclose(loss,expected))
        self.assertTrue(torch.allclose(actual,model.model.emb.weight.grad,atol=1e-6))
