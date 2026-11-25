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

    def test_record_scoped_duplicate_and_summary_conflict(self):
        from environment.untrusted.reporting.surface import render_records
        result=render_records([
            {"values":{"case_id":"Case-001","amount":25},"source_fact_refs":["a:1"]},
            {"values":{"case_id":"Case-002","amount":25},"source_fact_refs":["a:2"]},
        ])
        summary="Record 1: amount = 32; Record 2: amount = 32."
        text='"'+result+'"\n'+summary
        slot=(0,len(text),{"result":(0,len(result)+2),"summary":(len(result)+3,len(text))})
        claim={"surface":"result","attribute":"amount","subject":"Case-002","value":25}
        a,b=claim_span(text,slot,claim)
        self.assertEqual(text[a:b],"amount = 25")
        self.assertGreater(a,text.index("Case-002"))
        a,b=claim_span(text,slot,{**claim,"surface":"summary","value":32})
        self.assertEqual(text[a:b],"amount = 32")
        self.assertGreater(a,text.index("Record 2:"))
        self.assertIsNone(claim_span(text,slot,{**claim,"subject":"Case-003"}))

    def test_alias_boolean_and_numeric_boundary(self):
        text="The delivered record contains case id: Case-001, minimum required threshold: 25, active: yes."
        slot=(0,len(text),{"result":(0,len(text))})
        c={"subject":"Case-001","surface":"result","attribute":"minimum_required","value":25}
        a,b=claim_span(text,slot,c)
        self.assertEqual(text[a:b],"minimum required threshold: 25")
        a,b=claim_span(text,slot,{**c,"attribute":"active","value":True})
        self.assertEqual(text[a:b],"active: yes")
        self.assertIsNone(claim_span(text,slot,{**c,"value":2}))

    def test_cited_event_summary_alignment(self):
        from environment.trusted.subagent.visible_evidence import visible_event_claims
        text = ('Event "Alpha": event_year = 2020 (source record event_ledger:F1). '
                'Event "Beta": event_year = 2020 (source record event_ledger:F2).')
        claims = visible_event_claims(text, "event_ledger")
        slot = (0,len(text),{"summary":(0,len(text))})
        self.assertEqual(len(claims),2)
        for c in claims:
            a,b = claim_span(text,slot,c)
            self.assertIn(c["subject"],text[a:b])
            self.assertIn(c["fact_refs"][0],text[a:b])
        self.assertIsNone(claim_span(text,slot,{**claims[0],"fact_refs":["event_ledger:F2"]}))
        duplicate = text+" "+text
        self.assertIsNone(claim_span(duplicate,(0,len(duplicate),{"summary":(0,len(duplicate))}),claims[0]))

    def test_agreement_and_density(self):
        from train_maestro_8b.belief.data import encode
        from collections import Counter
        history='[Attempt 1] 🔄 Parallel Batch (1 subtasks)\n  [1] done\n  ├─ Result: "Case-001: amount = 25"\n  └─ Summary: Case-001: amount = 25\n\n---\nSummary: 1/1 subtasks done'
        d={"prompt":[{"content":history}],"visible_state":{"subtask_history":history},
           "decision_round":2,"decision_id":"d"}
        c={"attribute":"amount","subject":"Case-001","value":25,"report_task_id":"m",
           "observed_in_round":1}
        snap={"claim_nodes":[{**c,"claim_id":"a","surface":"result"},{**c,"claim_id":"b","surface":"summary"}],
              "claim_states":{"g":{"status":"unverified","supporting_claim_ids":["a","b"]}},
              "claim_relations":[{"from":"a","to":"b","relation":"unverified_same_value"}]}
        stats=Counter()
        row=encode(d,snap,[(1,["m"])],stats)
        self.assertEqual(row["relations"][0]["labels"],[1,0,-1])
        self.assertEqual(stats["relation_agreement"],1)
        self.assertEqual(stats["raw_claims"],2)
        self.assertEqual(stats["aligned_claims"],2)

    def test_pair_invariance_and_revision(self):
        c={"span":[0,1],"key":[1,"task","claim","result"],"state":0,"value":1}
        clean={"prompt":"1","claims":[c]}
        faulty={"prompt":"1","claims":[{**c,"state":2}]}
        self.assertEqual(pair_matches(clean,faulty),[{"clean":0,"faulty":0,"changed":True}])
        self.assertEqual(pair_matches(clean,clean),[{"clean":0,"faulty":0,"changed":False}])
        self.assertEqual(pair_matches(clean,{"prompt":"2","claims":[{**c,"value":2}]}),[])


class EvidenceGradientTests(unittest.TestCase):
    def test_background_weight_preserves_context_and_focus(self):
        import torch
        from train_maestro_8b.belief.model import claim_focus, evidence_loss
        h={"claims":[{"state":0},{"state":0},{"state":2}],"relations":[]}
        row={"histories":[h],"weights":[1.],"matches":[]}
        self.assertEqual(claim_focus(row),[{2}])
        logits=torch.zeros(3,4,requires_grad=True)
        evidence_loss([(logits,torch.empty(0,3))],row,background_weight=.25)["loss"].backward()
        self.assertTrue(torch.allclose(logits.grad[0].abs().sum()*4,logits.grad[2].abs().sum()))
        self.assertEqual(len(h["claims"]),3)

    def test_all_losses_backpropagate(self):
        import torch
        from train_maestro_8b.belief.model import EvidenceHead,evidence_loss
        head=EvidenceHead(8,16)
        a,b=[torch.randn(6,8,requires_grad=True) for _ in range(2)]
        edges=[{"a":0,"b":1,"labels":[0,1,-1]}]
        hist={"claims":[{"state":0},{"state":2}],"relations":edges}
        row={"histories":[hist,hist],"weights":[1.,1.],"matches":[{"clean":0,"faulty":0,"changed":False},{"clean":1,"faulty":1,"changed":True}]}
        outputs=[head(x,torch.ones(6),[(0,2),(2,4)],edges) for x in (a,b)]
        losses=evidence_loss(outputs,row)
        losses["loss"].backward()
        for x in (a,b):
            self.assertGreater(float(x.grad.abs().sum()),0)
            self.assertGreater(float(x.grad[-1].abs().sum()),0)
        self.assertGreater(float(head.relation[-1].weight.grad.abs().sum()),0)

    def test_missing_state_gradient_and_cf_balance(self):
        import torch
        from train_maestro_8b.belief.model import evidence_loss
        a=torch.tensor([[2.,10.,0.,0.],[2.,10.,0.,0.]],requires_grad=True)
        b=torch.tensor([[0.,10.,2.,0.],[0.,10.,2.,0.]],requires_grad=True)
        h0={"claims":[{"state":0},{"state":0}],"relations":[]}
        h1={"claims":[{"state":0},{"state":2}],"relations":[]}
        inv={"clean":0,"faulty":0,"changed":False}
        rev={"clean":1,"faulty":1,"changed":True}
        row={"histories":[h0,h1],"weights":[1.,1.],"matches":[inv,rev]}
        outputs=[(a,torch.empty(0,3)),(b,torch.empty(0,3))]
        weights=torch.tensor([1.,0.,1.,1.])
        loss=evidence_loss(outputs,row,state_weight=weights)
        more=evidence_loss(outputs,{**row,"matches":[inv]*20+[rev]},state_weight=weights)
        self.assertTrue(torch.allclose(loss["cf_loss"],more["cf_loss"]))
        loss["loss"].backward()
        self.assertTrue(torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all())
        self.assertEqual(float(a.grad[:,1].abs().sum()+b.grad[:,1].abs().sum()),0.)

    def test_tiny_qwen_lora_receives_evidence_gradient(self):
        import torch
        from transformers import Qwen3Config,Qwen3ForCausalLM
        from peft import LoraConfig,get_peft_model
        from train_maestro_8b.belief.model import EvidenceHead,evidence_loss
        from train_maestro_8b.belief.train import TARGET_MODULES
        cfg=Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=64,
                        num_hidden_layers=1,num_attention_heads=4,
                        num_key_value_heads=2,head_dim=8)
        policy=get_peft_model(Qwen3ForCausalLM(cfg),LoraConfig(
            r=4,lora_alpha=8,target_modules=TARGET_MODULES,task_type="CAUSAL_LM"))
        head=EvidenceHead(32,16)
        x=policy.get_base_model().model(input_ids=torch.arange(8).unsqueeze(0),
                                        use_cache=False).last_hidden_state[0]
        edges=[{"a":0,"b":1,"labels":[1,0,-1]}]
        row={"histories":[{"claims":[{"state":0},{"state":2}],"relations":edges}],
             "weights":[1.],"matches":[]}
        evidence_loss([head(x,torch.ones(8),[(1,3),(4,6)],edges)],row)["loss"].backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0
                            for n,p in policy.named_parameters() if "lora_" in n))
        self.assertTrue(all(p.grad is None for n,p in policy.named_parameters() if "lora_" not in n))

class NativeEvidenceTrainerTests(unittest.TestCase):
    def test_trainer_updates_lora_and_head(self):
        import tempfile
        import torch
        from transformers import Qwen3Config,Qwen3ForCausalLM,TrainingArguments
        from peft import LoraConfig,get_peft_model
        from train_maestro_8b.belief.model import EvidenceHead
        from train_maestro_8b.belief.trainer import make_evidence_trainer
        from train_maestro_8b.belief.train import TARGET_MODULES
        cfg=Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=64,
                       num_hidden_layers=1,num_attention_heads=4,
                       num_key_value_heads=2,head_dim=8)
        policy=get_peft_model(Qwen3ForCausalLM(cfg),LoraConfig(
            r=4,lora_alpha=8,target_modules=TARGET_MODULES,task_type="CAUSAL_LM"))
        lora=[p for n,p in policy.named_parameters() if p.requires_grad]
        policy.add_module("evidence_head",EvidenceHead(32,16))
        head=policy.evidence_head
        before=[p.detach().clone() for p in lora]
        before_head=head.state.weight.detach().clone()
        optimizer=torch.optim.AdamW([{"params":lora,"lr":.001},
                                      {"params":head.parameters(),"lr":.002}])
        h0={"decision_id":"clean","claims":[{"state":0},{"state":0}],"relations":[
            {"a":0,"b":1,"labels":[1,0,-1],"semantic_weight":1.}]}
        h1={"decision_id":"faulty","claims":[{"state":0},{"state":2}],"relations":[
            {"a":0,"b":1,"labels":[0,1,-1],"semantic_weight":1.}]}
        row={"histories":[h0,h1],"weights":[1.,1.],"matches":[
            {"clean":0,"faulty":0,"changed":False},{"clean":1,"faulty":1,"changed":True}]}
        item=(row,[([1,2,3,4,5,6],[(1,2),(3,4)]),([1,2,3,5,6,7],[(1,2),(3,4)])])
        singleton=({"histories":[h0],"weights":[1.],"matches":[]},[([1,2,3,4],[(1,2),(2,3)])])
        with tempfile.TemporaryDirectory() as tmp:
            args=TrainingArguments(output_dir=tmp,use_cpu=True,
                per_device_train_batch_size=2,per_device_eval_batch_size=2,gradient_accumulation_steps=1,
                max_steps=1,eval_strategy="epoch",save_strategy="no",
                remove_unused_columns=False,label_names=[],report_to="none",
                disable_tqdm=True,logging_steps=1)
            trainer=make_evidence_trainer(policy=policy,args=args,
                train_dataset=[item,singleton],eval_dataset=[item,singleton],optimizer=optimizer,
                loss_kwargs={},attention_backend="cpu")
            trainer.train()
            self.assertEqual(trainer.state.global_step,1)
            self.assertTrue(trainer.evidence_validation)
            self.assertTrue(any(not torch.equal(x,p) for x,p in zip(before,lora)))
            self.assertFalse(torch.equal(before_head,head.state.weight))
            self.assertTrue(all(not p.requires_grad for n,p in policy.named_parameters()
                                if "lora_" not in n and "evidence_head" not in n))


class EvidenceBatchTests(unittest.TestCase):
    def test_batch_matches_independent_rows_and_preserves_pair_indices(self):
        import torch
        from transformers import Qwen3Config,Qwen3ForCausalLM
        from train_maestro_8b.belief.model import EvidenceHead
        from train_maestro_8b.belief.train import collate_evidence,forward_batch,forward,evaluate
        torch.manual_seed(17)
        cfg=Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=64,
                       num_hidden_layers=1,num_attention_heads=4,
                       num_key_value_heads=2,head_dim=8)
        model=Qwen3ForCausalLM(cfg).model.eval()
        head=EvidenceHead(32,16).eval()
        edges=[{"a":0,"b":1,"labels":[1,0,-1]}]
        h0={"decision_id":"clean","claims":[{"state":0},{"state":0}],"relations":edges}
        h1={"decision_id":"faulty","claims":[{"state":0},{"state":2}],"relations":edges}
        paired=({"histories":[h0,h1],"weights":[.5,1.],"matches":[
            {"clean":0,"faulty":0,"changed":False},{"clean":1,"faulty":1,"changed":True}]},
            [([1,2,3,4,5],[(1,2),(3,4)]),([1,2,3,5,6,7,8],[(1,2),(3,4)])])
        singleton=({"histories":[{**h0,"decision_id":"other"}],"weights":[1.],"matches":[]},
            [([2,3,4],[(0,1),(1,2)])])
        items=[paired,singleton]
        batch=collate_evidence(items,pad_token_id=63)
        self.assertEqual(tuple(batch["input_ids"].shape),(3,8))
        self.assertEqual(batch["attention_mask"].sum(-1).tolist(),[5,7,3])
        self.assertTrue((batch["input_ids"][batch["attention_mask"]==0]==63).all())
        with torch.no_grad():
            losses,outputs=forward_batch(model,head,batch,torch.device("cpu"))
            for i,item in enumerate(items):
                expected,individual=forward(model,head,item,torch.device("cpu"))
                for key in expected:
                    torch.testing.assert_close(losses[i][key],expected[key],atol=2e-6,rtol=2e-5)
                for pair,reference in zip(outputs[i],individual):
                    for p,q in zip(pair,reference):
                        torch.testing.assert_close(p,q,atol=2e-6,rtol=2e-5)
            a=evaluate(model,head,items,torch.device("cpu"),{},batch_size=1,show_progress=False)
            b=evaluate(model,head,items,torch.device("cpu"),{},batch_size=2,show_progress=False)
            self.assertAlmostEqual(a.pop("loss"),b.pop("loss"),places=5)
            self.assertEqual(a,b)


if __name__=="__main__":
    unittest.main()
