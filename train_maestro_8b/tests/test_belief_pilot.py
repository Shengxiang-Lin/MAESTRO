"""Regression tests for the single-head Evidence Unit implementation."""
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from train_maestro_8b.belief.units import KINDS, pair_matches, build_units
from train_maestro_8b.belief.alignment import claim_span


def unit(key, label, kind=0, reports=("m",)):
    return {"key":key, "kind":kind, "label":label, "spans":[[0,1]], "reports":list(reports)}


def pair_row():
    a={"decision_id":"clean","prompt":"ab","units":[unit("a",1),unit("b",1)]}
    b={"decision_id":"faulty","prompt":"ac","units":[unit("a",1),unit("b",0)]}
    return {"histories":[a,b],"weights":[1.,1.],"matches":[
        {"clean":0,"faulty":0,"changed":False},{"clean":1,"faulty":1,"changed":True}]}


class EvidenceDataTests(unittest.TestCase):
    def test_exact_surface_and_mask_ambiguous(self):
        text='Case-1 amount = 25; amount = 32'
        slot=(0,len(text),{"result":(0,len(text))})
        claim={"surface":"result","attribute":"amount","subject":"Case-1","value":25}
        a,b=claim_span(text,slot,claim)
        self.assertEqual(text[a:b],"amount = 25")
        self.assertIsNone(claim_span(text+"; amount = 25",(0,len(text)+13,{"result":(0,len(text)+13)}),claim))
        self.assertIsNone(claim_span(text,slot,{**claim,"value":2}))

    def test_same_requirement_pairs_only(self):
        row=pair_row()
        a,b=row["histories"]
        self.assertEqual(pair_matches(a,b),row["matches"])
        b["affected_reports"]=["m"]
        self.assertEqual(pair_matches(a,b),[row["matches"][1]])
        b["units"]=[unit("other",0)]
        self.assertEqual(pair_matches(a,b),[])

    def test_all_six_final_witness_types_use_visible_report_slots(self):
        tids=["a","b","c"]
        prompt="visible A\nvisible B\nvisible C\n"
        slots={(1,t):(i*10,(i+1)*10,{}) for i,t in enumerate(tids)}
        reports={t:(1,{"finish_result":{"status":"missing","result":"","summary":""}})
                 for t in tids}
        scene={"macro_graph":{"tasks":[{"task_id":t,"depends_on":[],
                 "outputs":{"typed_relation":["answer"]},"operator_chain":[],"source_ids":[]}
                 for t in tids]}}
        d={"prompt":[{"content":prompt}],"decision_round":2}
        snap={"claim_nodes":[],"claim_states":{},"claim_relations":[]}
        issues=[]
        for kind, refs in (("I1",["a"]),("I2",["a"]),("I3",["a"]),
                            ("II1",["a","b"]),("II2",["a","b"]),("II3",tids)):
            issues.append({"issue_type":kind,"task_id":"a","report_refs":[
                {"task_id":t,"round":1} for t in refs]})
        issues.append({"issue_type":"II3","task_id":"a","report_refs":[
            {"task_id":"a","round":3},{"task_id":"b","round":1}]})
        counts=Counter()
        units=build_units(d,snap,slots,reports,scene,issues,counts)
        for kind in ("I1","I2","I3","II1","II2","II3"):
            self.assertEqual(counts["witness_"+kind],1)
        self.assertEqual(counts["masked_witness_unaligned"],1)
        self.assertEqual({KINDS[u["kind"]] for u in units},
                         {"delivery","internal","scope","agreement","dependency","joint"})
        self.assertTrue(all(u["label"]==0 for u in units))

    def test_unknown_handoff_not_positive(self):
        from train_maestro_8b.belief.units import public_handoff
        a={"task_id":"a","outputs":{"typed_relation":["record_key_1"]}}
        b={"task_id":"b","depends_on":["a"],"source_ids":["s"],
           "operator_chain":[{"op":"lookup_by_key","input_key_field":"record_key_1",
                              "source_key_field":"record_key_1"}],
           "outputs":{"typed_relation":["record_key_1"]}}
        def report(s):
            return {"finish_result":{"status":"done","result":s}}
        self.assertEqual(public_handoff(b,{"a":a,"b":b},
            {"a":report("KEY1-123"),"b":report("KEY1-123")}),1)
        self.assertEqual(public_handoff(b,{"a":a,"b":b},
            {"a":report("KEY1-123"),"b":report("KEY1-456")}),0)
        self.assertIsNone(public_handoff(b,{"a":a,"b":b},
            {"a":report("KEY1-123"),"b":report("unknown")}))

    def test_joint_positive_from_actual_public_operands(self):
        from environment.tests.test_joint_evidence import report, task
        from environment.untrusted.inspection.joint_evidence import joint_witness
        p=task("p",["case_id","metric_a"])
        q=task("q",["case_id","metric_b"])
        j={"id":"join","op":"join","inputs":["p_node","q_node"],
           "left_on":"case_id","right_on":"case_id"}
        d={"id":"calc","op":"derive_arithmetic","inputs":["join"],
           "left_field":"metric_a","right_field":"metric_b","operation":"ratio",
           "round_digits":2,"output_field":"answer"}
        t=task("t",["answer"],["p","q"],[j,d])
        tasks={x["task_id"]:x for x in [p,q,t]}
        scene={"macro_graph":{"tasks":[p,q,t]}}
        reports={"p":report("Dossier-a (209)"),"q":report("Dossier-a (76)"),
                 "t":report("2.75","Match using case id = case id. Calculate ratio of metric a, metric b. Round to 2 decimal places.")}
        def encode(reports,issues):
            chunks=[json.dumps(r) for r in reports.values()]
            prompt="".join(chunks)
            start=0
            slots={}
            for tid,text in zip(reports,chunks):
                slots[(1,tid)]=(start,start+len(text),{})
                start+=len(text)
            units=build_units({"prompt":[{"content":prompt}],"decision_round":2},
                {"claim_nodes":[],"claim_states":{}},slots,
                {k:(1,v) for k,v in reports.items()},scene,issues,Counter())
            return {"units":units,"prompt":prompt}
        clean=encode(reports,[])
        changed=dict(reports)
        changed["t"]=report("275.0",reports["t"]["task_instruction"])
        witness=joint_witness(t,tasks,changed)
        self.assertIsNotNone(witness)
        issue={"issue_type":"II3","task_id":"t","joint_relation":witness["relation"],
               "report_refs":[{"task_id":x,"round":1} for x in ["t","p","q"]]}
        faulty=encode(changed,[issue])
        self.assertTrue(any(m["changed"] and KINDS[clean["units"][m["clean"]]["kind"]]=="joint"
                            for m in pair_matches(clean,faulty)))
        incomplete=encode({"p":reports["p"],"t":reports["t"]},[])
        self.assertFalse(any(KINDS[u["kind"]]=="joint" for u in incomplete["units"]))

    def test_offline_unified_to_units(self):
        # Exercise the actual Environment output, but only in this test
        # allow its explicitly non-LLM-reviewed deterministic fixture.
        from unittest.mock import patch
        from environment.tests.stage234_pilot import run_pilot
        from train_maestro_8b.belief.data import export, SCHEMA
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            pilot=run_pilot(root,count=4,feedback_rounds=2)
            src=root/"unified"
            modes={json.loads(line)["generation_mode"] for line in (src/"decisions.jsonl").read_text().splitlines()}
            with patch("train_maestro_8b.belief.data.REVIEWED",modes):
                summary=export(src,root/"belief")
            self.assertEqual(summary["schema"],SCHEMA)
            self.assertEqual(summary["coverage"]["pairs"],pilot["unified_export_accepted_fault_cases"])
            self.assertGreater(summary["coverage"]["changed_matches"],0)
            self.assertGreater(summary["coverage"]["invariant_matches"],0)
            scenes={}
            for name in ("train","val","test"):
                for line in (root/"belief"/(name+".jsonl")).read_text().splitlines():
                    row=json.loads(line)
                    self.assertEqual(scenes.setdefault(row["scene_id"],name),name)
                    for history in row["histories"]:
                        for u in history["units"]:
                            self.assertIn(u["label"],(0,1))
                            self.assertTrue(all(0<=a<b<=len(history["prompt"]) for a,b in u["spans"]))


class EvidenceGradientTests(unittest.TestCase):
    def test_bce_and_contrastive_gradient(self):
        import torch
        from train_maestro_8b.belief.model import EvidenceHead,evidence_loss
        torch.manual_seed(17)
        row=pair_row()
        for ew,cw in ((1.,0.),(0.,1.),(1.,.3)):
            head=EvidenceHead(8,16)
            x,y=[torch.randn(8,8,requires_grad=True) for _ in range(2)]
            spans=[[(1,2)],[(3,4),(5,6)]]
            outputs=[head(h,torch.ones(8),spans,side["units"]) for h,side in zip((x,y),row["histories"])]
            loss=evidence_loss(outputs,row,evidence_weight=ew,cf_weight=cw)
            self.assertTrue(torch.isfinite(loss["loss"]))
            loss["loss"].backward()
            self.assertGreater(float(x.grad.abs().sum()),0)
            self.assertGreater(float(y.grad.abs().sum()),0)
            self.assertIsNotNone(head.project[1].weight.grad)
            self.assertEqual(head.classifier.weight.grad is not None,bool(ew))

    def test_empty_history_and_contrast_only_singleton(self):
        import torch
        from train_maestro_8b.belief.model import EvidenceHead,evidence_loss
        head=EvidenceHead(8,16)
        a,b=[torch.randn(6,8,requires_grad=True) for _ in range(2)]
        row={"histories":[{"units":[]},{"units":[unit("a",1)]}],
             "weights":[1.,1.],"matches":[]}
        out=[head(a,torch.ones(6),[],[]),head(b,torch.ones(6),[[(1,3)]],row["histories"][1]["units"])]
        evidence_loss(out,row)["loss"].backward()
        self.assertGreater(float(b.grad.abs().sum()),0)
        self.assertIsNone(a.grad)
        single={"histories":[row["histories"][1]],"weights":[1.],"matches":[]}
        out=[head(b,torch.ones(6),[[(1,3)]],single["histories"][0]["units"])]
        loss=evidence_loss(out,single,evidence_weight=0,cf_weight=1)["loss"]
        self.assertEqual(float(loss),0)
        loss.backward()

    def test_native_trainer_updates_lora_and_head(self):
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
        before_head=head.classifier.weight.detach().clone()
        optimizer=torch.optim.AdamW([{"params":lora,"lr":.001},
                                      {"params":head.parameters(),"lr":.002}])
        row=pair_row()
        item=(row,[([1,2,3,4,5,6],[[(1,2)],[(3,4)]]),([1,2,3,5,6,7],[[(1,2)],[(3,4)]])])
        singleton=({"histories":[row["histories"][0]],"weights":[1.],"matches":[]},
                   [([1,2,3,4],[[(1,2)],[(2,3)]])])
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
            self.assertFalse(torch.equal(before_head,head.classifier.weight))
            self.assertTrue(all(not p.requires_grad for n,p in policy.named_parameters()
                                if "lora_" not in n and "evidence_head" not in n))

    def test_batched_and_independent_forward(self):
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
        row=pair_row()
        paired=(row,[([1,2,3,4,5],[[(1,2)],[(3,4)]]),
                     ([1,2,3,5,6,7,8],[[(1,2)],[(3,4)]])])
        singleton=({"histories":[{**row["histories"][0],"decision_id":"other"}],
                    "weights":[1.],"matches":[]},[([2,3,4],[[(0,1)],[(1,2)]])])
        items=[paired,singleton]
        batch=collate_evidence(items,pad_token_id=63)
        self.assertEqual(tuple(batch["input_ids"].shape),(3,8))
        self.assertEqual(batch["attention_mask"].sum(-1).tolist(),[5,7,3])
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
