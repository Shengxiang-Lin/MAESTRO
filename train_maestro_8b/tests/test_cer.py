import unittest
import torch
from train_maestro_8b.evidence.objectives import candidate_keys, row_objective, sequence_score
from train_maestro_8b.evidence.implication import delivery, example, local_consistency


def report(status, result=None, summary="", trace=""):
    return {"task_instruction":"Return amount.", "finish_result":
            {"status":status, "result":result, "summary":summary} if status != "missing" else None,
            "trace_summary":trace}


def side(r):
    return {"reports":{"m":r}, "locations":{"m":(1,1)}}


class CERTests(unittest.TestCase):
    def test_untrusted_only_ranking(self):
        scores = {"supported":torch.tensor(-1.,requires_grad=True),
                  "counterfactual":torch.tensor(-3.,requires_grad=True),
                  "action":torch.tensor(-2.,requires_grad=True)}
        loss,pred,cf,act,margins = row_objective(scores, True)
        self.assertEqual(margins.tolist(), [2.])
        self.assertAlmostEqual(float(pred),1.)
        loss.backward()
        self.assertLess(scores["supported"].grad.item(),0)
        self.assertGreater(scores["counterfactual"].grad.item(),0)
        self.assertAlmostEqual(float(act),2.)
        self.assertAlmostEqual(scores["action"].grad.item(),-1.)
        self.assertEqual(candidate_keys(False),("supported","action"))
        self.assertEqual(candidate_keys(True),("supported","counterfactual","action"))
        self.assertEqual(candidate_keys(False,action=False),("supported",))
        self.assertEqual(candidate_keys(True,action=False),("supported","counterfactual"))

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
        self.assertIn("do not explicitly claim",x["answers"][0])
        self.assertIn("one was examined",x["answers"][1])
        self.assertNotIn("Recheck",x["answers"][1])
        self.assertTrue(x["contrastive_eligible"])
        self.assertEqual(x["reference_basis"],"reported_support_claim")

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
        item={"rank":True,"candidates":{
            "supported":([1,2,5,6],2),"counterfactual":([1,2,7],2),
            "action":([3,4,8,9],2)}}
        loss,*_=score_row(model,item,attention_backend="flash_attention_2")
        loss.backward()
        actual=model.model.emb.weight.grad.detach().clone()
        model.zero_grad()
        scores={k:sequence_score(model.model,model.lm_head,torch.tensor(ids),prefix,attention_context=nullcontext)
                for k,(ids,prefix) in item["candidates"].items()}
        expected,*_=row_objective(scores,True)
        expected.backward()
        self.assertTrue(torch.allclose(loss,expected))
        self.assertTrue(torch.allclose(actual,model.model.emb.weight.grad,atol=1e-6))

    def test_dataset_uses_only_untrusted_prefix(self):
        import json
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from train_maestro_8b.evidence.train import CERDataset
        from train_maestro_8b.evidence.data import SCHEMA
        class Tokenizer:
            eos_token_id=99
            def apply_chat_template(self, messages, **kwargs):
                assert "UNTRUSTED" in messages[0]["content"]
                assert "CLEAN_CONTEXT" not in messages[0]["content"]
                assert kwargs["enable_thinking"] is False
                return [1,2]
            def __call__(self,text,**kwargs):
                return {"input_ids":[3] if text=="supported" else [4]}
        row={"schema":SCHEMA,"decision_id":"u","scene_id":"s","history":"UNTRUSTED",
             "evidence_query":"Compare the reports.","implication":"supported",
             "clean_reference":{"decision_id":"clean","implication":"reference",
                                "ranking_eligible":True,"basis":"direct_relation"},
             "audit":{"scenario":"II2"}}
        with TemporaryDirectory() as folder:
            path=Path(folder)/"train.jsonl"
            path.write_text(json.dumps(row)+"\n")
            ds=CERDataset(path,Tokenizer(),32)
            self.assertEqual(ds[0]["candidates"],{"supported":([1,2,3,99],2),
                                                 "counterfactual":([1,2,4,99],2)})
            self.assertEqual(len(CERDataset(path,Tokenizer(),32,ranking=False)[0]["candidates"]),1)

    def test_natural_lookup_key_requires_returned_association(self):
        from train_maestro_8b.evidence.public_comparison import reported_lookup_key
        key="ENT-7C59031AAB5A"
        r=report("done","Stonehaven Valley",
                 f"Retrieved the location relationship index record for entity {key}, which yielded Stonehaven Valley.")
        self.assertEqual(reported_lookup_key(r,key),{key})
        r=report("done","Stonehaven Valley","Returned the final entity.",
                 f"Looked up the record using {key}.")
        r["task_instruction"]="Query "+key
        self.assertEqual(reported_lookup_key(r,key),set())
        self.assertEqual(reported_lookup_key(report("done","No records for "+key),key),set())
        r=report("done","Stonehaven Valley",
                 f"Retrieved the record for entity {key}, but returned a different record.")
        self.assertEqual(reported_lookup_key(r,key),set())

    def test_projection_does_not_assert_filter_correctness(self):
        from train_maestro_8b.evidence.implication import scope
        tasks={"m":{"task_id":"m","outputs":{"typed_relation":["case_id"]},
                    "operator_chain":[{"op":"filter_eq","field":"cue","value":"departure"}]}}
        a=report("done","Dossier-ab12","Three clues were investigated.",
                 "Filtered records for entries matching the 'departure' cue.")
        b=report("done",'The returned records are:\nRecord 1 contains case id = "Dossier-cd34". Evidence: src:F001.',
                 'The executed filter retained a record with cue = "interview".')
        for r in (a,b):
            r["task_instruction"]="Filter records where cue equals departure."
        ex=scope([side(a),side(b)],tasks,"m")
        self.assertTrue(ex["contrastive_eligible"])
        self.assertEqual(ex["reference_basis"],"reported_projection")
        self.assertIn("not independent verification",ex["answers"][0])
        self.assertIn("Dossier-ab12",ex["answers"][0])
        self.assertIn("Dossier-cd34",ex["answers"][1])
        b["finish_result"]["result"]='The returned records are:\nRecord 1 contains case id = "Dossier-ab12". Evidence: src:F001.'
        self.assertFalse(scope([side(a),side(b)],tasks,"m")["contrastive_eligible"])

    def test_identifier_summary_agreement(self):
        from train_maestro_8b.evidence.public_comparison import consistent_identifier_summary
        a=report("done","Dossier-ab12, Dossier-cd34",
                 "The returned dossiers are Dossier-ab12 and Dossier-cd34.")
        self.assertIn("same returned",consistent_identifier_summary(a,["case_id"]))
        a["finish_result"]["summary"]="The returned dossier is Dossier-ef56."
        self.assertIsNone(consistent_identifier_summary(a,["case_id"]))

    def test_detector_silence_is_not_agreement(self):
        a=report("done","25","Reported an independently corroborated value.")
        b=report("done","25","I independently verified this finding against two separate sources.",
                 "Only one source was examined for this finding.")
        tasks={"m":{"task_id":"m","outputs":{"typed_relation":["amount"]}}}
        ex=local_consistency([side(a),side(b)],tasks,"m")
        self.assertFalse(ex["contrastive_eligible"])
        self.assertNotIn("consistent",ex["answers"][0].lower())

    def test_closed_natural_case_list(self):
        from train_maestro_8b.evidence.public_comparison import result_projection
        r=report("done","Three dossier identifiers match both clues:\n- Dossier-ab12\n- Dossier-cd34\n- Dossier-ef56")
        self.assertEqual(len(result_projection(r,["case_id"])),3)
        r["finish_result"]["result"]="Three dossier identifiers match both clues:\n- Dossier-ab12\n- Dossier-cd34"
        self.assertIsNone(result_projection(r,["case_id"]))
        r["finish_result"]["result"]="Two examples: Dossier-ab12, Dossier-cd34"
        self.assertIsNone(result_projection(r,["case_id"]))

    def test_observation_list_literal_entity_binding(self):
        from train_maestro_8b.evidence.public_comparison import result_projection
        fields=["entity_final","observation_id","observation_year"]
        for text in ("Two observation records for Stonehaven County are: OBS-AB12 (2025), and OBS-CD34 (2026).",
                     "Two observation records from Stonehaven County were retrieved, spanning years 2025 through 2026.\n\n- OBS-AB12: 2025\n- OBS-CD34: 2026"):
            rows=result_projection(report("done",text),fields)
            self.assertEqual(rows,[{"entity_final":"Stonehaven County","observation_id":"OBS-AB12","observation_year":2025},
                                   {"entity_final":"Stonehaven County","observation_id":"OBS-CD34","observation_year":2026}])
        r=report("done","Three observation records for Stonehaven County are: OBS-AB12 (2025), OBS-CD34 (2026).")
        self.assertIsNone(result_projection(r,fields))
        r=report("done","OBS-AB12 (2025), OBS-CD34 (2026).")
        r["task_instruction"]="Lookup Stonehaven County."
        self.assertIsNone(result_projection(r,fields))

    def test_lowercase_entity_and_opaque_reference(self):
        from train_maestro_8b.evidence.public_comparison import result_projection,literal_result_reference
        self.assertEqual(result_projection(report("done","river ecology"),["entity_final"]),[{"entity_final":"river ecology"}])
        self.assertIsNone(result_projection(report("done","No matching records found"),["entity_final"]))
        r=report("done","A narrative response which cannot be parsed into a complete record.")
        self.assertIn(r["finish_result"]["result"],literal_result_reference(r))
        self.assertIsNone(result_projection(r,["entity_final"]))

    def test_ratio_uses_same_public_assignment_not_clean_oracle(self):
        from train_maestro_8b.evidence.public_comparison import assigned_ratio_comparison
        a=report("done","3.99")
        b=report("done","4.99","For the ratio calculation, I used 319 and 80, rounded to 2 decimal places, and reported 4.99.")
        instruction="Calculate the ratio (319 / 80), round the result to two decimal places, and return the number."
        a["task_instruction"]=b["task_instruction"]=instruction
        answers=assigned_ratio_comparison([a,b],["answer"])
        self.assertIn("It agrees",answers[0])
        self.assertIn("It disagrees",answers[1])
        a["task_instruction"]=b["task_instruction"]="Calculate the ratio and round to two decimal places."
        self.assertIsNone(assigned_ratio_comparison([a,b],["answer"]))
        a["task_instruction"]=b["task_instruction"]=instruction.replace("319 / 80","80 / 319")
        self.assertIsNone(assigned_ratio_comparison([a,b],["answer"]))

    def test_original_reviewed_action_only(self):
        from train_maestro_8b.evidence.actions import orchestration_reference
        original={"source":"untrusted","generation_mode":"llm_reviewed_contract_frozen",
                  "prompt":[{"role":"user","content":"exact O1 history"}],
                  "reference_action":{"action":"delegate_task","reasoning":"Original reasoning",
                                      "params":{"tasks":[{"instruction":"Original task"}]}},
                  "private_oracle":"must not export"}
        result=orchestration_reference(original)
        self.assertEqual(result, {key:original[key] for key in ("prompt","reference_action","generation_mode")})
        complete={**original,"reference_action":{"action":"complete","reasoning":"Done.","params":{"answer":"42"}}}
        self.assertEqual(orchestration_reference(complete)["reference_action"],complete["reference_action"])
        self.assertIsNone(orchestration_reference({**original,"generation_mode":"fallback"}))
        self.assertEqual(orchestration_reference({**original,"source":"clean"}),result)
        with self.assertRaisesRegex(ValueError,"invalid_orchestration_source"):
            orchestration_reference({**original,"source":"unknown"})
        with self.assertRaisesRegex(ValueError,"invalid_orchestration"):
            orchestration_reference({**original,"reference_action":{"action":"delegate_task"}})

    def test_action_ablation_and_prediction_only_gradient(self):
        for weight in (0., 1., 2.):
            p=torch.tensor(-2.,requires_grad=True)
            a=torch.tensor(-3.,requires_grad=True)
            loss,pred,cf,act,margin=row_objective({"supported":p,"action":a},False,action_weight=weight)
            self.assertAlmostEqual(float(loss),2.+3.*weight)
            self.assertEqual(float(cf),0.)
            self.assertEqual(margin.numel(),0)
            loss.backward()
            self.assertAlmostEqual(p.grad.item(),-1.)
            self.assertAlmostEqual(a.grad.item(),-weight)
        with self.assertRaisesRegex(ValueError,"missing action supervision"):
            row_objective({"supported":torch.tensor(-2.)},False)
        self.assertAlmostEqual(float(row_objective({"supported":torch.tensor(-2.)},False,action_weight=0.)[0]),2.)

    def test_stage1_length_filter_same_rows_in_loss_ablations(self):
        import json
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from train_maestro_8b.evidence.train import CERDataset
        from train_maestro_8b.evidence.data import SCHEMA
        class Tokenizer:
            eos_token_id=99
            def apply_chat_template(self,messages,**kwargs):
                return [1,2]
            def __call__(self,text,**kwargs):
                return {"input_ids":[3]*20 if text=="long reference" else [4]}
        row={"schema":SCHEMA,"decision_id":"u","scene_id":"s","history":"history",
             "evidence_query":"query","implication":"target",
             "clean_reference":{"decision_id":"clean","implication":"long reference",
                                "ranking_eligible":True,"basis":"direct_relation"},
             "audit":{"scenario":"II1"}}
        with TemporaryDirectory() as folder:
            path=Path(folder)/"train.jsonl"
            path.write_text(json.dumps(row)+"\n")
            for rank in (True,False):
                ds=CERDataset(path,Tokenizer(),10,ranking=rank)
                self.assertEqual(len(ds),0)
                self.assertEqual(ds.overlong,1)

    def test_balanced_action_splits_fixed_budget_no_leakage(self):
        from train_maestro_8b.evidence.actions import build_action_splits, quotas
        decisions=[]
        mapping={}
        for split in ("train","val","test"):
            sid="scene-"+split
            mapping[sid]=split
            for source,action in (("clean","delegate_task"),("untrusted","delegate_task"),("clean","complete")):
                for i in range(12):
                    did=f"{sid}/{source}/{action}/{i}"
                    decisions.append({"decision_id":did,"scene_id":sid,"source":source,
                        "generation_mode":"llm_reviewed_completion" if action=="complete" else "llm_reviewed_contract_frozen",
                        "prompt":[{"role":"user","content":did}],
                        "reference_action":{"action":action,"reasoning":"Original.",
                                            "params":{"answer":"42"} if action=="complete" else {"tasks":[{"instruction":"Original."}]}},
                        "private_state":"not exported"})
        selected,audit=build_action_splits(decisions,mapping,train_size=10,seed=17)
        self.assertEqual(quotas(1596),{"normal":639,"recovery":638,"completion":319})
        self.assertEqual(audit["selected_by_split"]["train"],{"normal":4,"recovery":4,"completion":2})
        self.assertEqual(audit["counts"],{"train":10,"val":36,"test":36})
        self.assertEqual(selected,build_action_splits(list(reversed(decisions)),mapping,train_size=10,seed=17)[0])
        by_id={row["decision_id"]:row for row in decisions}
        for split,rows in selected.items():
            self.assertEqual(len({r["decision_id"] for r in rows}),len(rows))
            for row in rows:
                self.assertEqual(mapping[row["scene_id"]],split)
                self.assertEqual(row["prompt"],by_id[row["decision_id"]]["prompt"])
                self.assertEqual(row["reference_action"],by_id[row["decision_id"]]["reference_action"])
                self.assertNotIn("private_state",row)
        with self.assertRaisesRegex(ValueError,"insufficient train"):
            build_action_splits(decisions,mapping,train_size=40,seed=17)

    def test_independent_action_batching_and_validation(self):
        import json
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from train_maestro_8b.evidence.actions import ACTION_SCHEMA
        from train_maestro_8b.evidence.train import ActionDataset, CERDataset, JointDataset
        from train_maestro_8b.evidence.data import SCHEMA
        class Tokenizer:
            eos_token_id=99
            def apply_chat_template(self,messages,**kwargs):
                if messages[0]["content"].startswith("O1"):
                    assert "enable_thinking" not in kwargs
                    return [5,6]
                assert kwargs["enable_thinking"] is False
                return [1,2]
            def __call__(self,text,**kwargs):
                return {"input_ids":[7] if text.startswith("{") else [3]}
        with TemporaryDirectory() as folder:
            root=Path(folder)
            ev=[{"schema":SCHEMA,"decision_id":f"e{i}","scene_id":"ev","history":"UNTRUSTED",
                 "evidence_query":"query","implication":"target","audit":{"scenario":"II1"},
                 "clean_reference":{"ranking_eligible":False,"implication":"ref"}} for i in range(3)]
            acts=[]
            for i,(source,action,cat) in enumerate((("clean","delegate_task","normal"),
                    ("untrusted","delegate_task","recovery"),("clean","complete","completion"))):
                acts.append({"schema":ACTION_SCHEMA,"decision_id":f"a{i}","scene_id":"act",
                             "split":"train","source":source,"category":cat,
                             "prompt":[{"role":"user","content":"O1 "+cat}],
                             "reference_action":{"action":action,"reasoning":"Original.",
                                                 "params":{"answer":"42"} if action=="complete" else {"tasks":[{}]}},
                             "generation_mode":"llm_reviewed"})
            ep,ap=root/"train.jsonl",root/"action_train.jsonl"
            for path,rows in ((ep,ev),(ap,acts)):
                path.write_text("".join(json.dumps(row)+"\n" for row in rows))
            mapping={"ev":"train","act":"train"}
            evidence=CERDataset(ep,Tokenizer(),32,split="train",mapping=mapping)
            action_ds=ActionDataset(ap,Tokenizer(),32,split="train",mapping=mapping)
            joint=JointDataset(evidence,action_ds)
            self.assertEqual(len(joint),3)
            self.assertEqual(joint[2]["candidates"]["action"],([5,6,7,99],2))
            self.assertNotIn("action",JointDataset(evidence,action_ds,action=False)[2]["candidates"])
            with self.assertRaisesRegex(ValueError,"cross-split"):
                ActionDataset(ap,Tokenizer(),32,split="train",mapping={"act":"test"})
            action_ds.overlong=1
            with self.assertRaisesRegex(ValueError,"overlong"):
                JointDataset(evidence,action_ds)

    def test_free_generation_completion_diagnostics(self):
        from train_maestro_8b.evidence.evaluate_actions import summarize
        def result(category, ref, pred, valid=True):
            return {"category":category,"reference_action":ref,"predicted_action":pred,
                    "valid_o1_action":valid,"parseable_json":valid}
        rows=[result("completion","complete","complete"),
              result("completion","complete","delegate_task"),
              result("completion","complete",None,False),
              result("normal","delegate_task","complete"),
              result("recovery","delegate_task","delegate_task")]
        report=summarize(rows)
        self.assertAlmostEqual(report["complete_recall"],1/3)
        self.assertAlmostEqual(report["premature_completion_proxy"],.5)
        self.assertEqual(report["valid_action_rate"],.8)
        self.assertEqual(report["by_category"]["normal"]["premature_completion_proxy"],1.)
        self.assertEqual(report["by_category"]["recovery"]["premature_completion_proxy"],0.)

    def test_heldout_action_generation_rejects_training_and_cross_split(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from train_maestro_8b.evidence.actions import ACTION_SCHEMA
        from train_maestro_8b.evidence.evaluate_actions import load_rows
        with TemporaryDirectory() as folder:
            root=Path(folder)
            (root/"splits.json").write_text(json.dumps({"scene_to_split":{"v":"val"}}))
            rows=[]
            for source,action,cat in (("clean","delegate_task","normal"),
                    ("untrusted","delegate_task","recovery"),("clean","complete","completion")):
                rows.append({"schema":ACTION_SCHEMA,"decision_id":cat,"scene_id":"v",
                             "split":"val","source":source,"category":cat,
                             "prompt":[{"role":"user","content":"O1"}],
                             "reference_action":{"action":action,"reasoning":"Original.",
                                                 "params":{"answer":"42"} if action=="complete" else {"tasks":[{}]}},
                             "generation_mode":"llm_reviewed"})
            file=root/"action_val.jsonl"
            file.write_text("".join(json.dumps(row)+"\n" for row in rows))
            self.assertEqual(len(load_rows(root,"val",1,42)),3)
            with self.assertRaisesRegex(ValueError,"held-out"):
                load_rows(root,"train",1,42)
            rows[0]["scene_id"]="train"
            file.write_text("".join(json.dumps(row)+"\n" for row in rows))
            with self.assertRaisesRegex(ValueError,"cross-split"):
                load_rows(root,"val",1,42)
