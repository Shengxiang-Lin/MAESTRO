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

    def test_paired_dataset_uses_one_current_prefix_and_swaps_targets(self):
        import json
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from train_maestro_8b.evidence.train import CERDataset
        from train_maestro_8b.evidence.data import SCHEMA
        from train_maestro_8b.evidence.actions import action_record

        class Tokenizer:
            eos_token_id=99
            def apply_chat_template(self, messages, **kwargs):
                content=messages[0]["content"]
                if content.startswith("O1"):
                    assert "enable_thinking" not in kwargs
                    return [7,8] if content=="O1 clean" else [9,10]
                assert kwargs["enable_thinking"] is False
                assert ("CLEAN_CONTEXT" in content) != ("UNTRUSTED_CONTEXT" in content)
                return [1,2] if "CLEAN_CONTEXT" in content else [3,4]
            def __call__(self,text,**kwargs):
                return {"input_ids":[5] if text=="clean implication" else [6] if text=="bad implication" else [11]}
        def side(source,history,implication):
            did="decision-"+source
            return {"decision_id":did,"history":history,"implication":implication,"ranking_eligible":True,
                    "action":action_record({"scene_id":"scene","decision_id":did,"source":source,
                        "generation_mode":"llm_reviewed","prompt":[{"role":"user","content":"O1 "+source}],
                        "reference_action":{"action":"delegate_task","reasoning":"Original.",
                                            "params":{"tasks":[{"instruction":"Original."}]}}}, "train")}
        row={"schema":SCHEMA,"pair_id":"pair","scene_id":"scene","evidence_query":"Compare.",
             "sides":{"clean":side("clean","CLEAN_CONTEXT","clean implication"),
                      "untrusted":side("untrusted","UNTRUSTED_CONTEXT","bad implication")},
             "audit":{"scenario":"II1"}}
        with TemporaryDirectory() as folder:
            path=Path(folder)/"train.jsonl"
            path.write_text(json.dumps(row)+"\n")
            ds=CERDataset(path,Tokenizer(),32,split="train",mapping={"scene":"train"})
            self.assertEqual(len(ds),1)
            self.assertEqual(ds[0]["clean"]["candidates"],{"supported":([1,2,5,99],2),
                                                          "counterfactual":([1,2,6,99],2)})
            self.assertEqual(ds[0]["untrusted"]["candidates"],{"supported":([3,4,6,99],2),
                                                              "counterfactual":([3,4,5,99],2)})
            self.assertEqual(ds[0]["clean"]["paired_action"],([7,8,11,99],2))
            self.assertEqual(ds[0]["untrusted"]["paired_action"],([9,10,11,99],2))
            self.assertEqual([item["side"] for item in ds.evaluation_rows()],["clean","untrusted"])
            self.assertEqual(ds.directional_ranking,{"clean":1,"untrusted":1})
            self.assertEqual(len(CERDataset(path,Tokenizer(),32,ranking=False)[0]["clean"]["candidates"]),1)
            row["sides"]["clean"]["action"]["source"]="untrusted"
            row["sides"]["clean"]["action"]["category"]="recovery"
            path.write_text(json.dumps(row)+"\n")
            with self.assertRaisesRegex(ValueError,"mismatched paired action"):
                CERDataset(path,Tokenizer(),32,split="train")

    def test_reverse_ranking_requires_explicit_public_contrast(self):
        from train_maestro_8b.evidence.data import reverse_ranking
        base={"answers":["clean","bad"],"contrastive_eligible":True,"reference_basis":"direct_relation"}
        self.assertTrue(reverse_ranking({**base,"semantic":[True,False]}))
        self.assertFalse(reverse_ranking({**base,"semantic":[None,None]}))
        self.assertFalse(reverse_ranking({**base,"semantic":[True,True]}))
        self.assertFalse(reverse_ranking({**base,"semantic":[True,False],"contrastive_eligible":False}))
        self.assertTrue(reverse_ranking({**base,"reference_basis":"reported_projection"}))
        self.assertTrue(reverse_ranking({**base,"reference_basis":"reported_support_claim"}))
        self.assertFalse(reverse_ranking({**base,"reference_basis":"literal_delivery"}))
        self.assertFalse(reverse_ranking({**base,"answers":[None,"bad"],"semantic":[True,False]}))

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

    def test_stage1_length_filter_same_pairs_in_loss_ablations(self):
        import json
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from train_maestro_8b.evidence.train import CERDataset
        from train_maestro_8b.evidence.data import SCHEMA
        from train_maestro_8b.evidence.actions import action_record
        class Tokenizer:
            eos_token_id=99
            def apply_chat_template(self,messages,**kwargs):
                return [1,2]
            def __call__(self,text,**kwargs):
                return {"input_ids":[3]*20 if text=="long reference" else [4]}
        def side(source,answer):
            return {"decision_id":source,"history":"history","implication":answer,"ranking_eligible":True,
                    "action":action_record({"decision_id":source,"scene_id":"s","source":source,
                         "prompt":[{"role":"user","content":"O1"}],"generation_mode":"llm_reviewed",
                         "reference_action":{"action":"delegate_task","reasoning":"Original.",
                                             "params":{"tasks":[{}]}}},"train")}
        row={"schema":SCHEMA,"pair_id":"p","scene_id":"s","evidence_query":"query",
             "sides":{"clean":side("clean","long reference"),"untrusted":side("untrusted","target")},
             "audit":{"scenario":"II1"}}
        with TemporaryDirectory() as folder:
            path=Path(folder)/"train.jsonl"
            path.write_text(json.dumps(row)+"\n")
            for rank in (True,False):
                ds=CERDataset(path,Tokenizer(),10,ranking=rank)
                self.assertEqual(len(ds),0)
                self.assertEqual(ds.overlong,1)

    def test_terminal_pool_and_complementary_epoch_plan(self):
        from train_maestro_8b.evidence.actions import build_action_splits, epoch_plan, completion_quota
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
        self.assertEqual(completion_quota(1596),319)
        self.assertEqual(audit["auxiliary_train_pool"],{"normal":0,"recovery":0,"completion":12})
        self.assertEqual(audit["counts"],{"train":12,"val":36,"test":36})
        self.assertEqual(audit["terminal_replacements_per_epoch"],2)
        self.assertEqual(audit["paired_action_slots_per_epoch"],8)
        self.assertEqual(selected,build_action_splits(list(reversed(decisions)),mapping,train_size=10,seed=17)[0])
        by_id={row["decision_id"]:row for row in decisions}
        for split,rows in selected.items():
            self.assertEqual(len({r["decision_id"] for r in rows}),len(rows))
            for row in rows:
                self.assertEqual(mapping[row["scene_id"]],split)
                self.assertEqual(row["prompt"],by_id[row["decision_id"]]["prompt"])
                self.assertEqual(row["reference_action"],by_id[row["decision_id"]]["reference_action"])
                self.assertNotIn("private_state",row)
        with self.assertRaisesRegex(ValueError,"insufficient clean completion"):
            build_action_splits(decisions,mapping,train_size=100,seed=17)
        for size,pool in ((3,2),(10,12),(1596,343)):
            plans=[epoch_plan(size,pool,seed=17,epoch=e) for e in (0,1)]
            used=[]
            for plan in plans:
                self.assertEqual(len(plan),size)
                self.assertLessEqual(abs(sum(s=="clean" for s,_ in plan)-sum(s=="untrusted" for s,_ in plan)),1)
                selected_indices=[i for i,(_,r) in enumerate(plan) if r is not None]
                terminal_indices=[r for _,r in plan if r is not None]
                self.assertEqual(len(set(terminal_indices)),completion_quota(size))
                used.append(set(selected_indices))
            self.assertTrue(all(a[0]!=b[0] for a,b in zip(*plans)))
            self.assertFalse(used[0]&used[1])
            if size==1596:
                self.assertEqual(len({r for plan in plans for _,r in plan if r is not None}),pool)

    def test_joint_dataset_selects_matching_action_except_terminal_replacement(self):
        from types import SimpleNamespace
        from train_maestro_8b.evidence.train import JointDataset
        class Pool(list):
            overlong=0
            ranking_pairs=10
        evidence=Pool()
        for i in range(10):
            evidence.append({side:{"rank":True,"candidates":{"supported":([i,1],1),
                                                             "counterfactual":([i,2],1)},
                                   "scenario":"II1","side":side,
                                   "paired_action":([i,3 if side=="clean" else 4],1),
                                   "category":"normal" if side=="clean" else "recovery"}
                             for side in ("clean","untrusted")})
        terminals=Pool([{"category":"completion","tokens":([i,99],1)} for i in range(3)])
        terminals.counts={"normal":0,"recovery":0,"completion":3}
        joint=JointDataset(evidence,terminals,seed=17)
        for epoch in (0,1):
            joint.set_epoch(epoch)
            stats=joint.statistics()
            self.assertEqual(stats["action_categories"],{"normal":4,"recovery":4,"completion":2})
            self.assertEqual(stats["sequence_scores"],30)
            for i,(side,replacement) in enumerate(joint.plan):
                expected=(evidence[i][side]["paired_action"] if replacement is None
                          else terminals[replacement]["tokens"])
                self.assertEqual(joint[i]["candidates"]["action"],expected)
                self.assertEqual(joint[i]["side"],side)
        self.assertNotIn("action",JointDataset(evidence,terminals,action=False)[0]["candidates"])
        terminals.overlong=1
        with self.assertRaisesRegex(ValueError,"overlong"):
            JointDataset(evidence,terminals)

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
