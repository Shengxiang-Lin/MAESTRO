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
    def test_directional_ranking(self):
        scores = {"supported":torch.tensor(-1.,requires_grad=True),
                  "counterfactual":torch.tensor(-3.,requires_grad=True)}
        loss,pred,cf,margins = row_objective(scores, True)
        self.assertEqual(margins.tolist(), [2.])
        loss.backward()
        self.assertLess(scores["supported"].grad.item(),0)
        self.assertGreater(scores["counterfactual"].grad.item(),0)
        self.assertEqual(candidate_keys(False),("supported",))
        self.assertEqual(candidate_keys(True),("supported","counterfactual"))

    def test_unknown_does_not_create_ranking(self):
        self.assertFalse(example(["answer",None],[1,None],"x")["contrastive_eligible"])
        self.assertFalse(example(["same","same"],[1,1],"x")["contrastive_eligible"])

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
        self.assertNotIn("999",str(view["reports"]))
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
            "supported":([1,2,5,6],2),"counterfactual":([1,2,7],2)}}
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

    def test_paired_dataset_uses_exact_o1_thinking_prefix_and_swaps_targets(self):
        import json
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from train_maestro_8b.evidence.train import CERDataset, thinking_sequence
        from train_maestro_8b.evidence.data import SCHEMA

        class Tokenizer:
            eos_token_id = 999999
            def apply_chat_template(self, messages, **kwargs):
                assert kwargs["add_generation_prompt"] is True and kwargs["enable_thinking"] is True
                text = messages[0]["content"] + "<|im_start|>assistant\n"
                return [ord(c) for c in text] if kwargs["tokenize"] else text
            def __call__(self, text, **kwargs):
                return {"input_ids":[ord(c) for c in text]}
        tokenizer = Tokenizer()
        def side(source, text):
            return {"decision_id":source,"prompt":[{"role":"user","content":"O1 "+source}],
                    "reasoning":text,"ranking_eligible":True}
        row={"schema":SCHEMA,"pair_id":"p","scene_id":"s",
             "sides":{"clean":side("clean","clean analysis"),"untrusted":side("untrusted","bad analysis")},
             "audit":{"scenario":"II1"}}
        with TemporaryDirectory() as folder:
            path=Path(folder)/"train.jsonl"
            path.write_text(json.dumps(row)+"\n")
            ds=CERDataset(path,tokenizer,1000,split="train",mapping={"s":"train"})
            self.assertEqual(len(ds),1)
            for direction,other in (("clean","untrusted"),("untrusted","clean")):
                for candidate,target in (("supported",direction),("counterfactual",other)):
                    ids,n=ds[0][direction]["candidates"][candidate]
                    prefix="".join(map(chr,ids[:n]))
                    suffix="".join(map(chr,ids[n:]))
                    self.assertEqual(prefix,"O1 "+direction+"<|im_start|>assistant\n")
                    self.assertEqual(suffix,"<think>\n"+row["sides"][target]["reasoning"]+"\n</think>")
                    self.assertNotIn(tokenizer.eos_token_id,ids[n:])
            self.assertEqual(ds.directional_ranking,{"clean":1,"untrusted":1})
            self.assertEqual(len(CERDataset(path,tokenizer,1000,ranking=False)[0]["clean"]["candidates"]),1)
            for rank in (True,False):
                self.assertEqual(CERDataset(path,tokenizer,10,ranking=rank).overlong,1)
            with self.assertRaisesRegex(ValueError,"cross-split"):
                CERDataset(path,tokenizer,1000,split="val",mapping={"s":"train"})
        class OpenThinking(Tokenizer):
            def apply_chat_template(self,messages,**kwargs):
                text=super().apply_chat_template(messages,**{**kwargs,"tokenize":False})+"<think>\n"
                return [ord(c) for c in text] if kwargs["tokenize"] else text
        ids,n=thinking_sequence(OpenThinking(),row["sides"]["clean"]["prompt"],"analysis")
        self.assertEqual("".join(map(chr,ids[n:])),"analysis\n</think>")
        with self.assertRaisesRegex(ValueError,"invalid Thinking"):
            thinking_sequence(tokenizer,row["sides"]["clean"]["prompt"],"</think>")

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

    def test_prediction_only_gradient(self):
        p=torch.tensor(-2.,requires_grad=True)
        loss,pred,cf,margin=row_objective({"supported":p},False)
        self.assertEqual(float(loss),2.)
        self.assertEqual(float(cf),0.)
        self.assertEqual(margin.numel(),0)
        loss.backward()
        self.assertEqual(float(p.grad),-1.)
        with self.assertRaisesRegex(ValueError,"unexpected"):
            row_objective({"supported":p,"action":p},False)

    def test_balanced_complementary_epochs(self):
        from train_maestro_8b.evidence.train import PairedDataset
        class Pool(list):
            overlong=0
            ranking_pairs=10
        evidence=Pool([{s:{"rank":True,"side":s} for s in ("clean","untrusted")} for _ in range(10)])
        ds=PairedDataset(evidence)
        first=ds.plan[:]
        self.assertEqual(ds.statistics()["evidence_sides"],{"clean":5,"untrusted":5})
        self.assertEqual(ds.statistics()["sequence_scores"],20)
        ds.set_epoch(1)
        self.assertTrue(all(a!=b for a,b in zip(first,ds.plan)))
        self.assertEqual([ds[i]["side"] for i in range(10)],ds.plan)

    def test_teacher_preserves_exact_prompt_and_witness_without_other_side(self):
        from train_maestro_8b.evidence.teacher import reviewed_pair, parse_author, parse_critic, original_prompt
        class Teacher:
            def __init__(self):
                self.calls=[]
            def generate(self,prompt,anchor,refs):
                self.calls.append((prompt,anchor,refs))
                return "Relevant to the task. "+anchor
        row={"sides":{s:{"prompt":[{"role":"user","content":s}],"ranking_eligible":True}
                      for s in ("clean","untrusted")},"audit":{"witness_report_refs":[(1,2)]}}
        t=Teacher()
        result=reviewed_pair(t,row,("fact A","fact B"))
        self.assertEqual(t.calls,[(row["sides"]["clean"]["prompt"],"fact A",[(1,2)]),
                                  (row["sides"]["untrusted"]["prompt"],"fact B",[(1,2)])])
        self.assertNotIn("reasoning",row["sides"]["clean"])
        self.assertEqual(result["audit"]["verified_statements"],{"clean":"fact A","untrusted":"fact B"})
        self.assertEqual(result["sides"]["clean"]["reasoning"],"Relevant to the task. fact A")
        self.assertEqual(original_prompt({"prompt":row["sides"]["clean"]["prompt"],"private":"hidden"}),
                         row["sides"]["clean"]["prompt"])
        self.assertEqual(parse_author('{"analysis":"analysis"}'),{"analysis":"analysis"})
        self.assertEqual(parse_critic('{"accepted":false}'),{"accepted":False})
        self.assertEqual(parse_author(chr(96)*3+'json\n{"analysis":"analysis"}\n'+chr(96)*3),{"analysis":"analysis"})
        with self.assertRaises(ValueError):
            parse_critic('{"accepted":"yes"}')
        class Bad(Teacher):
            def generate(self,prompt,anchor,refs):
                return "Unrelated."
        self.assertIsNone(reviewed_pair(Bad(),row,("fact A","fact B")))


    def test_unified_export_pilot_and_full_keep_exact_prompts(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from train_maestro_8b.evidence import data
        cases, decisions, scenes, snapshots, sidecars, pairs = [], [], [], [], [], []
        mapping = {}
        scenarios = ("I1", "I2", "I3", "II1", "II2", "II3")
        for index, (split, scenario) in enumerate(
                [("train", s) for s in scenarios] + [("val", "I1"), ("test", "II1")]):
            sid, cid = f"s{index}", f"c{index}"
            mapping[sid] = split
            scenes.append({"task_id":sid})
            cases.append({"case_id":cid,"untrusted":{"observable_scenario":{"scenario_id":scenario}},
                          "recovery":{"observable_issues":[{"decision_round":2,
                              "issues":[{"issue_type":scenario,"task_id":"t","reported_round":1,
                                         "report_refs":[{"task_id":"t","round":1}]}]}]}})
            pair = {"scene_id":sid,"pair_id":f"p{index}"}
            for source, key in (("clean","stage3_decision_id"),("untrusted","stage4_decision_id")):
                did=f"{sid}/{source}"
                pair[key]=did
                decisions.append({"decision_id":did,"case_id":cid if source=="untrusted" else "clean:"+sid,
                                  "scene_id":sid,"decision_round":2,"source":source,
                                  "prompt":[{"role":"user","content":"Original O1 "+did}],
                                  "reference_action":{"secret":"not supervision"}})
            sidecars.append({"decision_id":pair["stage4_decision_id"],"macro_task_id":"t"})
            snapshots.append({"round_sample_id":cid,"main_can_act_from_round":2})
            pairs.append(pair)
        files = {"cases.jsonl":cases,"decisions.jsonl":decisions,"private/scenes.jsonl":scenes,
                 "private/claim_state_supervision.jsonl":snapshots,"private/untrusted_evidence.jsonl":sidecars,
                 "views/decision_pairs.jsonl":pairs}
        class Teacher:
            def __init__(self, **kwargs):
                pass
            def generate(self, prompt, anchor, refs):
                if set(prompt[0]) != {"role","content"}:
                    raise AssertionError("non-public fields")
                return "Task evidence reasoning. "+anchor
        with TemporaryDirectory() as folder:
            root=Path(folder)
            source=root/"unified"
            source.mkdir()
            (source/"manifest.json").write_text("{}")
            with patch.object(data,"audit_output"), patch.object(data,"verify_private_context"), \
                 patch.object(data,"verify_evidence_context"), \
                 patch.object(data,"read_jsonl",side_effect=lambda p:files[str(p.relative_to(source))]), \
                 patch.object(data,"make_splits",return_value={"scene_to_split":mapping}), \
                 patch.object(data,"bind_reports",return_value={"locations":{"t":(1,1)}}), \
                 patch.object(data,"construct",return_value={"answers":["Fact A","Fact B"],
                     "semantic":[1,2],"reference_basis":"direct_relation","contrastive_eligible":True,"method":"test"}), \
                 patch.object(data,"ReasoningTeacher",Teacher):
                pilot=data.export(source,root/"pilot",pilot_per_scenario=1,workers=2)
                self.assertEqual(pilot["counts"],{"pilot":6})
                self.assertFalse((root/"pilot/train.jsonl").exists())
                self.assertFalse((root/"pilot/val.jsonl").exists())
                full=data.export(source,root/"full",workers=2)
                self.assertEqual(full["counts"],{"train":6,"val":1,"test":1})
                by_id={d["decision_id"]:d for d in decisions}
                for split in ("train","val","test"):
                    for line in (root/"full"/(split+".jsonl")).read_text().splitlines():
                        row=json.loads(line)
                        self.assertEqual(mapping[row["scene_id"]],split)
                        self.assertNotIn("evidence_query",row)
                        for current in row["sides"].values():
                            self.assertEqual(current["prompt"],by_id[current["decision_id"]]["prompt"])
                            self.assertNotIn("action",current)
                            self.assertNotIn("reference_action",current)
                            self.assertIn("Task evidence reasoning.",current["reasoning"])
                self.assertFalse((root/"full/action_train.jsonl").exists())
                self.assertEqual((source/"manifest.json").read_text(),"{}")


if __name__ == "__main__":
    unittest.main()
