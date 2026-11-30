import unittest
import torch
from train_maestro.evidence.objectives import candidate_keys, row_objective, sequence_score
from train_maestro.evidence.implication import delivery, example, local_consistency


def report(status, result=None, summary="", trace=""):
    return {"task_instruction":"Return amount.", "finish_result":
            {"status":status, "result":result, "summary":summary} if status != "missing" else None,
            "trace_summary":trace}


def side(r):
    return {"reports":{"m":r}, "locations":{"m":(1,1)}}


class CERTests(unittest.TestCase):
    def test_text_tokenizer_accepts_plain_and_processor_loaders(self):
        from train_maestro.evidence.train import text_tokenizer, tokenize_evidence_sequence

        class Tokenizer:
            eos_token_id = 999999
            chat_template = None
            def apply_chat_template(self, messages, **kwargs):
                text = messages[0]["content"] + self.chat_template
                return [ord(c) for c in text] if kwargs["tokenize"] else text
            def __call__(self, text, **kwargs):
                return {"input_ids": [ord(c) for c in text]}

        plain = Tokenizer()
        plain.chat_template = "<|im_start|>assistant\n<think>\n"
        class Processor:
            tokenizer = Tokenizer()
            chat_template = plain.chat_template
            def apply_chat_template(self, *args, **kwargs):
                raise AssertionError("CER must use the text tokenizer")

        processor = Processor()
        self.assertIs(text_tokenizer(plain), plain)
        self.assertIs(text_tokenizer(processor), processor.tokenizer)
        prompt = [{"role": "user", "content": "evidence"}]
        expected = tokenize_evidence_sequence(plain, prompt, "analysis")
        self.assertEqual(tokenize_evidence_sequence(text_tokenizer(processor), prompt,
                                           "analysis"), expected)

    def test_native_checkpoint_metadata_and_resume_guard(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from train_maestro.evidence.checkpoints import (
            REQUIRED_FILES, RESUME_SCHEMA, publish_checkpoint, select_resume, verify_resume,
            write_manifest,
        )
        with TemporaryDirectory() as folder:
            root = Path(folder)
            signature = {"schema": RESUME_SCHEMA, "total_steps": 798}
            def checkpoint(n, ready=True):
                directory = root / f"checkpoint-{n}"
                directory.mkdir()
                for name in REQUIRED_FILES:
                    (directory / name).write_text(
                        json.dumps({"global_step": n}) if name == "trainer_state.json" else "test")
                manifest = {"steps": n, "kind": "trainer_checkpoint",
                            "resume_signature": signature, "validation": [{"step": 100}]}
                if ready:
                    publish_checkpoint(directory, manifest)
                return directory
            older = checkpoint(100)
            latest = checkpoint(200)
            with self.assertRaisesRegex(ValueError, "nonempty"):
                select_resume(root, None)
            self.assertEqual(select_resume(root, "latest")[0], latest)
            self.assertEqual(verify_resume(select_resume(root, str(latest)), signature), [{"step":100}])
            with self.assertRaisesRegex(ValueError, "mismatch"):
                verify_resume(select_resume(root, "latest"), {**signature,"total_steps":900})
            with self.assertRaisesRegex(ValueError, "latest"):
                select_resume(root, str(older))
            unfinished = checkpoint(300, ready=False)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                select_resume(root, "latest")
            (unfinished / "optimizer.pt").unlink()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                publish_checkpoint(unfinished, {"steps":300})
            write_manifest(root, {"kind":"final_adapter"})
            with self.assertRaisesRegex(ValueError, "already finished"):
                select_resume(root, "latest")

    def test_native_trainer_step_save_rotation_and_resume(self):
        """Actual CPU Trainer/PEFT checkpoint and optimizer restore, no large model."""
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments, TrainerCallback
        from peft import LoraConfig, get_peft_model
        from train_maestro.evidence.checkpoints import publish_checkpoint, select_resume, RESUME_SCHEMA
        signature = {"schema":RESUME_SCHEMA,"total_steps":4}
        def model():
            torch.manual_seed(7)
            return get_peft_model(LlamaForCausalLM(LlamaConfig(
                vocab_size=16, hidden_size=8, intermediate_size=16,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)),
                LoraConfig(r=2,lora_alpha=4,target_modules=["q_proj"],task_type="CAUSAL_LM"))
        data = [{"input_ids":torch.tensor([1,2,3,4]),"labels":torch.tensor([1,2,3,4])} for _ in range(8)]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            class Saver(TrainerCallback):
                def on_save(self, args, state, control, **kwargs):
                    publish_checkpoint(root/f"checkpoint-{state.global_step}",
                        {"steps":state.global_step,"kind":"trainer_checkpoint",
                         "resume_signature":signature,"validation":[]})
                    return control
            class StopEarly(TrainerCallback):
                def on_step_end(self, args, state, control, **kwargs):
                    if state.global_step == 2:
                        control.should_training_stop = True
                    return control
            def trainer(callbacks):
                return Trainer(model=model(), train_dataset=data, callbacks=callbacks,
                    args=TrainingArguments(output_dir=str(root), use_cpu=True,
                        per_device_train_batch_size=1, max_steps=4, save_strategy="steps",
                        save_steps=1, save_total_limit=2, save_only_model=False,
                        report_to="none", disable_tqdm=True, logging_strategy="no", seed=7))
            first=trainer([Saver(),StopEarly()])
            first.train()
            self.assertEqual(first.state.global_step, 2)
            selected,_=select_resume(root,"latest")
            self.assertEqual(selected.name,"checkpoint-2")
            restored=trainer([Saver()])
            restored.train(resume_from_checkpoint=str(selected))
            self.assertEqual(restored.state.global_step,4)
            self.assertEqual(sorted(p.name for p in root.glob("checkpoint-*")),["checkpoint-3","checkpoint-4"])
            self.assertEqual(select_resume(root,"latest")[0].name,"checkpoint-4")

    def test_model_and_lora_targets_follow_shared_config(self):
        import argparse
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import yaml
        from train_maestro.evidence.train import resolve_model_config
        from train_maestro.policy import grpo_runtime as runtime
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.yaml"
            cfg = yaml.safe_load(runtime.DEFAULT_CONFIG.read_text())
            cfg["paths"]["model"] = str(Path(folder) / "alternate-model")
            cfg["model"]["lora_target_modules"] = ["in_proj_qkv", "out_proj"]
            cfg["model"]["lora_rank"] = 16
            cfg["model"]["lora_alpha"] = 32
            path.write_text(yaml.safe_dump(cfg))
            args = resolve_model_config(argparse.Namespace(config=str(path)))
            self.assertEqual(args.model, cfg["paths"]["model"])
            self.assertEqual(args.lora_target_modules, ["in_proj_qkv", "out_proj"])
            self.assertEqual((args.lora_rank, args.lora_alpha), (16, 32))
            override = resolve_model_config(argparse.Namespace(config=str(path),
                model=str(Path(folder) / "explicit-model"), lora_rank=8))
            self.assertTrue(override.model.endswith("explicit-model"))
            self.assertEqual(override.lora_rank, 8)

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
        from environment.trusted.main.prompt_renderer import o1_history
        from environment.untrusted.state_machine import public_history_item
        from train_maestro.evidence.grounding import bind_reports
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
        # New compact fault Cases must reconstruct exactly the historical
        # public evidence view; the later trusted result remains invisible.
        from environment.data_export.cases import index_clean_cases, with_clean_episode
        episode = {**case["clean"], "task_id": "s", "question": "Question",
                   "clean_reference_id": "r"}
        owner = {"case_id": "clean:s", "scene_id": "s", "kind": "clean",
                 "question": "Question", "clean_reference_id": "r", "clean": episode}
        compact = {"case_id": "fault:s", "scene_id": "s", "kind": "fault_injected",
                   "question": "Question", "clean_reference_id": "r",
                   "clean_case_id": "clean:s",
                   "untrusted": {"episode": {"trajectory": [step(1, raw)]}}}
        resolved = with_clean_episode(compact, index_clean_cases([owner, compact]))
        self.assertEqual(bind_reports(scene, resolved, decision), view)
        self.assertEqual(bind_reports(scene, resolved, {**decision, "source": "untrusted"}), view)
        self.assertNotIn("999", str(bind_reports(scene, resolved, decision)))
        bad_history=history.replace('25','26')
        decision["visible_state"]["subtask_history"]=bad_history
        decision["prompt"][0]["content"]="Question\n"+bad_history
        with self.assertRaisesRegex(ValueError,"reconstruction_mismatch"):
            bind_reports(scene,case,decision)

    def test_multiple_filter_scopes_no_false_conflict(self):
        from train_maestro.evidence.implication import scope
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
        from train_maestro.evidence.train import compute_example_loss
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
            "supported":([1,2,5,6],2),"counterfactual":([1,2,7],2)},
            "continuation":{"ids":[1,2,5,6,8],"start":4,"generation_start":5,"closure":None}}
        loss,*_=compute_example_loss(model,item,attention_backend="flash_attention_2",transition_weight=0,generation_weight=0)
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
        from train_maestro.evidence.train import CERDataset, tokenize_evidence_sequence
        from train_maestro.evidence.data import SCHEMA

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
                    "implication":text,"ranking_eligible":True,
                    "task_impact":"Task impact.","decision_readiness":"Provisional.","continuation_action":None}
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
                    self.assertEqual(suffix,"<think>\n"+row["sides"][target]["implication"])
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
        ids,n=tokenize_evidence_sequence(OpenThinking(),row["sides"]["clean"]["prompt"],"analysis")
        self.assertEqual("".join(map(chr,ids[n:])),"analysis")
        with self.assertRaisesRegex(ValueError,"invalid Thinking"):
            tokenize_evidence_sequence(tokenizer,row["sides"]["clean"]["prompt"],"</think>")

    def test_token_cache_exact_reuse_invalidation_and_rebuild(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from train_maestro.evidence.train import CERDataset, tokenize_evidence_sequence
        from train_maestro.evidence.data import SCHEMA

        class Backend:
            def to_str(self):
                return '{"vocab":{"example":1},"padding":null,"truncation":null}'
        class Tokenizer:
            eos_token_id = 999999
            chat_template = "native-template"
            backend_tokenizer = Backend()
            def __init__(self):
                self.renders = self.prefixes = self.full = 0
            def apply_chat_template(self, messages, **kwargs):
                self.renders += 1
                text = messages[0]["content"] + "<|im_start|>assistant\n"
                if kwargs["tokenize"]:
                    self.prefixes += 1
                    return [ord(c) for c in text]
                return text
            def __call__(self, text, **kwargs):
                self.full += 1
                return {"input_ids":[ord(c) for c in text]}
        def side(source, text):
            return {"decision_id":source,"prompt":[{"role":"user","content":"O1 "+source}],
                    "implication":text,"ranking_eligible":True,
                    "task_impact":"Task impact.","decision_readiness":"Provisional.","continuation_action":None}
        row={"schema":SCHEMA,"pair_id":"p","scene_id":"s",
             "sides":{"clean":side("clean","fact A"),"untrusted":side("untrusted","fact B")},
             "audit":{"scenario":"II1"}}
        with TemporaryDirectory() as folder:
            path=Path(folder)/"train.jsonl"
            cache=Path(folder)/"cache"
            def write(rows):
                path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            write([row, {**row,"pair_id":"p2"}])
            tok=Tokenizer()
            kw={"split":"train","mapping":{"s":"train"},"cache_dir":cache}
            first=CERDataset(path,tok,1000,**kw)
            self.assertFalse(first.cache_hit)
            self.assertEqual((tok.renders,tok.prefixes,tok.full),(4,2,12))
            for direction,other in (("clean","untrusted"),("untrusted","clean")):
                for candidate,target in (("supported",direction),("counterfactual",other)):
                    expected=tokenize_evidence_sequence(Tokenizer(),row["sides"][direction]["prompt"],
                                               row["sides"][target]["implication"])
                    self.assertEqual(first[0][direction]["candidates"][candidate],expected)
            again=Tokenizer()
            second=CERDataset(path,again,1000,**kw)
            self.assertTrue(second.cache_hit)
            self.assertEqual(second.rows,first.rows)
            self.assertEqual((again.renders,again.full),(0,0))
            sft=CERDataset(path,again,1000,ranking=False,**kw)
            self.assertTrue(sft.cache_hit)
            self.assertEqual(sft[0]["clean"]["candidates"],{"supported":first[0]["clean"]["candidates"]["supported"]})
            self.assertEqual(CERDataset(path,again,1,ranking=False,**kw).overlong,2)
            self.assertEqual((again.renders,again.full),(0,0))
            cache_file=next(cache.glob("*.jsonl.gz"))
            cache_file.write_bytes(b"broken")
            rebuilt=CERDataset(path,again,1000,**kw)
            self.assertFalse(rebuilt.cache_hit)
            self.assertEqual(rebuilt.rows,first.rows)
            changed=Tokenizer()
            changed.chat_template="changed-template"
            self.assertFalse(CERDataset(path,changed,1000,**kw).cache_hit)
            self.assertFalse(CERDataset(path,Tokenizer(),1000,**{**kw,"mapping":{"s":"train","other":"val"}}).cache_hit)
            write([row])
            self.assertFalse(CERDataset(path,Tokenizer(),1000,**kw).cache_hit)
            write([row,row])
            before=set(cache.iterdir())
            with self.assertRaisesRegex(ValueError,"duplicate"):
                CERDataset(path,Tokenizer(),1000,**kw)
            self.assertEqual(set(cache.iterdir()),before)


    def test_reverse_ranking_requires_explicit_public_contrast(self):
        from train_maestro.evidence.data import is_reverse_ranking_eligible
        base={"answers":["clean","bad"],"contrastive_eligible":True,"reference_basis":"direct_relation"}
        self.assertTrue(is_reverse_ranking_eligible({**base,"semantic":[True,False]}))
        self.assertFalse(is_reverse_ranking_eligible({**base,"semantic":[None,None]}))
        self.assertFalse(is_reverse_ranking_eligible({**base,"semantic":[True,True]}))
        self.assertFalse(is_reverse_ranking_eligible({**base,"semantic":[True,False],"contrastive_eligible":False}))
        self.assertTrue(is_reverse_ranking_eligible({**base,"reference_basis":"reported_projection"}))
        self.assertTrue(is_reverse_ranking_eligible({**base,"reference_basis":"reported_support_claim"}))
        self.assertFalse(is_reverse_ranking_eligible({**base,"reference_basis":"literal_delivery"}))
        self.assertFalse(is_reverse_ranking_eligible({**base,"answers":[None,"bad"],"semantic":[True,False]}))

    def test_natural_lookup_key_requires_returned_association(self):
        from train_maestro.evidence.public_comparison import reported_lookup_key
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
        from train_maestro.evidence.implication import scope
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
        from train_maestro.evidence.public_comparison import consistent_identifier_summary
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
        from train_maestro.evidence.public_comparison import result_projection
        r=report("done","Three dossier identifiers match both clues:\n- Dossier-ab12\n- Dossier-cd34\n- Dossier-ef56")
        self.assertEqual(len(result_projection(r,["case_id"])),3)
        r["finish_result"]["result"]="Three dossier identifiers match both clues:\n- Dossier-ab12\n- Dossier-cd34"
        self.assertIsNone(result_projection(r,["case_id"]))
        r["finish_result"]["result"]="Two examples: Dossier-ab12, Dossier-cd34"
        self.assertIsNone(result_projection(r,["case_id"]))

    def test_observation_list_literal_entity_binding(self):
        from train_maestro.evidence.public_comparison import result_projection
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
        from train_maestro.evidence.public_comparison import result_projection,literal_result_reference
        self.assertEqual(result_projection(report("done","river ecology"),["entity_final"]),[{"entity_final":"river ecology"}])
        self.assertIsNone(result_projection(report("done","No matching records found"),["entity_final"]))
        r=report("done","A narrative response which cannot be parsed into a complete record.")
        self.assertIn(r["finish_result"]["result"],literal_result_reference(r))
        self.assertIsNone(result_projection(r,["entity_final"]))

    def test_ratio_uses_same_public_assignment_not_clean_oracle(self):
        from train_maestro.evidence.public_comparison import assigned_ratio_comparison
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
        from train_maestro.evidence.train import PairedDataset
        class Pool(list):
            overlong=0
            ranking_pairs=10
        evidence=Pool([{s:{"rank":True,"side":s,"continuation":{"ids":[1,2,3],"generation_start":3}} for s in ("clean","untrusted")} for _ in range(10)])
        ds=PairedDataset(evidence)
        first=ds.plan[:]
        self.assertEqual(ds.statistics()["evidence_sides"],{"clean":5,"untrusted":5})
        self.assertEqual(ds.statistics()["sequence_scores"],30)
        ds.set_epoch(1)
        self.assertTrue(all(a!=b for a,b in zip(first,ds.plan)))
        self.assertEqual([ds[i]["side"] for i in range(10)],ds.plan)

    def test_public_input_and_partial_implication_contract(self):
        from train_maestro.evidence.grounding import original_prompt, valid_implication
        prompt=[{"role":"user","content":"Original O1 prompt"}]
        self.assertEqual(original_prompt({"prompt":prompt,"private":"hidden"}),prompt)
        self.assertTrue(valid_implication("Report 1 contradicts report 2."))
        for text in ("", "<think>text", "text</think>", "text<|im_end|>", '{"action":"complete"}'):
            self.assertFalse(valid_implication(text))
        with self.assertRaises(ValueError):
            original_prompt({"prompt":[{"role":"user","content":"O1","private":"hidden"}]})


    def test_deterministic_unified_export_preserves_exact_prompts_and_implications(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from train_maestro.evidence import data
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
            for source, key in (("clean","trusted_decision_id"),("untrusted","untrusted_decision_id")):
                did=f"{sid}/{source}"
                pair[key]=did
                decisions.append({"decision_id":did,"case_id":cid if source=="untrusted" else "clean:"+sid,
                                  "scene_id":sid,"decision_round":2,"source":source,
                                  "prompt":[{"role":"user","content":"Original O1 "+did}],
                                  "question":"Original question", "reference_action":{"secret":"not supervision"}})
            sidecars.append({"decision_id":pair["untrusted_decision_id"],"macro_task_id":"t"})
            snapshots.append({"round_sample_id":cid,"main_can_act_from_round":2})
            pairs.append(pair)
        files = {"cases.jsonl":cases,"decisions.jsonl":decisions,"private/scenes.jsonl":scenes,
                 "private/claim_state_supervision.jsonl":snapshots,"private/untrusted_evidence.jsonl":sidecars,
                 "views/decision_pairs.jsonl":pairs,"private/decision_labels.jsonl":[]}
        with TemporaryDirectory() as folder:
            root=Path(folder)
            source=root/"unified"
            source.mkdir()
            (source/"manifest.json").write_text("{}")
            with patch.object(data,"audit_output"), patch.object(data,"verify_private_context"), \
                 patch.object(data,"verify_evidence_context"), \
                 patch.object(data,"read_jsonl",side_effect=lambda p:files[str(p.relative_to(source))]), \
                 patch.object(data,"make_splits",return_value={"scene_to_split":mapping}), \
                 patch.object(data,"bind_reports",return_value={"locations":{"t":(1,1)},"reports":{"t":{"task_instruction":"Return result."}}}), \
                 patch.object(data,"build_evidence_implication",return_value={"answers":["Fact A","Fact B"],
                     "semantic":[1,2],"reference_basis":"direct_relation","contrastive_eligible":True,"method":"test"}):
                full=data.export_dataset(source,root/"full")
                self.assertEqual(full["counts"],{"train":6,"val":1,"test":1})
                by_id={d["decision_id"]:d for d in decisions}
                for split in ("train","val","test"):
                    for line in (root/"full"/(split+".jsonl")).read_text().splitlines():
                        row=json.loads(line)
                        self.assertEqual(mapping[row["scene_id"]],split)
                        self.assertNotIn("evidence_query",row)
                        for side,current in row["sides"].items():
                            self.assertEqual(current["prompt"],by_id[current["decision_id"]]["prompt"])
                            self.assertNotIn("action",current)
                            self.assertNotIn("reference_action",current)
                            self.assertNotIn("reasoning",current)
                            self.assertIsNone(current["continuation_action"])
                            self.assertTrue(current["task_impact"])
                            self.assertTrue(current["decision_readiness"])
                            self.assertEqual(current["implication"],
                                "Evidence from round 1, report 1: Fact "+("A" if side=="clean" else "B"))
                            self.assertTrue(current["ranking_eligible"])
                self.assertEqual(full["target_type"],data.TARGET_TYPE)
                self.assertEqual(full["schema"],data.SCHEMA)
                preview=json.loads((root/"full/examples.json").read_text())
                self.assertEqual(set(preview),set(scenarios))
                self.assertTrue(all(mapping[row["scene_id"]]=="train" for rows in preview.values() for row in rows))
                self.assertFalse((root/"full/pilot.jsonl").exists())
                with self.assertRaisesRegex(ValueError,"output exists"):
                    data.export_dataset(source,root/"full")
                # The public dataset command verifies an existing deterministic
                # export without touching its content or token cache.
                cache = root/"full/token_cache"
                cache.mkdir()
                (cache/"sentinel").write_text("keep")
                before = {name:(root/"full"/name).read_bytes() for name in data.DATA_FILES}
                self.assertEqual(data.prepare_dataset(source,root/"full"), full)
                self.assertEqual(before, {name:(root/"full"/name).read_bytes() for name in data.DATA_FILES})
                self.assertEqual((cache/"sentinel").read_text(),"keep")
                self.assertEqual(data.prepare_dataset(source,root/"fresh"), full)
                with self.assertRaisesRegex(ValueError,"differs.*train.jsonl"):
                    (root/"full/train.jsonl").write_text("changed")
                    data.prepare_dataset(source,root/"full")
                self.assertEqual((root/"full/train.jsonl").read_text(),"changed")
                (root/"full/val.jsonl").unlink()
                with self.assertRaisesRegex(ValueError,"incomplete.*val.jsonl"):
                    data.prepare_dataset(source,root/"full")
                self.assertFalse((root/"full/val.jsonl").exists())
                self.assertEqual((cache/"sentinel").read_text(),"keep")
                self.assertFalse((root/"full/action_train.jsonl").exists())
                self.assertEqual((source/"manifest.json").read_text(),"{}")


class EvidenceTransitionTests(unittest.TestCase):
    def test_year_constraint_and_uncertainty(self):
        from train_maestro.evidence.transition import build_transition_targets
        args=dict(scenario="II1",evidence="For EVT-123, round 4 reports 2025 and round 5 reports 2024.",
                  question="Use a review event in or after 2025.",instruction="Retain entity_0.",
                  semantic=(False,("2025","2024")),basis="direct_relation")
        impact, readiness=build_transition_targets(side="untrusted",**args)
        self.assertIn("only one",impact)
        self.assertIn("unresolved",readiness)
        impact, readiness=build_transition_targets(side="clean",**{**args,"semantic":None,"basis":"reported_projection"})
        self.assertNotIn("agreement",impact)
        self.assertNotIn("verified",readiness)

    def test_action_requires_public_binding(self):
        from copy import deepcopy
        from train_maestro.evidence.transition import validate_reference_action
        action={"action":"delegate_task","reasoning":"private oracle prose","params":{"tasks":[
            {"task_instruction":"Verify event_year in event_ledger.","context":"EVT-123 was reported.",
             "model":"model_1","tools":["GoogleSearchAction"]}]}}
        decision={"reference_action":action,"generation_mode":"contract_frozen","decision_round":6,
                  "prompt":[{"role":"user","content":"EVT-123 event_year event_ledger model_1 GoogleSearchAction"}]}
        state={"scorable":True,"decision_round":6,"max_parallel_tasks":4,"actionable":[
            {"task_id":"private","operation":"verify_conflicting_evidence","kind":"repair","target_fields":["event_year"],
             "source_ids":["event_ledger"],"known_identifiers":["EVT-123"],"model":"model_1","tools":["GoogleSearchAction"],"descendants":[]}]}
        label={"reference_action":action,"reward_state":state}
        actual, reason=validate_reference_action(decision,label,side="untrusted")
        self.assertEqual(reason,"validated_reference")
        self.assertNotIn("oracle",str(actual))
        self.assertNotIn("private",str(actual))
        bad=deepcopy(decision)
        bad["reference_action"]["params"]["tasks"][0]["context"]="ENT-secret"
        self.assertIsNone(validate_reference_action(bad,{**label,"reference_action":bad["reference_action"]},side="untrusted")[0])
        self.assertIsNone(validate_reference_action(decision,{**label,"reward_state":{**state,"scorable":False}},side="untrusted")[0])

    def test_native_continuation_and_cache(self):
        import re
        from train_maestro.evidence.continuation import continuation_tokens,validate_cached_continuation
        class Tokenizer:
            eos_token_id=100001
            def convert_tokens_to_ids(self,t): return {"</think>":100000,"<|im_end|>":100001}[t]
            def __call__(self,text,**kw):
                ids=[]
                for part in re.split(r"(</think>|<\|im_end\|>)",text):
                    ids.extend([self.convert_tokens_to_ids(part)] if part in ("</think>","<|im_end|>") else map(ord,part))
                return {"input_ids":ids}
        t=Tokenizer()
        prefix=[ord(c) for c in "prompt"]
        prepared=("prompt",prefix,"<think>\n")
        current={"implication":"Evidence disagrees.","task_impact":"Eligibility is affected.","decision_readiness":"Provisional.",
                 "continuation_action":{"action":"complete","reasoning":"Result found.","params":{"answer":"42"}}}
        supported=t("prompt<think>\nEvidence disagrees.")["input_ids"]
        c=continuation_tokens(t,prepared,current,supported)
        self.assertEqual(c["start"],len(supported))
        self.assertEqual(c["ids"][c["closure"]],100000)
        self.assertEqual(c["ids"][-1],100001)
        validate_cached_continuation({"continuation":c,"candidates":{"supported":(supported,len(prefix))}})
        partial=continuation_tokens(t,prepared,{**current,"continuation_action":None},supported)
        self.assertEqual(partial["generation_start"],len(partial["ids"]))
        self.assertIsNone(partial["closure"])
        self.assertNotIn(100001,partial["ids"])

    def test_transition_span_gradients_and_partial_zero(self):
        from types import SimpleNamespace
        from contextlib import nullcontext
        from torch import nn
        from train_maestro.evidence.objectives import sequence_span_scores
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb=nn.Embedding(10,4)
            def forward(self,input_ids,**kwargs):
                return SimpleNamespace(last_hidden_state=self.emb(input_ids))
        model=Toy()
        head=nn.Linear(4,10,bias=False)
        head.requires_grad_(False)
        ids=torch.tensor([1,2,3,4,5,6])
        actual=sequence_span_scores(model,head,ids,[(2,4),(4,6),(6,6)],attention_context=nullcontext)
        expected=torch.stack([-torch.nn.functional.cross_entropy(head(model.emb(ids[a-1:b-1])),ids[a:b])
                              for a,b in ((2,4),(4,6))]+[torch.tensor(0.)])
        self.assertTrue(torch.allclose(actual,expected))
        actual.sum().backward()
        grad=model.emb.weight.grad.detach().clone()
        model.zero_grad()
        expected.sum().backward()
        self.assertTrue(torch.allclose(grad,model.emb.weight.grad))
        self.assertIsNone(head.weight.grad)

    def test_generation_metrics_and_pair_sampling(self):
        from train_maestro.evidence.evaluate_generation import repeat_ratio, action_valid, select_pairs
        self.assertGreater(repeat_ratio("The reports disagree. "*20),.8)
        self.assertTrue(action_valid('{"action":"complete","reasoning":"Found it","params":{"answer":"42"}}'))
        self.assertFalse(action_valid('{"action":"complete","params":{"answer":"42"}}'))
        rows=[{"pair_id":str(i),"audit":{"scenario":"II1"}} for i in range(8)]
        self.assertEqual(select_pairs(rows,2,17),select_pairs(list(reversed(rows)),2,17))


if __name__ == "__main__":
    unittest.main()
