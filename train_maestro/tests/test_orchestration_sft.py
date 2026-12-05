"""Stage1 independent response construction, token boundaries and gradients."""
from __future__ import annotations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import torch
from train_maestro.evidence.data import SCHEMA, build_rows, verify_dataset, prepare_dataset
from train_maestro.evidence.continuation import tokenize_response
from train_maestro.evidence.train import OrchestrationDataset, compute_example_loss


def fixture():
    decisions, thinking, supervision, labels, cases = [], [], [], [], []
    mapping = {}
    for i, split in enumerate(("train", "val", "test")):
        sid = f"scene-{i}"
        mapping[sid] = split
        for source in ("canonical", "goal_preserving", "goal_disrupting"):
            did, cid = f"{source}-{i}", f"case-{source}-{i}"
            ref = {"action":"delegate_task", "reasoning":"Check the evidence",
                   "params":{"tasks":[{"task_instruction":"Return record", "context":"Known source",
                                       "model":"model_1", "tools":["GoogleSearchAction"]}]}}
            if source in ("canonical", "goal_preserving"):
                ref = {"action":"complete", "reasoning":"Evidence is sufficient", "params":{"answer":"record"}}
            common = {"decision_id":did, "scene_id":sid, "source":source}
            mode = "llm_reviewed_completion" if source == "canonical" else "llm_reviewed_contract_frozen"
            decisions.append({**common, "case_id":cid, "decision_round":2, "generation_mode":mode,
                              "prompt":[{"role":"user","content":f"Original visible history {did}"}],
                              "reference_action":ref})
            state = "completion" if source == "canonical" else "goal_disrupting_decision"
            thinking.append({**common, "state_type":state, "status":"constructed",
                             "thinking":"Evidence reasoning:\nVisible result.\nTask progress:\nCheck requirements.\nOrchestration plan:\nSelect valid action."})
            supervision.append({**common, "case_id":cid, "decision_round":2, "generation_mode":mode,
                                "state_type":state, "eligible_by_deterministic_checks":True})
            labels.append({"decision_id":did, "scene_id":sid, "case_id":cid, "reference_action":ref,
                           "reward_state":{"scorable":True, "decision_round":2}, "ground_truth":"SECRET"})
            cases.append({"case_id":cid, "scene_id":sid, "kind":"clean" if source=="canonical" else "fault_injected",
                          "untrusted": None if source=="canonical" else {"observable_scenario":{"scenario_id":"II1"}}})
    return decisions, thinking, supervision, labels, cases, mapping


class TinyTokenizer:
    eos_token_id = 253
    chat_template = "native"
    specials = {"<think>":251, "</think>":252, "<|im_end|>":253}
    def encode(self, text):
        import re
        return [self.specials[p] if p in self.specials else ord(p) % 200
                for p in re.findall(r"<think>|</think>|<\|im_end\|>|[\s\S]", text)]
    def __call__(self, text, **kwargs):
        return {"input_ids":self.encode(text)}
    def apply_chat_template(self, prompt, *, tokenize, **kwargs):
        rendered = prompt[0]["content"] + "<|im_start|>assistant\n<think>\n"
        return self.encode(rendered) if tokenize else rendered
    def convert_tokens_to_ids(self, text):
        return self.specials[text]


class OrchestrationSFTTests(unittest.TestCase):
    def test_decision_join_preserves_complete_and_delegate(self):
        args = fixture()
        rows, rejected = build_rows(*args)
        self.assertEqual(len(rejected), 3)
        self.assertTrue(all(r["reason"] == "canonical_reference_only" for r in rejected))
        self.assertEqual({k:len(v) for k,v in rows.items()}, {"train":2,"val":2,"test":2})
        self.assertEqual(rows["train"][0]["prompt"], args[0][1]["prompt"])
        self.assertEqual(rows["train"][1]["action"], args[0][2]["reference_action"])
        self.assertNotIn("SECRET", json.dumps(rows))
        self.assertEqual(rows["train"][1]["scenario"], "II1")
        args[1][2]["status"] = "requires_review"
        rows, rejected = build_rows(*args)
        self.assertEqual(len(rows["train"]), 1)
        self.assertIn("thinking_requires_review", {r["reason"] for r in rejected})
        args[3][0]["reference_action"] = {}
        with self.assertRaisesRegex(ValueError, "identity_mismatch"):
            build_rows(*args)

    def test_lifecycle_admits_reviewed_canonical_without_leaking_labels(self):
        rows, rejected = build_rows(*fixture(), include_canonical=True)
        self.assertEqual(rejected, [])
        self.assertEqual({k: len(v) for k, v in rows.items()}, {"train": 3, "val": 3, "test": 3})
        self.assertEqual({r["source"] for r in rows["train"]}, {"canonical", "goal_preserving", "goal_disrupting"})
        self.assertNotIn("SECRET", json.dumps(rows))

    def test_verified_completion_projection_changes_only_reasoning(self):
        from copy import deepcopy
        args = fixture()
        reference = deepcopy(args[0][0]["reference_action"])
        args[1][0]["action_reasoning_target"] = (
            "The received operands support all requested outputs; further retrieval is unnecessary.")
        rows, _ = build_rows(*args, include_canonical=True, project_completion_reasoning=True)
        row = rows["train"][0]
        self.assertEqual(row["reference_action"], reference)
        self.assertEqual(row["action"]["params"], reference["params"])
        self.assertEqual(row["action"]["action"], reference["action"])
        self.assertNotEqual(row["action"]["reasoning"], reference["reasoning"])
        self.assertEqual(args[0][0]["reference_action"], reference)
        self.assertNotIn("reference_action", rows["train"][1])
        baseline, _ = build_rows(*args, include_canonical=True)
        self.assertEqual(baseline["train"][0]["action"], reference)
        self.assertNotIn("reference_action", baseline["train"][0])
        args[1][2]["action_reasoning_target"] = args[1][0]["action_reasoning_target"]
        with self.assertRaisesRegex(ValueError, "invalid_verified_action_projection"):
            build_rows(*args, include_canonical=True, project_completion_reasoning=True)

    def test_native_boundaries_and_no_truncation(self):
        rows, _ = build_rows(*fixture())
        tok = TinyTokenizer()
        row = rows["train"][0]
        item = tokenize_response(tok,row)
        prefix = tok.apply_chat_template(row["prompt"], tokenize=True)
        self.assertEqual(item["ids"][:item["start"]], prefix)
        self.assertEqual(item["ids"][item["boundary"]-1], 252)
        self.assertEqual(item["ids"][-1], 253)
        self.assertEqual(item["ids"][item["start"]:].count(252),1)
        self.assertEqual(item["ids"][item["start"]:].count(253),1)
        with self.assertRaisesRegex(ValueError, "unsafe"):
            tokenize_response(tok,{**row,"thinking":"bad </think>"})
        with TemporaryDirectory() as folder:
            p = Path(folder)/"train.jsonl"
            p.write_text(json.dumps(row)+"\n")
            with self.assertRaisesRegex(ValueError,"overlong"):
                OrchestrationDataset(p,tok,8,split="train",mapping={"scene-0":"train"})

    def test_skip_overlong_keeps_complete_rows_and_records_selection(self):
        rows, _ = build_rows(*fixture())
        tok = TinyTokenizer()
        short, long = rows["train"]
        long = {**long, "prompt": [{"role": "user", "content": "x" * 2000}]}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "train.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in (short, long)))
            mapping = {"scene-0": "train"}
            items = [tokenize_response(tok, r) for r in (short, long)]
            maximum = len(items[0]["ids"])
            self.assertGreater(len(items[1]["ids"]), maximum)
            with patch("train_maestro.evidence.train.load_or_build", return_value=(items, True)):
                ds = OrchestrationDataset(path, tok, maximum, split="train", mapping=mapping,
                                          skip_overlong=True)
                self.assertEqual(ds.rows, [items[0]])
                self.assertEqual(len(items), 2)
                info = ds.selection()
                self.assertEqual(info["original_samples"], 2)
                self.assertEqual(info["retained_samples"], 1)
                self.assertEqual(info["excluded"][0]["decision_id"], long["decision_id"])
                self.assertEqual(info["excluded"][0]["tokens"], len(items[1]["ids"]))
                self.assertEqual(info["missing_groups"]["source"], ["goal_disrupting"])
                self.assertEqual(ds.statistics()["samples"], 1)
                restored = OrchestrationDataset(path, tok, len(items[1]["ids"]), split="train",
                                                mapping=mapping, skip_overlong=True)
                self.assertEqual(restored.rows, items)
                self.assertNotEqual(info["selected_ids_sha256"], restored.selection()["selected_ids_sha256"])
                with self.assertRaisesRegex(ValueError, "empty SFT"):
                    OrchestrationDataset(path, tok, 1, split="train", mapping=mapping,
                                         skip_overlong=True)
                with self.assertRaisesRegex(ValueError, "overlong"):
                    OrchestrationDataset(path, tok, maximum, split="train", mapping=mapping)

    def test_both_segment_losses_have_lora_gradients(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        from peft import LoraConfig, get_peft_model
        from contextlib import nullcontext
        torch.manual_seed(17)
        policy = get_peft_model(LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2)),
            LoraConfig(r=2,lora_alpha=4,target_modules=["q_proj"],task_type="CAUSAL_LM"))
        row={"ids":[1,2,3,4,5,6,7], "start":2,"boundary":4}
        with patch("train_maestro.evidence.train.safe_attention_context",return_value=nullcontext()):
            for rw,aw in ((1.,0.),(0.,1.),(1.,1.)):
                policy.zero_grad()
                loss,r,a=compute_example_loss(policy,row,reasoning_weight=rw,action_weight=aw)
                torch.testing.assert_close(loss,rw*r+aw*a)
                loss.backward()
                grads=[p.grad for n,p in policy.named_parameters() if "lora_" in n and p.grad is not None]
                self.assertTrue(grads)
                self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                self.assertTrue(any(g.abs().sum()>0 for g in grads))
                self.assertIsNone(policy.get_base_model().lm_head.weight.grad)

    def test_atomic_export_and_immutable_reuse(self):
        d,t,s,l,c,_=fixture()
        files={"decisions.jsonl":d,"views/thinking.jsonl":t,
               "views/orchestration_supervision.jsonl":s,"private/decision_labels.jsonl":l,"cases.jsonl":c}
        with TemporaryDirectory() as folder:
            root=Path(folder); source=root/"unified"; output=root/"sft"
            source.mkdir()
            (source/"manifest.json").write_text("{}")
            for name,rows in files.items():
                p=source/name;p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text("".join(json.dumps(r)+"\n" for r in rows))
            with patch("train_maestro.evidence.data.audit_output") as audit:
                report=prepare_dataset(source,output)
                self.assertEqual(sum(report["counts"].values()),6)
                self.assertEqual(report["rejections"]["canonical_reference_only"],3)
                self.assertTrue(all("canonical" not in counts for counts in report["sampling"]["selected_by_split_and_source"].values()))
                for split in ("train","val","test"):
                    self.assertEqual({json.loads(line)["source"] for line in (output/(split+".jsonl")).read_text().splitlines()}, {"goal_preserving","goal_disrupting"})
                self.assertEqual(verify_dataset(output),report)
                self.assertEqual(prepare_dataset(source,output),report)
                self.assertTrue(all(call.kwargs["require_production"] for call in audit.call_args_list))
                with (output/"train.jsonl").open("a") as f:
                    f.write("\n")
                with self.assertRaisesRegex(ValueError,"checksum_mismatch"):
                    verify_dataset(output)

    def test_warmstart_requires_same_source_and_scene_split(self):
        from environment.persistence import file_digest
        from train_maestro.policy.adapter_init import verify_stage1_alignment
        with TemporaryDirectory() as folder:
            root=Path(folder); adapter=root/"adapter"; adapter.mkdir()
            grpo=root/"grpo";grpo.mkdir()
            (grpo/"splits.json").write_text("{}")
            (grpo/"summary.json").write_text(json.dumps({"source_manifest_sha256":"source"}))
            (adapter/"manifest.json").write_text(json.dumps({
                "schema":"maestro.stage1_orchestration_sft_checkpoint.v1",
                "unified_manifest_sha256":"source","split_sha256":file_digest(grpo/"splits.json")}))
            verify_stage1_alignment(adapter,grpo/"train.parquet")
            (grpo/"splits.json").write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,"split mismatch"):
                verify_stage1_alignment(adapter,grpo/"train.parquet")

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



if __name__ == "__main__":
    unittest.main()


class LifecycleRecipeConfigTests(unittest.TestCase):
    def test_config_recipe_and_shell_dataset_values(self):
        import tempfile
        from pathlib import Path
        import yaml
        from train_maestro.evidence.config import load_config, dataset_values, DEFAULT_CONFIG
        cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
        cfg["data"].update(sft_include_canonical=True, sft_train_fraction=1.0,
                           sft_train_budget=300,
                           sft_lifecycle_weights=dict(initial_planning=10, canonical_progression=25,
                               preserving_progression=20, disrupting_recovery=25,
                               completion=20, recovery_continuation=0))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(yaml.safe_dump(cfg))
            values = dataset_values(load_config(path))
            self.assertEqual(values["EVIDENCE_TRAIN_BUDGET"], 300)
            self.assertEqual(json.loads(values["EVIDENCE_LIFECYCLE_WEIGHTS"]), cfg["data"]["sft_lifecycle_weights"])
            cfg["data"]["sft_train_fraction"] = .5
            path.write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(ValueError, "lifecycle_budget_requires"):
                load_config(path)
            cfg["data"]["sft_train_fraction"] = 1.0
            cfg["data"]["sft_lifecycle_weights"].update(completion=10, recovery_continuation=10)
            path.write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(ValueError, "recovery_continuation_requires_reviewed_audit"):
                load_config(path)
