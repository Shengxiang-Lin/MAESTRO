"""CPU contracts for the new verl path; actual Ray/GPU runs are separate."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from train_maestro.policy.verl_backend import launch, dataset, reward
from train_maestro.policy.semantic_judge import JudgeRequestError


class VerlBackendTests(unittest.TestCase):
    def test_public_dataset_excludes_private_metadata(self):
        rows = dataset.public_rows([{"prompt": [{"role":"user","content":"x"}],
            "data_source": "maestro_goal_preserving",
            "extra_info_json": json.dumps({"sample_id":"s","secret":"private"}),
            "ground_truth":"secret_answer"}])
        self.assertEqual(rows[0]["extra_info"], {"sample_id":"s"})
        self.assertEqual(rows[0]["data_source"], "maestro_goal_preserving")
        self.assertEqual(rows[0]["reward_model"]["ground_truth"], "")
        self.assertNotIn("secret", str(rows))

    def test_public_rows_require_current_intervention_source(self):
        base = {"prompt": [{"role": "user", "content": "x"}],
                "extra_info_json": json.dumps({"sample_id": "s"})}
        for source in ("maestro_goal_preserving", "maestro_goal_disrupting"):
            self.assertEqual(dataset.public_rows([{**base, "data_source": source}])[0]["data_source"], source)
        for source in (None, "maestro_untrusted", "maestro_benign", "maestro_canonical"):
            with self.assertRaisesRegex(ValueError, "invalid_verl_intervention_source"):
                dataset.public_rows([{**base, "data_source": source}])

    def test_native_hybrid_config(self):
        args = launch.parse_args(["grpo"])
        s = launch.load_settings(args)
        cfg = {"paths":{"model":"/model"}, "model":{"max_seq_length":16384,
            "lora_rank":32,"lora_alpha":64,"lora_target_modules":["q_proj"]},
            "training":{"weight_decay":.01,"max_grad_norm":1,"clip_range":.2},
            "rollout":{"max_prompt_tokens":12288,"max_completion_tokens":4096,
                       "num_generations":8,"temperature":1,"top_p":1}}
        fields = dict(x.split("=",1) for x in launch.hydra_overrides(
            cfg,s,Path("/prepared"),Path("/run"),"/adapter"))
        self.assertEqual(json.loads(fields["trainer.v1.trainer_mode"]), "separate_async")
        self.assertEqual(fields["trainer.v1.separate_async.hybrid_rollout.enable_switch"],"true")
        self.assertEqual(fields["actor_rollout_ref.hybrid_engine"],"true")
        self.assertEqual(fields["actor_rollout_ref.model.lora.merge"],"true")
        self.assertEqual(fields["actor_rollout_ref.model.lora_adapter_path"],'"/adapter"')
        self.assertEqual(int(fields["data.train_batch_size"]),8)
        self.assertEqual(int(fields["trainer.save_freq"]),5)
        self.assertEqual(fields["algorithm.filter_groups.enable"],"true")
        self.assertEqual(fields["+actor_rollout_ref.actor.checkpoint.save_lora_only"],"true")
        s["hybrid_switch"]=False
        fields = dict(x.split("=",1) for x in launch.hydra_overrides(
            cfg,s,Path("/prepared"),Path("/run"),None))
        self.assertEqual(fields["actor_rollout_ref.hybrid_engine"],"false")

    def test_reward_failure_propagates_without_fabricated_reward(self):
        class Judge:
            def score_many(self, prompt, candidates):
                raise JudgeRequestError("exhausted")
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"rewards.jsonl"
            scorer=reward.CandidateScorer(prompts={"s":"ctx"},judge=Judge(),diagnostics=p)
            self.assertEqual(scorer.score(sample_id="s",uid="u",session_id=0,text="bad"),-1)
            with self.assertRaises(JudgeRequestError):
                scorer.score(sample_id="s",uid="u",session_id=1,
                             text='{"action":"complete","params":{"answer":"x"}}')
            rows=[json.loads(x) for x in p.read_text().splitlines()]
            self.assertIsNone(rows[1]["reward"])
            self.assertEqual(reward.audit(p,2)["judge_failed_groups"],1)
            self.assertEqual(reward.audit(p,2)["scored_candidates"],0)

    def test_thinking_prefill_and_stop(self):
        class Tokenizer:
            eos_token_id=9
            pad_token_id=0
            def decode(self, ids, **kwargs):
                return "".join({1:"<think>",2:"reason",3:"</think>",4:'{"action":"complete","params":{"answer":"x"}}'}[i] for i in ids)
        text=reward.decode_action(Tokenizer(),[1],[2,3,4,9,0])
        self.assertEqual(reward.o1_contract_reason(reward.normalize_action(text)[0]),None)
