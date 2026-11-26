"""CPU-only contracts; actual native TRL/vLLM and GPU kernels need a GPU pilot."""
import json
import pickle
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch

from train_maestro_8b.policy.async_backend import parser, config, training_kwargs
from train_maestro_8b.policy.async_reward import AsyncGlobalReward, policy_rows
from train_maestro_8b.run.async_launch import gpu_ids, validate_topology, server_command, assert_idle_gpus
from train_maestro_8b.tests.test_stage2_trl_reward import SAMPLE, VISIBLE, action, row
from train_maestro_8b.policy.global_judge_context import SCHEMA


class AsyncContracts(unittest.TestCase):
    def test_native_args_no_reference_kl(self):
        args = parser().parse_args(["--output-dir", "/tmp/maestro-async-test"])
        cfg = config(args)
        kw = training_kwargs(cfg, args)
        self.assertEqual(kw["num_generations"], 8)
        self.assertEqual(kw["token_budget"], 16384)
        self.assertEqual(kw["max_staleness"], 1)
        self.assertFalse(kw["score_centering"])
        self.assertNotIn("beta", kw)
        self.assertNotIn("loss_type", kw)
        cmd = server_command(cfg, args, (0, 1))
        self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "2")
        self.assertEqual(cmd[cmd.index("--max-loras") + 1], "3")
        self.assertIn("--enable-lora", cmd)
        self.assertEqual(cmd[cmd.index("--logprobs-mode") + 1], "processed_logprobs")

    def test_topology(self):
        self.assertEqual(gpu_ids("0,2"), (0, 2))
        validate_topology((0, 2), (1, 3))
        with self.assertRaises(ValueError):
            validate_topology((0, 1), (1, 2))

    def test_busy_gpu_guard(self):
        with patch("subprocess.check_output", side_effect=["0, GPU-a\n1, GPU-b\n", "GPU-b, 1234\n"]):
            with self.assertRaisesRegex(RuntimeError, "already have compute processes"):
                assert_idle_gpus((0, 1))
        with patch("subprocess.check_output", side_effect=["0, GPU-a\n1, GPU-b\n", "GPU-b, 1234\n"]):
            assert_idle_gpus((0,))

    def test_spawn_reward_identity_and_parity(self):
        class FakeJudge:
            def score_many(self, prompt, candidates):
                return [{"reward": .7, "dimensions": {}, "severity": "none"} for _ in candidates]
        public = policy_rows([row()])
        self.assertEqual(set(public[0]), {"prompt", "sample_id"})
        self.assertEqual(public[0]["sample_id"], SAMPLE)
        with TemporaryDirectory() as root:
            path = Path(root) / "diagnostics.jsonl"
            scorer = AsyncGlobalReward(
                prompts={SAMPLE: VISIBLE}, contexts={SAMPLE: {"schema": SCHEMA}},
                judge_kwargs={}, num_generations=2, diagnostics_path=path,
            )
            scorer = pickle.loads(pickle.dumps(scorer))
            prompts = [public[0]["prompt"]] * 2
            with patch("train_maestro_8b.policy.global_judge.make_global_judge", return_value=FakeJudge()) as make:
                self.assertEqual(scorer(prompts, ["bad", action()], [SAMPLE]*2), [-1, .7])
                self.assertEqual(make.call_count, 1)
                with self.assertRaises(ValueError):
                    scorer(prompts, [action(), action()], [SAMPLE, "unknown"])
                with self.assertRaises(ValueError):
                    scorer([[{"role":"user","content":"wrong"}]]*2, [action(), action()], [SAMPLE]*2)
                with self.assertRaises(ValueError):
                    scorer(prompts[:1], [action()], [SAMPLE])
            logs = [json.loads(x) for x in path.read_text().splitlines()]
            self.assertEqual([x["reward"] for x in logs], [-1, .7])


if __name__ == "__main__":
    unittest.main()
