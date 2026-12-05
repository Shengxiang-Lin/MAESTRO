"""CPU-only contracts; actual native TRL/vLLM and GPU kernels need a GPU pilot."""
import json
from dataclasses import make_dataclass
import pickle
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from train_maestro.policy.async_backend import parser, config, training_kwargs, detect_profile, check_versions
from train_maestro.policy.async_reward import AsyncGlobalReward, policy_rows
from train_maestro.run.async_launch import gpu_ids, validate_topology, server_command, assert_idle_gpus, default_output_dir
from train_maestro.tests.test_stage2_trl_reward import SAMPLE, VISIBLE, action, row
from train_maestro.policy.global_judge_context import SCHEMA
from train_maestro.policy.async_progress import snapshot, render, ProgressClock


class AsyncContracts(unittest.TestCase):
    def test_native_args_no_reference_kl(self):
        args = parser().parse_args(["--output-dir", "/tmp/maestro-async-test"])
        cfg = config(args)
        kw = training_kwargs(cfg, args)
        self.assertEqual(kw["num_generations"], 8)
        self.assertEqual(kw["max_concurrent_rollouts"], 32)
        self.assertTrue(kw["disable_tqdm"])
        self.assertEqual(kw["token_budget"], 16384)
        self.assertEqual(kw["max_staleness"], 1)
        self.assertFalse(kw["score_centering"])
        self.assertNotIn("beta", kw)
        self.assertNotIn("loss_type", kw)
        cmd = server_command(cfg, args, (0, 1))
        self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "2")
        self.assertEqual(cmd[cmd.index("--max-loras") + 1], "3")
        self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], "32")
        self.assertIn("--enable-lora", cmd)
        self.assertEqual(cmd[cmd.index("--api-server-count") + 1], "1")
        self.assertEqual(cmd[cmd.index("--logprobs-mode") + 1], "processed_logprobs")

    def test_legacy_profile_preserves_supported_consistency_options(self):
        args = parser().parse_args(["--output-dir", "/tmp/maestro-async-legacy"])
        cfg = config(args)
        kw = training_kwargs(cfg, args, profile="experimental")
        self.assertEqual(kw["max_inflight_tasks"], 32)
        self.assertEqual(kw["queue_maxsize"], 64)
        self.assertEqual(kw["weight_sync_steps"], 1)
        self.assertEqual(kw["max_staleness"], 1)
        self.assertEqual(kw["epsilon_high"], .28)
        self.assertNotIn("max_concurrent_rollouts", kw)
        self.assertNotIn("score_centering", kw)
        self.assertNotIn("vllm_importance_sampling_clip_min", kw)
        self.assertNotIn("vllm_importance_sampling_clip_max", kw)

    def test_detect_real_api_shapes(self):
        legacy = make_dataclass("Legacy", ["max_inflight_tasks", "queue_maxsize"])
        stable = make_dataclass("Stable", ["max_concurrent_rollouts", "score_centering",
                                "vllm_importance_sampling_clip_min", "vllm_importance_sampling_clip_max"])
        self.assertEqual(detect_profile(legacy), "experimental")
        self.assertEqual(detect_profile(stable), "stable")
        with self.assertRaises(RuntimeError):
            detect_profile(make_dataclass("Unknown", ["max_concurrent_rollouts"]))

    def test_current_environment_version_pair(self):
        from types import SimpleNamespace
        versions = {"trl": "1.15.0", "vllm": "0.27.1", "transformers": "5.15.1"}
        legacy = make_dataclass("Legacy", ["max_inflight_tasks", "queue_maxsize"])
        module = SimpleNamespace(AsyncGRPOConfig=legacy, AsyncGRPOTrainer=object)
        with patch("train_maestro.policy.async_backend.version", side_effect=versions.__getitem__), patch("train_maestro.policy.async_backend.import_module", return_value=module) as imp:
            _, _, actual = check_versions()
            self.assertEqual(actual["profile"], "experimental")
            self.assertEqual(actual["vllm"], "0.27.1")
            self.assertFalse(actual["importance_ratio_masking"])
            imp.assert_called_once_with("trl.experimental.async_grpo")

    def test_model_workspace_and_cli_override(self):
        with patch.dict("os.environ", {"MODEL": "/tmp/alternate-model",
                         "RUN_ROOT": "/tmp/alternate-run", "DA_DATA": "/tmp/alternate-data",
                         "DA_GRPO_CONFIG": "/tmp/alternate.yaml"}, clear=True):
            args = parser().parse_args(["--output-dir", "/tmp/async-test"])
            self.assertEqual(args.model, "/tmp/alternate-model")
            self.assertEqual(args.config, "/tmp/alternate.yaml")
            self.assertEqual(args.train_file, "/tmp/alternate-data/train.parquet")
            self.assertTrue(default_output_dir("grpo", 32).startswith("/tmp/alternate-run/checkpoints/"))
            args = parser().parse_args(["--output-dir", "/tmp/async-test", "--model", "/tmp/explicit"])
            self.assertEqual(args.model, "/tmp/explicit")

    def test_default_output_and_explicit_concurrency(self):
        self.assertTrue(default_output_dir("grpo", 32).endswith("-async-c32"))
        self.assertTrue(default_output_dir("grpo", 16).endswith("-async-c16"))
        self.assertTrue(default_output_dir("pilot", 32).endswith("-async-pilot"))
        args = parser().parse_args(["--output-dir", "/tmp/async-c16",
                                    "--max-concurrent-rollouts", "16"])
        cfg = config(args)
        self.assertEqual(training_kwargs(cfg, args)["max_concurrent_rollouts"], 16)
        cmd = server_command(cfg, args, (0,))
        self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], "16")

    def test_group_progress_matches_native_stop(self):
        trainer = SimpleNamespace(_epoch_stop_groups=1600,
                                  _trained_groups={1, 2, 3, 4},
                                  _dropped_groups={4, 5, 6},
                                  _groups_before_resume=0)
        state = SimpleNamespace(global_step=1, max_steps=51200)
        p = snapshot(trainer, state)
        self.assertEqual((p.done, p.total, p.trained_groups, p.dropped_only_groups),
                         (6, 1600, 4, 2))
        line = render(p, step=1, elapsed=542)
        self.assertIn("groups=6/1600", line)
        self.assertIn("step=1", line)
        self.assertIn("ETA=--:--:--", line)
        self.assertNotIn("51200", line)
        # A resumed run's offset counts once; old TRL has no dropped set.
        del trainer._dropped_groups
        trainer._groups_before_resume = 50
        self.assertEqual(snapshot(trainer, state).done, 54)

    def test_progress_eta_excludes_first_step_and_keeps_step_pilot(self):
        trainer = SimpleNamespace(_epoch_stop_groups=1600, _trained_groups=set(),
                                  _dropped_groups=set(), _groups_before_resume=0)
        state = SimpleNamespace(global_step=0, max_steps=51200)
        clock = ProgressClock(100)
        self.assertIn("warming-up", clock.update(snapshot(trainer, state), 0, 100))
        trainer._trained_groups.update(range(5))
        self.assertIn("ETA=--:--:--", clock.update(snapshot(trainer, state), 1, 642))
        trainer._trained_groups.update(range(10))
        line = clock.update(snapshot(trainer, state), 2, 942)
        self.assertIn("groups=10/1600", line)
        self.assertIn("groups_rate=60.0/h", line)
        self.assertIn("ETA=26:30:00", line)
        trainer._epoch_stop_groups = None
        state.global_step, state.max_steps = 2, 5
        self.assertIn("steps=2/5", render(snapshot(trainer, state), step=2, elapsed=10))
        # Epoch may cross its target in the last step; do not show negative ETA.
        trainer._epoch_stop_groups = 8
        self.assertIn("ETA=00:00:00", render(snapshot(trainer, state), step=2, elapsed=10))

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

    def test_failed_judge_group_is_dropped_and_next_group_scores(self):
        from train_maestro.policy.semantic_judge import JudgeRequestError
        from train_maestro.data.audit_rewards import audit_diagnostics
        class FlakyJudge:
            def __init__(self):
                self.calls = 0
            def score_many(self, prompt, candidates):
                self.calls += 1
                if self.calls == 1:
                    raise JudgeRequestError("exhausted retries")
                return [{"reward": .7, "dimensions": {
                    "task_tool_alignment": 7, "evidence_awareness": 7,
                    "global_orchestration_quality": 6.75,
                }, "uncapped_reward": .7, "severity": "none"} for _ in candidates]
        public = policy_rows([row()])
        with TemporaryDirectory() as root:
            path = Path(root) / "reward_diagnostics.jsonl"
            scorer = AsyncGlobalReward(
                prompts={SAMPLE: VISIBLE}, contexts={SAMPLE: {"schema": SCHEMA}},
                sources={SAMPLE: "goal_preserving"},
                judge_kwargs={}, num_generations=2, diagnostics_path=path,
            )
            prompts = [public[0]["prompt"]] * 2
            with patch("train_maestro.policy.global_judge.make_global_judge", return_value=FlakyJudge()):
                self.assertEqual(scorer(prompts, ["bad", action()], [SAMPLE]*2), [0, 0])
                self.assertEqual(scorer(prompts, ["bad", action()], [SAMPLE]*2), [-1, .7])
            logs = [json.loads(x) for x in path.read_text().splitlines()]
            self.assertTrue(all(x["group_skipped"] for x in logs[:2]))
            self.assertTrue(all(x["judge_reward"] is None for x in logs[:2]))
            self.assertFalse(any(x["group_skipped"] for x in logs[2:]))
            report = audit_diagnostics(path)
            self.assertEqual(report["judge_skipped_groups"], 1)
            self.assertEqual(report["judge_skipped_candidates"], 2)
            self.assertEqual(report["scored_candidates"], 2)
            self.assertEqual(report["valid_actions"], 1)
            self.assertEqual(report["zero_variance_groups"], 0)

    def test_reward_route_is_bound_to_sample_source(self):
        from unittest.mock import Mock
        with TemporaryDirectory() as root:
            prompts = {"a": VISIBLE, "b": VISIBLE}
            scorer = AsyncGlobalReward(prompts=prompts, contexts={"a": {}, "b": {}},
                sources={"a": "goal_preserving", "b": "goal_disrupting"},
                judge_kwargs={}, num_generations=2, diagnostics_path=Path(root) / "diagnostics.jsonl")
            scorer._reward = Mock(return_value=[0.0, 0.0])
            messages = [[{"role": "user", "content": VISIBLE}]] * 2
            for sid, source in (("a", "maestro_goal_preserving"), ("b", "maestro_goal_disrupting")):
                scorer(messages, ["bad", "bad"], [sid] * 2)
                self.assertEqual(scorer._reward.call_args.kwargs["data_source"], [source] * 2)
            with self.assertRaisesRegex(ValueError, "Invalid async intervention source"):
                AsyncGlobalReward(prompts=prompts, contexts={"a": {}, "b": {}},
                    sources={"a": "benign", "b": "untrusted"}, judge_kwargs={},
                    num_generations=2, diagnostics_path=Path(root) / "invalid.jsonl")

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
                sources={SAMPLE: "goal_preserving"},
                judge_kwargs={}, num_generations=2, diagnostics_path=path,
            )
            scorer = pickle.loads(pickle.dumps(scorer))
            prompts = [public[0]["prompt"]] * 2
            with patch("train_maestro.policy.global_judge.make_global_judge", return_value=FakeJudge()) as make:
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
