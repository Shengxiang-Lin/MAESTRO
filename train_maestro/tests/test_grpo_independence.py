"""CPU-only safeguards for independent MAESTRO Stage2 GRPO training."""
from __future__ import annotations

import json
from pathlib import Path
import unittest
from unittest.mock import patch

from train_maestro.policy import grpo_runtime
from train_maestro.policy.trl_reward_adapter import completion_text


class StandaloneGRPOTests(unittest.TestCase):
    def test_config_and_batch_match_reference_hyperparameters(self):
        cfg = grpo_runtime.load_config()
        self.assertTrue(grpo_runtime.DEFAULT_CONFIG.is_file())
        self.assertEqual(grpo_runtime.DEFAULT_CONFIG.parent.name, "policy")
        from train_maestro.evidence.config import dataset_values, load_config
        shared = dataset_values(load_config())
        self.assertEqual(cfg["paths"]["train_parquet"],
                         shared["EVIDENCE_DATA"] / "train.jsonl")
        plan = grpo_runtime.batch_plan(cfg)
        self.assertEqual(plan["num_generations"], 8)
        self.assertEqual(plan["gradient_accumulation_steps"], 8)
        kwargs = grpo_runtime.build_grpo_kwargs(cfg)
        self.assertEqual(kwargs["loss_type"], "dapo")
        self.assertEqual(kwargs["beta"], 0.01)
        self.assertEqual(kwargs["vllm_mode"], "server")
        self.assertIsNone(kwargs["generation_batch_size"])
        self.assertTrue(kwargs["use_vllm"])
        self.assertFalse(kwargs["vllm_enable_sleep_mode"])
        self.assertEqual(kwargs["vllm_server_host"], "127.0.0.1")
        self.assertEqual(kwargs["vllm_server_port"], 8000)
        self.assertEqual(plan["global_completions_per_step"], 8)
        self.assertEqual(plan["prompts_per_step"], 1)
        self.assertEqual(cfg["distributed"]["train_gpus"], 1)

    def test_all_stage2_modules_are_free_of_baseline_imports_and_paths(self):
        root = Path(__file__).resolve().parents[2]
        for module in (
            "train_maestro/policy/da_backend.py",
            "train_maestro/policy/grpo_runtime.py",
            "train_maestro/policy/trl_reward_adapter.py",
            "train_maestro/policy/global_judge.py",
            "train_maestro/policy/semantic_judge.py",
        ):
            with self.subTest(module=module):
                text = (root / module).read_text(encoding="utf-8")
                # The only permitted occurrence is the negative assertion
                # in explanatory module comments/docstrings.
                import ast
                tree = ast.parse(text, filename=module)
                self.assertFalse(any(
                    isinstance(node, ast.ImportFrom) and
                    node.module in ("reward_adapter", "reward_fn")
                    for node in ast.walk(tree)
                ))
                self.assertFalse(any(
                    isinstance(node, ast.Call) and
                    getattr(node.func, "attr", None) == "spec_from_file_location"
                    for node in ast.walk(tree)
                ))
                self.assertFalse(any(
                    isinstance(node, ast.Assign) and any(
                        isinstance(target, ast.Name) and target.id == "BASELINE"
                        for target in node.targets
                    )
                    for node in ast.walk(tree)
                ))
                self.assertNotIn("from reward_adapter import", text)
                self.assertNotIn("from reward_fn import", text)

    def test_completion_normalization_is_in_project(self):
        self.assertEqual(completion_text(
            [{"role": "assistant", "content": '{"action":"complete"}'}]),
            '{"action":"complete"}')
        with self.assertRaises(ValueError):
            completion_text([{"role": "user", "content": "not a completion"}])

if __name__ == "__main__":
    unittest.main()
