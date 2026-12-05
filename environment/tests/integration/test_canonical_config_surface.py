"""Three canonical YAMLs expose no fixed operational toggles or legacy CLIs."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import yaml

from environment.__main__ import parser
from environment.task_construction.config import (
    load_config as load_questions, args_from_config,
    DEFAULT_CONFIG as QUESTIONS,
)
from environment.trajectory_synthesis.config import (
    DEFAULT_CONFIG as TRUSTED, load_config as load_trusted,
)
from environment.evidence_intervention.config import PRESERVING_CONFIG as BENIGN, load_config as load_benign
from environment.evidence_intervention.config import (
    DEFAULT_CONFIG as UNTRUSTED, load_config as load_untrusted,
)


class FixedConfigurationSurfaceTests(unittest.TestCase):
    def test_four_yaml_files_are_canonical(self):
        forbidden = {
            "version", "overwrite", "no_progress", "verbose_progress",
            "strict_replay", "freeze_dispatch",
        }
        for path, loader in (
            (QUESTIONS, load_questions), (TRUSTED, load_trusted), (BENIGN, load_benign),
            (UNTRUSTED, load_untrusted),
        ):
            with self.subTest(config=path.name):
                raw = yaml.safe_load(path.read_text(encoding="utf-8"))
                self.assertNotIn("version", raw)
                for group, values in raw.items():
                    self.assertTrue(forbidden.isdisjoint(values), group)
                with TemporaryDirectory() as temporary:
                    invalid = deepcopy(raw)
                    invalid["version"] = 1
                    config = Path(temporary) / "invalid.yaml"
                    config.write_text(yaml.safe_dump(invalid), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        loader(config)
        for removed in ("subagent_reports.yaml", "main_orchestration.yaml",
                        "untrusted_orchestration.yaml"):
            self.assertFalse((TRUSTED.parent / removed).exists(), removed)

    def test_production_policy_matches_real_evaluation(self):
        from environment.maintenance.audit_input_contract import configuration_contract
        result = configuration_contract()
        self.assertEqual(result["max_attempts"], 16)
        self.assertEqual(result["evaluation_max_attempts"], 10)
        self.assertFalse(result["round_budget_equal"])
        self.assertFalse(result["single_specialist_pricing_visible"])
        self.assertEqual(result["context_tokens"], 16384)
        self.assertEqual(result["completion_tokens"], 8192)

    def test_single_specialist_prompt_is_price_and_backend_independent(self):
        from unittest.mock import patch
        from orchestra.prompts.omnigaia import OmniGAIAMainAgentPrompt
        from environment.maintenance.audit_input_contract import check_prompt
        kwargs = dict(instruction="Find the answer", meta={}, prior_context="",
                      attempt_index=1, max_attempts=16, sub_models=["model_1"])
        with patch("orchestra.prompts.omnigaia.build_model_pricing_table",
                   side_effect=AssertionError("single specialist should not resolve prices")):
            a = OmniGAIAMainAgentPrompt.build_prompt(**kwargs, model_to_alias={"local-model": "model_1"})
            b = OmniGAIAMainAgentPrompt.build_prompt(**kwargs, model_to_alias={"remote-model": "model_1"})
        self.assertEqual(a, b)
        self.assertIn("Available SubAgent model: model_1", a)
        self.assertNotIn("Input $/1K", a)
        self.assertNotIn("Higher-priced", a)
        self.assertNotIn("local-model", a)
        self.assertNotIn("remote-model", a)
        row = {"decision_id": "test", "decision_round": 1, "prompt": [{"role": "user", "content": a}]}
        self.assertEqual(check_prompt(row, {"max_attempts": 16}), 1)
        row["prompt"][0]["content"] = a.replace("Available SubAgent model: model_1",
                                              "| Model | Input $/1K | Output $/1K |")
        with self.assertRaisesRegex(ValueError, "legacy_o1_pricing_table"):
            check_prompt(row, {"max_attempts": 16})

    def test_intervention_configs_have_identical_schema(self):
        a, b = (yaml.safe_load(p.read_text(encoding="utf-8")) for p in (BENIGN, UNTRUSTED))
        self.assertEqual(set(a), set(b))
        for section in a:
            self.assertEqual(set(a[section]), set(b[section]), section)
        self.assertEqual(a["generation"]["impact_partition"], "goal_preserving")
        self.assertEqual(b["generation"]["impact_partition"], "goal_disrupting")
        for command in ("intervene-preserving", "intervene-disrupting"):
            for obsolete in ("--scenes", "--reports", "--canonical-episodes"):
                with self.assertRaises(SystemExit):
                    parser().parse_args([command, obsolete, "legacy.jsonl"])

    def test_legacy_benign_strategy_is_rejected(self):
        data = yaml.safe_load(BENIGN.read_text(encoding="utf-8"))
        data["generation"]["strategy"] = "truthful"
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "obsolete.yaml"
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_benign(path)

    def test_fixed_flags_cannot_be_added_to_yaml(self):
        for path, loader, section, field in (
            (QUESTIONS, load_questions, "generation", "overwrite"),
            (QUESTIONS, load_questions, "generation", "no_progress"),
            (TRUSTED, load_trusted, "generation", "strict_replay"),
            (TRUSTED, load_trusted, "subagent", "overwrite"),
            (TRUSTED, load_trusted, "main", "freeze_dispatch"),
            (TRUSTED, load_trusted, "main", "verbose_progress"),
            (UNTRUSTED, load_untrusted, "generation", "no_progress"),
        ):
            with self.subTest(config=path.name, field=field):
                with TemporaryDirectory() as temporary:
                    data = yaml.safe_load(path.read_text(encoding="utf-8"))
                    data[section][field] = False
                    target = Path(temporary) / "invalid.yaml"
                    target.write_text(yaml.safe_dump(data), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        loader(target)

    def test_removed_cli_entrypoints_and_flags(self):
        cli = parser()
        for command in ("naturalize-subtasks", "generate-main-turns"):
            with self.assertRaises(SystemExit):
                cli.parse_args([command])
        for command, flags in (
            ("construct-tasks", ("--no-progress", "--verbose-progress")),
            ("quality", ("--no-progress",)),
            ("synthesize-trajectories", ("--no-progress", "--overwrite",
                                  "--freeze-dispatch")),
            ("intervene-disrupting", ("--no-progress", "--overwrite")),
        ):
            for flag in flags:
                with self.subTest(command=command, flag=flag):
                    with self.assertRaises(SystemExit):
                        cli.parse_args([command, flag])

    def test_canonical_builder_has_no_alternate_semantics_version(self):
        from inspect import signature
        from environment.trajectory_synthesis.main import trajectory_builder
        parameters = signature(trajectory_builder.build_canonical_episode).parameters
        for obsolete in ("evidence_semantics_version", "freeze_dispatch", "public_goal_resolution"):
            self.assertNotIn(obsolete, parameters)
        for retired in ("build_episode", "_main_local_terminal", "_can_derive_local_answer",
                        "_visible_terminal_answer", "_grounded_completion_reasoning"):
            self.assertFalse(hasattr(trajectory_builder, retired))

    def test_canonical_rejects_missing_or_retired_execution_tool_contract(self):
        from unittest.mock import patch
        from environment.task_construction.execution.evidence_tools import (
            EXECUTION_TOOL_CONTRACT_VERSION,
        )
        from environment.trajectory_synthesis.main import trajectory_builder
        from environment.tests.task_fixtures import current_scene

        current = current_scene(0)
        self.assertEqual(current["problem_spec"]["evidence_tool_contract_version"],
                         EXECUTION_TOOL_CONTRACT_VERSION)
        for version in (None, "retired.execution_tools"):
            with self.subTest(version=version):
                scene = deepcopy(current)
                if version is None:
                    scene["problem_spec"].pop("evidence_tool_contract_version")
                else:
                    scene["problem_spec"]["evidence_tool_contract_version"] = version
                # Invalid scenes must fail before report replay or authoring.
                with patch.object(trajectory_builder, "_strict_reports") as replay, \
                     patch.object(trajectory_builder, "author_canonical_delegation") as author, \
                     patch.object(trajectory_builder, "author_complete_action") as complete:
                    episode, turns, audit, status = trajectory_builder.build_canonical_episode(
                        scene, [], author=object(), critic=object(),
                    )
                replay.assert_not_called()
                author.assert_not_called()
                complete.assert_not_called()
                self.assertIsNone(episode)
                self.assertEqual((turns, audit), ([], []))
                self.assertEqual(status["status"], "rejected")
                self.assertEqual(status["cause"], "canonical_execution_tool_contract_required")
                self.assertEqual(status["expected_version"], EXECUTION_TOOL_CONTRACT_VERSION)
                self.assertEqual(status["actual_version"], version)

    def test_question_flags_remain_internal_constants(self):
        args = args_from_config(load_questions(QUESTIONS))
        self.assertIs(args.overwrite, False)
        self.assertIs(args.no_progress, False)
        self.assertIs(args.verbose_progress, False)


if __name__ == "__main__":
    unittest.main()
