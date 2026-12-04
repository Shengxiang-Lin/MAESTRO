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
        self.assertEqual(result["max_attempts"], 10)
        self.assertEqual(result["sub_model"], "qwen3.7-flash")
        self.assertEqual(result["context_tokens"], 16384)
        self.assertEqual(result["completion_tokens"], 8192)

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
        for builder in (trajectory_builder.build_canonical_episode,
                        trajectory_builder.build_episode):
            self.assertNotIn("evidence_semantics_version", signature(builder).parameters)
        for retired in ("_main_local_terminal", "_can_derive_local_answer",
                        "_visible_terminal_answer", "_grounded_completion_reasoning"):
            self.assertFalse(hasattr(trajectory_builder, retired))

    def test_question_flags_remain_internal_constants(self):
        args = args_from_config(load_questions(QUESTIONS))
        self.assertIs(args.overwrite, False)
        self.assertIs(args.no_progress, False)
        self.assertIs(args.verbose_progress, False)


if __name__ == "__main__":
    unittest.main()
