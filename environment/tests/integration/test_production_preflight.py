"""Offline tests for production readiness, never contacting a real service."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from environment.maintenance import preflight


class ProductionPreflightTests(TestCase):
    def test_default_configs_deduplicate_model_probes_and_skip_capacity_services(self):
        tasks = preflight.args_from_config(preflight.load_tasks(), target=50)
        canonical = preflight.load_canonical()
        banks = [preflight.load_intervention(path) for path in
                 (preflight.PRESERVING_CONFIG, preflight.DEFAULT_CONFIG)]
        production = preflight.model_requirements(tasks, canonical, banks)
        capacity = preflight.model_requirements(tasks, canonical, [])
        self.assertEqual(len(production), 2)
        self.assertEqual(len(capacity), 1)
        self.assertEqual({role for pairs in production.values() for role, _ in pairs
                          if role.startswith("goal_disrupting")},
                         {"goal_disrupting/main/author", "goal_disrupting/main/critic",
                          "goal_disrupting/subagent/author", "goal_disrupting/subagent/critic"})
        self.assertEqual(preflight.check_services(production,
                         probe=lambda base, key: {model for _, model in production[(base, key)]}), [])

    def test_wrong_model_and_unreachable_service_fail_closed(self):
        requirements = {("http://localhost:8807/v1", None): {("main/author", "expected")}}
        self.assertIn("model_not_advertised", preflight.check_services(
            requirements, probe=lambda *_: {"other"})[0])

        def unavailable(*_):
            raise OSError("private details")

        error = preflight.check_services(requirements, probe=unavailable)[0]
        self.assertIn("model_service_unavailable", error)
        self.assertNotIn("private details", error)

    def test_yago_inventory_requires_nonempty_readable_source(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                preflight.check_yago(directory)
            source = directory / "facts.ttl"
            source.touch()
            with self.assertRaisesRegex(ValueError, "empty_yago_source"):
                preflight.check_yago(directory)
            source.write_text("test", encoding="utf-8")
            self.assertEqual(preflight.check_yago(directory), 1)

    def test_all_production_review_policies_explicitly_disable_thinking(self):
        tasks = preflight.args_from_config(preflight.load_tasks(), target=50)
        canonical = preflight.load_canonical()
        banks = [preflight.load_intervention(path) for path in
                 (preflight.PRESERVING_CONFIG, preflight.DEFAULT_CONFIG)]
        policies = preflight.generation_requirements(tasks, canonical, banks)
        self.assertTrue(any(key[3:5] == (False, 2048) for key in policies))
        self.assertTrue(all(key[3] is False for key in policies))
        self.assertTrue(all(key[4] in (2048, 4096) for key in policies))
        self.assertEqual({role for roles in policies.values() for role in roles}, {
            "tasks/question/author", "tasks/question/critic",
            "canonical/subagent/author", "canonical/subagent/critic",
            "canonical/main/author", "canonical/main/critic",
            *(f"{bank}/{role}/{reviewer}"
              for bank in ("goal_preserving", "goal_disrupting")
              for role in ("main", "subagent") for reviewer in ("author", "critic")),
        })
        self.assertIs(tasks.scenario_author_enable_thinking, False)
        self.assertIs(tasks.scenario_critic_enable_thinking, False)
        self.assertTrue(any(key[3:5] == (False, 4096) for key in policies))
        self.assertEqual(preflight.check_generation(policies, probe=lambda *_: {"status": "ok"}), [])
        self.assertEqual(len(preflight.check_generation(policies, probe=lambda *_: {})), len(policies))
        capacity = preflight.generation_requirements(tasks, canonical, [])
        self.assertTrue(all(":8809/" in key[0] for key in capacity))
