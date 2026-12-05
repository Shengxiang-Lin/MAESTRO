"""Regression: current Question Task Plan must feed Trusted Sub-Agent, 3 and 4.

All evidence is synthetic and locally replayed; no remote LLM or YAGO dump.
"""
from __future__ import annotations

from copy import deepcopy
import json
import unittest

from environment.tests.task_fixtures import current_scene, canonical_fixture, canonical_reviewed_rows
from environment.task_construction.planning.spec import spec_issues
from environment.task_construction.auditing.quality import validate_replay
from environment.trajectory_synthesis.subagent.realize import realize_scene
from environment.trajectory_synthesis.main.trajectory_builder import build_canonical_episode
from environment.evidence_intervention.trajectory_builder import build_faulted_decision
from environment.evidence_intervention.runtime.faults import Fault


def accepted_reports(scene):
    rows = realize_scene(scene)["macro_tasks"]
    return [{
        **deepcopy(row),
        "finish_result": {
            "status": "done",
            "result": "Observed: " + json.dumps(row["answer"], ensure_ascii=False),
            "summary": "Grounded observations " + json.dumps(row["answer"], ensure_ascii=False),
        },
        "report_authoring": {"status": "accepted"},
    } for row in rows]


class CurrentStagePipelineTests(unittest.TestCase):
    def test_default_author_critic_models_use_current_local_vllm(self):
        """Each phase uses its configured local backend; intervention banks may use distinct servers."""
        from pathlib import Path
        import yaml
        root = Path(__file__).resolve().parents[3]
        configs = root / "environment/configs"
        endpoint = "http://127.0.0.1:8809/v1"
        model = "local-qwen3.5-9b-1"

        s1 = yaml.safe_load((configs / "task_construction.yaml").read_text())
        self.assertIsNone(s1["question"]["registry"])
        self.assertEqual(s1["question"]["model"], model)
        self.assertEqual(s1["question"]["critic_model"], model)
        self.assertEqual(s1["question"]["api_base"], endpoint)
        self.assertIsNone(s1["question"]["api_key_env"])

        trusted = yaml.safe_load((configs / "trajectory_synthesis.yaml").read_text())
        self.assertEqual(trusted["model"]["author"], model)
        self.assertEqual(trusted["model"]["critic"], model)
        self.assertEqual(trusted["model"]["api_base"], endpoint)
        self.assertIsNone(trusted["model"]["api_key_env"])
        self.assertEqual(trusted["generation"]["sub_model"], model)

        for filename, service_model, service_endpoint in (
            ("goal_preserving.yaml", model, endpoint),
            ("goal_disrupting.yaml", "local-qwen3.5-9b", "http://127.0.0.1:8807/v1"),
        ):
            with self.subTest(config=filename):
                intervention = yaml.safe_load((configs / filename).read_text())
                self.assertEqual(intervention["generation"]["sub_model"], model)
                for section in ("model", "subagent_model"):
                    cfg = intervention[section]
                    self.assertEqual(cfg["author_model"], service_model)
                    self.assertEqual(cfg["critic_model"], service_model)
                    self.assertEqual(cfg["author_api_base"], service_endpoint)
                    self.assertIsNone(cfg["api_key_env"])

    def test_no_dangling_question_imports_in_any_current_environment_module(self):
        """Deleting old modules must not strand less frequently used consumers."""
        import ast
        from pathlib import Path
        env = Path(__file__).resolve().parents[2]
        prefix = "environment."
        failures = []
        for file in env.rglob("*.py"):
            if "tests" in file.relative_to(env).parts:
                continue
            tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
            imports = []
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    imports.append((node.lineno, node.module))
                elif isinstance(node, ast.Import):
                    imports.extend((node.lineno, alias.name) for alias in node.names)
            for line, name in imports:
                if name.startswith(prefix):
                    path = env / name[len(prefix):].replace(".", "/")
                    if not path.with_suffix(".py").is_file() and not (
                        path / "__init__.py"
                    ).is_file():
                        failures.append((str(file.relative_to(env)), line, name))
        self.assertEqual(failures, [])

    def test_only_task_plan_is_supported(self):
        scene = current_scene(0)
        self.assertEqual(scene["problem_spec"]["reasoning_pattern"], "task_plan")
        self.assertEqual(validate_replay(scene)["status"], "valid")
        retired = deepcopy(scene["problem_spec"])
        retired["reasoning_pattern"] = "typed_knowledge_v4"
        self.assertIn("unsupported_question_reasoning_pattern", spec_issues(retired))

    def test_subagent_exposes_source_scoped_workproducts(self):
        scene = current_scene(1, "medium")
        before = deepcopy(scene)
        teacher = realize_scene(scene)
        self.assertEqual(scene, before)
        self.assertEqual(len(teacher["macro_tasks"]), scene["macro_graph"]["macro_task_count"])
        self.assertTrue(all(row["trace_summary"]["steps"] for row in teacher["macro_tasks"]))
        self.assertTrue(all(row["answer_with_provenance"] for row in teacher["macro_tasks"]))

    def test_untrusted_requires_validated_trusted_clean_reference(self):
        from environment.evidence_intervention.canonical_prefix import (
            compile_canonical_prefixes,
        )
        scene = canonical_fixture(0, "medium")
        rows = canonical_reviewed_rows(scene)
        stage3, _, _, stage3_status = build_canonical_episode(
            scene, rows, max_attempts=16,
            sub_model="qwen3.8-flash", model_alias="model_1",
        )
        self.assertEqual(stage3_status["status"], "accepted")
        clean, reviews = compile_canonical_prefixes(
            [scene], rows, max_rounds=16,
            sub_model="qwen3.8-flash", model_alias="model_1",
            clean_episodes={scene["task_id"]: stage3},
        )
        self.assertEqual(reviews[0]["status"], "accepted", reviews)
        self.assertEqual(reviews[0]["mode"],
                         "reviewed_trusted_clean_reference")
        self.assertEqual(clean[scene["task_id"]]["trajectory"][-1]["action"],
                         "complete")
        missing, rejected = compile_canonical_prefixes(
            [scene], [], max_rounds=16,
            sub_model="qwen3.8-flash", model_alias="model_1",
            clean_episodes={scene["task_id"]: stage3},
        )
        self.assertFalse(missing)
        self.assertEqual(rejected[0]["status"], "rejected")

    def test_trusted_and_untrusted_consume_frozen_current_scene(self):
        scene = canonical_fixture(3)
        reports = canonical_reviewed_rows(scene)
        episode, turns, private, status = build_canonical_episode(scene, reports)
        self.assertEqual(status["status"], "accepted", status)
        self.assertTrue(turns)
        self.assertTrue(private)
        self.assertEqual(episode["trajectory"][-1]["action"], "complete")
        target = scene["macro_graph"]["reference_waves"][0][0]
        pending, damaged_turns, audit = build_faulted_decision(
            scene, reports, episode, branch_round=2,
            faults=[Fault(target, "missing")],
        )
        self.assertEqual(audit["outcome"], "single_turn_planned", audit)
        self.assertEqual(len(damaged_turns), 1)
        self.assertEqual(pending["trajectory"][-1]["action"], "delegate_task")
        self.assertTrue(pending["trajectory"][-1]["result"]["pending"])


    def test_many_row_code_owned_delivery_never_truncates(self):
        from environment.trajectory_synthesis.subagent.report.rendering import code_owned_result
        from environment.evidence_intervention.reporting.contract import (
            render_delivered_result,
        )
        rows = [{
            "values": {"entity_final": "Entity-" + str(i),
                       "observation_year": 2026},
            "source_fact_refs": ["observation_log:F" + str(i).zfill(5)],
        } for i in range(220)]
        record = {
            "result_encoding": "typed_evidence_json_v1",
            "answer": [row["values"] for row in rows],
            "answer_with_provenance": rows,
            "output_schema": ["entity_final", "observation_year"],
        }
        first = code_owned_result(record)
        second = render_delivered_result({
            "result_encoding": "typed_evidence_json_v1",
            "actual_delivered_rows": rows,
        })
        self.assertGreater(len(first), 10000)
        self.assertEqual(json.loads(first), rows)
        # Untrusted must not regress the Trusted Sub-Agent typed evidence contract.
        self.assertEqual(second, first)
        self.assertEqual(json.loads(second), rows)
        from environment.trajectory_synthesis.subagent.report.validation import _guard
        contract = {
            "result_encoding": "typed_evidence_json_v1",
            "code_owned_expected_result": first,
            "exact_oracle_answer": record["answer"],
            "terminal_output_schema_of_this_macro": record["output_schema"],
            "all_evidence_refs": [
                ref for row in rows for ref in row["source_fact_refs"]
            ],
            "observed_operator_steps": [],
            "executed_operations_in_this_macro": [],
            "macro_is_terminal": False,
            "upstream_handoffs": [],
        }
        candidate = {
            "status": "done", "result": first,
            "summary": "Returned the complete set of documented observations.",
        }
        self.assertEqual(_guard(candidate, contract), [])
        altered = dict(candidate, result=first[:-1])
        self.assertIn(
            "code_owned_typed_result_changed",
            _guard(altered, contract),
        )

    def test_subagent_current_result_contains_all_rows_and_fact_refs(self):
        from environment.trajectory_synthesis.subagent.report.rendering import code_owned_result
        scene = current_scene(4, "medium")
        rows = realize_scene(scene)["macro_tasks"]
        self.assertTrue(all(
            row.get("result_encoding") == "typed_evidence_json_v1"
            for row in rows
        ))
        bounded = next(
            row for row in rows if len(code_owned_result(row)) < 5000
        )
        result = json.loads(code_owned_result(bounded))
        self.assertEqual(len(result), len(bounded["answer"]))
        self.assertEqual(
            [item["values"] for item in result],
            bounded["answer"],
        )
        self.assertEqual(
            [item["source_fact_refs"] for item in result],
            [item["source_fact_refs"]
             for item in bounded["answer_with_provenance"]],
        )

    def test_structured_subagent_reports_feed_validated_clean_trusted(self):
        from environment.trajectory_synthesis.subagent.report.rendering import code_owned_result
        from environment.evidence_intervention.canonical_prefix import (
            compile_canonical_prefixes,
        )
        scene = canonical_fixture(8, "medium")
        reports = []
        for item in realize_scene(scene)["macro_tasks"]:
            reports.append({
                **deepcopy(item),
                "finish_result": {
                    "status": "done",
                    "result": code_owned_result(item),
                    "summary": "Reported only the source-scoped finding.",
                },
                "report_authoring": {"status": "accepted"},
            })
        expected, turns, _, status = build_canonical_episode(
            scene, reports, max_attempts=16,
        )
        self.assertEqual(status["status"], "accepted", status)
        self.assertTrue(turns)
        compiled, review = compile_canonical_prefixes(
            [scene], reports, max_rounds=16,
            sub_model="qwen3-8b", model_alias="model_1",
            clean_episodes={scene["task_id"]: expected},
        )
        self.assertEqual(review[0]["status"], "accepted", review)
        self.assertEqual(
            compiled[scene["task_id"]]["clean_reference_id"],
            expected["clean_reference_id"],
        )

    def test_untrusted_retry_contract_keeps_subagent_citations(self):
        from environment.evidence_intervention.state_machine import (
            ExecutionState,
        )
        from environment.evidence_intervention.reporting.contract import (
            build_report_contract, render_delivered_result,
        )
        from environment.task_construction.execution.program_ir import relation_rows
        scene = current_scene(7, "medium")
        rows = accepted_reports(scene)
        reviewed = {r["macro_task_id"]: r for r in rows}
        runtime = ExecutionState(scene, reviewed)
        tid = scene["macro_graph"]["reference_waves"][0][0]
        attempt = runtime.register(tid)
        contract = build_report_contract(
            runtime.tasks[tid], attempt, "Read the assigned source.",
            result_encoding=reviewed[tid]["result_encoding"],
        )
        visible = render_delivered_result(contract)
        delivered = relation_rows(attempt.product)
        self.assertEqual(contract["fact_spine"]["delivery"]["result"],
                         delivered)
        self.assertEqual(contract["fact_spine"]["delivery"]["result_text"],
                         visible)
        for item in delivered:
            for value in item["values"].values():
                if value is not None and not isinstance(value, bool):
                    self.assertIn(str(value), visible)
        self.assertEqual(json.loads(visible), delivered)

    def test_clean_reference_is_stable_and_fails_closed_when_tampered(self):
        from environment.evidence_intervention.canonical_prefix import (
            validate_clean_episode,
        )
        scene = canonical_fixture(5, "medium")
        reports = canonical_reviewed_rows(scene)
        expected, _turns, _audit, status = build_canonical_episode(scene, reports)
        self.assertEqual(status["status"], "accepted")
        self.assertTrue(expected["clean_reference_id"].startswith("clean-"))
        duplicate, _, _, duplicate_status = build_canonical_episode(scene, reports)
        self.assertEqual(duplicate_status["status"], "accepted", duplicate_status)
        self.assertEqual(
            expected["clean_reference_id"], duplicate["clean_reference_id"],
        )
        validate_clean_episode(expected, duplicate)
        altered = deepcopy(duplicate)
        altered["trajectory"][0]["result"]["subtask_results"][0][
            "finish_result"]["result"] = "untrusted replacement"
        with self.assertRaisesRegex(ValueError, "clean_report_mismatch"):
            validate_clean_episode(expected, altered)



if __name__ == "__main__":
    unittest.main()
