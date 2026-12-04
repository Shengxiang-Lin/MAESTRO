"""Regression tests for the maintained Stage 1 Goal/World/Question pipeline."""
from __future__ import annotations

from collections import Counter
import copy
import json
import unittest

from environment.task_construction.planning.goal_plan import (
    OUTPUT_KINDS, _build_operation_dag, build_measurements,
    evaluate_goal_value, goal_question, operation_subgraph_leq,
    sample_output, validate_operation_graph,
)


def fixture():
    from environment.task_construction.grounding.yago import Edge, KnowledgeGraph
    prefix = "http://schema.org/"
    return KnowledgeGraph(edges=[
        Edge("https://example.org/person", prefix+"birthPlace",
             "https://example.org/town"),
        Edge("https://example.org/town", prefix+"containedInPlace",
             "https://example.org/region"),
        Edge("https://example.org/region", prefix+"containedInPlace",
             "https://example.org/country"),
    ], input_file="stage1-generator-test.ttl", scanned=3)


class Stage1GeneratorTests(unittest.TestCase):
    def test_current_yago_reader_turtle_and_zip(self):
        """Retain YAGO parsing tests after removing old Macro v3 generators."""
        import random
        import tempfile
        import zipfile
        from pathlib import Path
        from environment.task_construction.grounding.yago import load_yago

        turtle = (
            "@prefix ex: <http://example.org/> .\n"
            "@prefix schema: <http://schema.org/> .\n"
            "ex:Alice schema:birthPlace ex:Town .\n"
            "ex:Town schema:containedInPlace ex:Country .\n"
            "ex:Bob schema:memberOf ex:Team .\n"
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "yago-4.6-facts.ttl"
            raw.write_text(turtle, encoding="utf-8")
            graph = load_yago(root, max_triples=100, max_edges=20)
            self.assertEqual(len(graph.edges), 3)
            self.assertEqual(
                len(graph.choose_walk(random.Random(4), min_hops=2,
                                     max_hops=2)), 2,
            )
            raw.unlink()
            zipped = root / "yago-4.6-facts.zip"
            with zipfile.ZipFile(zipped, "w") as archive:
                archive.writestr("yago-facts.ttl", turtle)
            zipped_graph = load_yago(root, max_triples=100, max_edges=20)
            self.assertEqual(len(zipped_graph.edges), 3)
            self.assertTrue(zipped_graph.input_file.endswith(".zip"))

    def test_task_construction_relative_imports_resolve(self):
        """Check the maintained package, including imports outside a pilot."""
        import ast
        from pathlib import Path
        package = Path(__file__).resolve().parents[2] / "task_construction"
        files = sorted(package.rglob("*.py"))
        self.assertTrue(files, "Missing maintained task_construction package")
        failures = []
        for file in files:
            tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or not node.level or not node.module:
                    continue
                base = file.parent
                for _ in range(node.level - 1):
                    base = base.parent
                module = base.joinpath(*node.module.split("."))
                if not (module.with_suffix(".py").is_file() or
                        (module / "__init__.py").is_file()):
                    failures.append((str(file.relative_to(package)),
                                     node.lineno, node.module))
        self.assertFalse(failures, failures)

    def test_single_supported_config_and_output_first_partial_order(self):
        from environment.task_construction.config import DEFAULT_CONFIG, args_from_config, load_config
        self.assertEqual(DEFAULT_CONFIG.name, "task_construction.yaml")
        config = load_config(DEFAULT_CONFIG)
        args = args_from_config(config)
        self.assertEqual(args.macro_task_range, (5, 12))
        self.assertFalse(hasattr(args, "difficulty_mix"))
        self.assertIsNotNone(args.knowledge_yago)
        self.assertEqual(args.question_model, "local-qwen3.5-9b-1")
        self.assertEqual(args.question_critic_model, "local-qwen3.5-9b-1")
        self.assertEqual(args.question_api_base, "http://127.0.0.1:8809/v1")
        # A null Critic endpoint inherits the Author API base in the
        # client factory; args_from_config preserves the explicit null.
        self.assertIsNone(args.question_critic_api_base)
        self.assertIsNone(args.question_api_key_env)
        self.assertIsNone(args.question_author_temperature)
        self.assertIsNone(args.question_author_top_p)
        self.assertIsNone(args.question_critic_temperature)
        self.assertIsNone(args.question_critic_top_p)
        modified = copy.deepcopy(config)
        modified["generation"]["task_plan_composer"] = "legacy"
        self.assertIn("task_plan_composer", modified["generation"])
        self.assertNotIn("task_plan_composer", config["generation"])
        selections = [sample_output(17, i) for i in range(240)]
        self.assertEqual({q["kind"] for q in selections}, set(OUTPUT_KINDS))
        self.assertGreater(len({
            tuple(q["bindings"].values()) for q in selections
        }), 15)
        for output in selections:
            goal = _build_operation_dag(output)
            self.assertEqual(validate_operation_graph(goal), [])
            seen = set()
            for node in goal["operations"]:
                self.assertTrue(set(node["inputs"]) <= seen)
                seen.add(node["id"])
        smaller = _build_operation_dag({
            "kind": "single_number", "fields": {"answer": "int"},
            "bindings": {"answer": "difference"},
        })
        larger = _build_operation_dag({
            "kind": "structured_multi_field",
            "fields": {"difference": "int", "ratio": "float"},
            "bindings": {"difference": "difference", "ratio": "ratio"},
        })
        self.assertTrue(operation_subgraph_leq(smaller, larger))
        self.assertFalse(operation_subgraph_leq(larger, smaller))

    def test_multifield_semantic_coherence(self):
        from environment.task_construction.planning.goal_plan import (
            PAIRED_NEEDS, sample_output,
        )
        kinds = set()
        for ordinal in range(400):
            output = sample_output(17, ordinal)
            kinds.add(output["kind"])
            if output["kind"] != "structured_multi_field":
                continue
            families = {
                PAIRED_NEEDS[field]
                for field in output["bindings"].values()
                if field not in {"entity", "observation_count"}
            }
            self.assertLessEqual(len(families), 1, output)
            self.assertGreaterEqual(len(families), 1, output)
        self.assertEqual(kinds, set(OUTPUT_KINDS))

    def test_question_registry_legacy_override_and_missing_model(self):
        from environment.task_construction.config import DEFAULT_CONFIG, args_from_config, load_config
        values = load_config(DEFAULT_CONFIG)
        old = copy.deepcopy(values)
        old["question"].pop("registry")
        old["question"].update({
            "api_base": "http://127.0.0.1:8807/v1",
            "model": "local-qwen3.5-9b",
            "critic_api_base": "http://127.0.0.1:8807/v1",
            "critic_model": "local-qwen3.5-9b",
            "api_key_env": None,
            "critic_api_key_env": None,
        })
        legacy = args_from_config(old)
        self.assertEqual(legacy.question_model, "local-qwen3.5-9b")
        self.assertEqual(legacy.question_api_base, "http://127.0.0.1:8807/v1")
        self.assertIsNone(legacy.question_author_top_p)
        # Missing names are errors when the registry is explicitly enabled;
        # the currently configured local vLLM bypasses that registry.
        invalid = copy.deepcopy(values)
        invalid["question"]["registry"] = "config/model_config.yaml"
        invalid["question"]["model"] = "absent_model_123"
        with self.assertRaisesRegex(ValueError, "question_model_not_in_registry"):
            args_from_config(invalid)
        remote = copy.deepcopy(values)
        remote["question"].update({
            "registry": "config/model_config.yaml",
            "model": "qwen3.8-flash",
            "critic_model": "qwen3.8-flash",
            "api_base": None,
            "critic_api_base": None,
        })
        registry_args = args_from_config(remote)
        self.assertEqual(
            registry_args.question_api_base,
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        self.assertEqual(registry_args.question_author_top_p, 0.9)

    def test_retired_config_keys_are_rejected(self):
        from environment.task_construction.config import load_config, DEFAULT_CONFIG
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import yaml
        valid = yaml.safe_load(DEFAULT_CONFIG.read_text())
        for section, key, value in (
            ("generation", "task_plan_composer", "legacy"),
            ("generation", "knowledge_variant", "graph_first"),
            ("generation", "knowledge_world_mode", "witnessed"),
            ("input", "mmqa", "legacy.jsonl"),
        ):
            with self.subTest(section=section, key=key):
                bad = copy.deepcopy(valid)
                bad[section][key] = value
                with TemporaryDirectory() as temp:
                    path = Path(temp) / "invalid.yaml"
                    path.write_text(yaml.safe_dump(bad))
                    with self.assertRaises(ValueError):
                        load_config(path)

    def test_canonical_cli_construction_with_real_rdf_fixture(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from environment.task_construction.config import DEFAULT_CONFIG, load_config, args_from_config
        from environment.task_construction.construction import construct_scenes
        from environment.task_construction.authoring.question import reference_question
        with TemporaryDirectory() as temp:
            root = Path(temp)
            rdf = root / "yago-4.6-facts.ttl"
            rdf.write_text(
                "@prefix p: <https://example.org/> .\n"
                "@prefix s: <http://schema.org/> .\n"
                "p:person s:birthPlace p:town .\n"
                "p:town s:containedInPlace p:region .\n"
                "p:region s:containedInPlace p:country .\n"
            )
            opts = args_from_config(
                load_config(DEFAULT_CONFIG),
                output_dir=root / "generated", target=3,
            )
            opts.no_progress = True
            opts.knowledge_yago = rdf
            opts.max_records = 20
            opts.question_model = None
            opts.question_api_base = None
            opts.scenario_model = None
            opts.scenario_api_base = None
            result = construct_scenes(opts)
            self.assertEqual(result["status"], "done", result)
            self.assertEqual(result["generated"], 3)
            rows = [
                json.loads(line)
                for line in (root / "generated" / "scenes.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(rows), 3)
            from environment.task_construction.auditing.report import quality_report, production_report
            full_quality = quality_report(rows, no_progress=True)
            self.assertNotIn("macro_first_v2", full_quality)
            self.assertNotIn("evidence_graph", full_quality)
            self.assertEqual(full_quality["macro_first"]["scenes"], len(rows))
            self.assertNotIn("hybrid_world_v3", full_quality["knowledge_world_grounding"])
            with self.assertRaisesRegex(ValueError, "quality_requires_task_plan_scenes"):
                quality_report([{"problem_spec": {"reasoning_pattern": "typed_knowledge_v3"}}], no_progress=True)
            compact_quality = production_report(full_quality)
            for key in ("status", "checked", "question_publishable", "replay_pass", "replay_fail", "issue_counts"):
                self.assertEqual(compact_quality[key], full_quality[key])
            self.assertEqual(compact_quality["macro_graph_diversity"]["graph_to_question_contract_failures"],
                             full_quality["macro_graph_diversity"]["graph_to_question_contract_failures"])
            self.assertNotIn("top_repeated_abstract_shapes", compact_quality["question_surface"])
            self.assertFalse((opts.output_dir / "difficulty_audit.jsonl").exists())
            self.assertFalse((opts.output_dir / "private/diagnostics/scene_audit.jsonl").exists())
            self.assertTrue(all("difficulty_audit" in row for row in rows))
            opts.output_dir = root / "diagnostic"
            opts.diagnostics = True
            diagnostic_result = construct_scenes(opts)
            self.assertEqual(diagnostic_result["generated"], 3)
            diagnostic_rows = [json.loads(line) for line in
                               (opts.output_dir / "scenes.jsonl").read_text().splitlines()]
            self.assertEqual(rows, diagnostic_rows)
            audit_rows = [json.loads(line) for line in
                          (opts.output_dir / "private/diagnostics/scene_audit.jsonl").read_text().splitlines()]
            self.assertEqual([row["task_id"] for row in rows], [row["task_id"] for row in audit_rows])
            self.assertTrue(all(row["problem_spec"]["macro_plan"][
                "composer_policy"] == "output_first" for row in rows))
            self.assertTrue(all(
                row["gold_answer"] and row["question"] ==
                reference_question(row["problem_spec"]) for row in rows
            ))

    def test_seeded_measurements_have_no_constant_answer_shortcut(self):
        seen = {}
        binding = {
            "target_case": "target",
            "candidate_paths": {
                "target": [{"object_label": "Alpha"}],
                "shadow1": [{"object_label": "Beta"}],
                "shadow2": [{"object_label": "Gamma"}],
            },
        }
        for ordinal in range(600):
            goal = _build_operation_dag(sample_output(17, ordinal))
            if not goal["capabilities"]:
                continue
            measured = build_measurements(
                plan={"goal_spec": goal}, binding=binding,
                seed=17, ordinal=ordinal,
            )
            answer = evaluate_goal_value(measured["by_case"]["target"], goal)
            for name, semantic in goal["output_spec"]["bindings"].items():
                value = answer[name] if isinstance(answer, dict) else answer
                seen.setdefault(semantic, set()).add(
                    json.dumps(value, sort_keys=True)
                )
            other = [
                evaluate_goal_value(row, goal)
                for case, row in measured["by_case"].items()
                if case != "target"
            ]
            self.assertTrue(all(x != answer for x in other))
        for semantic in (
            "duration_days", "distance_km", "observation_count",
            "difference", "ratio", "first_count", "second_count",
        ):
            self.assertGreaterEqual(
                len(seen.get(semantic, [])), 8,
                (semantic, seen.get(semantic)),
            )
        self.assertEqual(len(seen["conclusion"]), 2)

    def test_twelve_macro_task_scene_passes_final_quality_audit(self):
        """Regression: final quality gate must match the planner's 12 cap."""
        from environment.task_construction.planning.goal_plan import MAX_MACRO_TASKS
        from environment.task_construction.auditing.quality import (
            audit_scene, compile_and_validate,
        )
        from environment.task_construction.authoring.question import reference_question
        from environment.tests.task_fixtures import current_scene

        self.assertEqual(MAX_MACRO_TASKS, 12)
        # Ordinal 9 uses the output-first hard route with exactly 12 Macros.
        scene = current_scene(9)
        self.assertEqual(scene["macro_graph"]["macro_task_count"], MAX_MACRO_TASKS)
        self.assertEqual(audit_scene(scene)["status"], "valid")
        rebuilt = compile_and_validate(
            scene["problem_spec"], reference_question(scene["problem_spec"]),
        )
        self.assertEqual(rebuilt["macro_graph"]["macro_task_count"],
                         MAX_MACRO_TASKS)

    def test_world_gold_replay_necessity_and_subagent(self):
        from environment.task_construction.planning.task_plan import make_spec, validate_spec
        from environment.task_construction.authoring.question import reference_question, guard_question
        from environment.task_construction.auditing.quality import (
            compile_and_validate, validate_replay,
        )
        from environment.trajectory_synthesis.subagent.realize import realize_scene
        from environment.task_construction.pipeline import quality_report

        selected = {}
        for ordinal in range(180):
            output = sample_output(17, ordinal)
            profile = _build_operation_dag(output)
            key = (output["kind"], tuple(profile["capabilities"]))
            selected.setdefault(key, ordinal)
        self.assertEqual({k[0] for k in selected}, set(OUTPUT_KINDS))
        self.assertTrue(any(len(k[1]) >= 2 for k in selected))
        scenes = []
        for (kind, caps), ordinal in selected.items():
            spec = make_spec(
                fixture(), seed=17, ordinal=ordinal,
                difficulty="medium" if ordinal%2 else "hard",
            )
            self.assertEqual(validate_spec(spec), [], (kind, caps))
            plan = spec["macro_plan"]
            self.assertEqual(validate_operation_graph(plan["goal_spec"]), [])
            self.assertLessEqual(len(plan["macro_tasks"]), 12)
            question = reference_question(spec)
            self.assertEqual(guard_question(question, spec), [], (kind, caps))
            scene = compile_and_validate(spec, question)
            self.assertEqual(validate_replay(scene)["status"], "valid")
            audit = scene["difficulty_audit"]["macro_first_audit"]
            self.assertTrue(audit["candidate_information_necessity"]["passed"])
            self.assertTrue(audit["source_counterfactuals_pass"])
            answer = scene["gold_answer"][0]["answer"]
            if caps:
                world = plan["world_binding"]["world_model"]["goal_measurements"]
                expected = evaluate_goal_value(
                    world["by_case"][plan["world_binding"]["target_case"]],
                    plan["goal_spec"],
                )
                self.assertEqual(answer, expected)
            realized = realize_scene(scene, strict=True)
            self.assertEqual(len(realized["macro_tasks"]),
                             scene["macro_graph"]["macro_task_count"])
            scenes.append(scene)
        report = quality_report(scenes, no_progress=True)
        task_stats = report["knowledge_world_grounding"]["single_task_plan"]
        self.assertEqual(set(task_stats["goal_output_distribution"]), set(OUTPUT_KINDS))
        self.assertFalse(task_stats["answer_shortcut_warning_fields"])
        self.assertEqual(report["evidence_acquisition"][
            "task_plan_keyed_source_contract_mismatches"], 0)

    def test_context_and_modality_annotations_are_value_faithful(self):
        from environment.task_construction.planning.task_plan import make_spec
        from environment.task_construction.auditing.quality import compile_and_validate
        from environment.task_construction.authoring.question import reference_question
        from environment.task_construction.auditing.quality_metrics import (
            audit_scene_grounding,
        )
        for ordinal in range(8):
            spec = make_spec(
                fixture(), seed=19, ordinal=ordinal, difficulty="medium",
            )
            scene = compile_and_validate(spec, reference_question(spec))
            audit = audit_scene_grounding(scene)
            self.assertEqual(audit["value_mismatches"], 0, audit)
            self.assertEqual(audit["missing_semantic_annotations"], 0, audit)
            self.assertGreater(audit["observations_with_context"], 0)
            self.assertGreater(audit["media_observations"], 0)
            self.assertFalse(
                "documented relationship sequence" in scene["question"]
            )

    def test_source_first_media_dispatch_and_target_bound_synthesis(self):
        from environment.task_construction.planning.task_plan import make_spec
        from environment.task_construction.execution.task_plan_runtime import compile_macro_solvers
        from environment.task_construction.auditing.quality import (
            compile_and_validate, validate_replay,
        )
        from environment.task_construction.authoring.question import reference_question
        observed_media_first = 0
        verification = 0
        for ordinal in range(40):
            spec = make_spec(
                fixture(), seed=17, ordinal=ordinal, difficulty="medium",
            )
            plan = spec["macro_plan"]
            if plan["mode"] == "verify":
                verification += 1
            by_id = {task["macro_id"]: task
                     for task in plan["macro_tasks"]}
            media = [task for task in plan["macro_tasks"]
                     if task["operation"] == "fetch_typed_evidence"
                     and task["source_scope"][0] in {"metric_a", "metric_b"}]
            if media:
                observed_media_first += 1
                self.assertTrue(all(not t["depends_on"] for t in media))
                terminal = by_id[plan["terminal_macro_id"]]
                self.assertIn(
                    next(t["macro_id"] for t in plan["macro_tasks"]
                         if t["operation"] == "follow_yago"
                         and t["output_schema"].get("entity_final")),
                    terminal["depends_on"],
                )
                nodes = compile_macro_solvers(spec)["nodes"]
                self.assertTrue(any(n["op"] == "join" and
                    n.get("left_on") == "entity_final"
                    for n in nodes))
                scene = compile_and_validate(spec, reference_question(spec))
                self.assertEqual(validate_replay(scene)["status"], "valid")
        self.assertGreater(observed_media_first, 0)
        self.assertGreater(verification, 0)

    def test_partial_order_freedom_is_not_graph_signature_count(self):
        from environment.task_construction.auditing.quality_metrics import (
            audit_decision_opportunities,
        )
        # A and B are genuinely independent, C needs both.
        plan = {"macro_tasks": [
            {"macro_id": "A", "operation": "test", "depends_on": [],
             "source_scope": []},
            {"macro_id": "B", "operation": "test", "depends_on": [],
             "source_scope": []},
            {"macro_id": "C", "operation": "test", "depends_on": ["A", "B"],
             "source_scope": []},
        ]}
        sample = {"macro_plan": plan, "sources": []}
        stats = audit_decision_opportunities(sample)
        self.assertEqual(stats["legal_topological_orders"], 2)
        self.assertEqual(stats["incomparable_task_pairs"], 1)
        self.assertEqual(stats["incomparable_pair_share"], 0.3333)
        self.assertEqual(stats["source_independent_roots"], 2)
        self.assertFalse(stats["conditional_feedback_dispatch"])

    def test_media_evidence_has_executable_source_affordances(self):
        from environment.task_construction.planning.task_plan import make_spec
        from environment.task_construction.execution.task_plan_runtime import compile_macro_solvers
        from environment.task_construction.auditing.quality_metrics import (
            audit_decision_opportunities,
        )
        seen = set()
        for ordinal in range(36):
            spec = make_spec(
                fixture(), seed=17, ordinal=ordinal,
                difficulty="medium",
            )
            plan = spec["macro_plan"]
            seen.add(plan["mode"])
            catalog = {s["source_id"]: s for s in spec["sources"]}
            for sid, modality in (("metric_a", "image"),
                                  ("metric_b", "audio")):
                if sid not in plan["goal_spec"]["source_fields"]:
                    continue
                self.assertEqual(catalog[sid]["modality"], modality)
                self.assertEqual(catalog[sid]["access_mode"], "browse")
            if plan["goal_spec"]["source_fields"]:
                compiled = compile_macro_solvers(spec)
                media_scan = {
                    n["source_id"] for n in compiled["nodes"]
                    if n["op"] == "scan" and
                    n.get("source_id") in {"metric_a", "metric_b"}
                }
                self.assertEqual(media_scan, {
                    sid for sid in ("metric_a", "metric_b")
                    if sid in plan["goal_spec"]["source_fields"]
                })
            report = audit_decision_opportunities(spec)
            self.assertGreaterEqual(report["max_parallel_width"], 1)
            self.assertGreaterEqual(report["keyed_handoffs"], 1)
        self.assertIn("trace", seen)
        self.assertIn("event", seen)

    def test_critic_receives_final_goal_and_exact_fields(self):
        from environment.task_construction.planning.task_plan import make_spec
        from environment.task_construction.authoring.question import naturalize_one

        class Author:
            def __init__(self, question):
                self.question = question
            def complete_json(self, system, request):
                return {"question": self.question}

        class Critic:
            def __init__(self):
                self.contract = None
            def complete_json(self, system, request):
                self.contract = json.loads(request)["frozen_contract"]
                return {
                    "verdict": "pass",
                    "all_constraints_preserved": True,
                    "no_unlicensed_facts": True,
                    "same_answer_scope": True, "natural": True,
                }

        ordinal = next(i for i in range(100)
                       if sample_output(17, i)["kind"] == "structured_multi_field")
        spec = make_spec(fixture(), seed=17, ordinal=ordinal, difficulty="medium")
        request = (
            "Using the supplied reference card concerning a record in the "
            + spec["scenario"]["topic"] + ", "
            + goal_question(spec["macro_plan"])
        )
        critic = Critic()
        _, result = naturalize_one(
            spec, author=Author(request), critic=critic,
            max_revisions=0,
        )
        self.assertEqual(result["status"], "accepted", result)
        self.assertEqual(
            critic.contract["final_output_spec"],
            spec["macro_plan"]["goal_spec"]["output_spec"],
        )
        self.assertEqual(
            critic.contract["semantic_goal_question"],
            goal_question(spec["macro_plan"]),
        )
        self.assertTrue(critic.contract["goal_operations"])


if __name__ == "__main__":
    unittest.main()
