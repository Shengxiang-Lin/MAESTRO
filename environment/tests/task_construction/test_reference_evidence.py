"""Executable initial evidence acquisition and O1 visibility regression."""
import copy
import unittest

from environment.task_construction.grounding.yago import Edge, KnowledgeGraph
from environment.task_construction.planning.knowledge_index import YagoKnowledgeIndex
from environment.task_construction.planning.task_plan import make_spec
from environment.task_construction.authoring.question import reference_question
from environment.task_construction.auditing.quality import compile_and_validate
from environment.task_construction.execution.program_ir import evaluate_program, answer_values
from environment.trajectory_synthesis.main.prompt_renderer import o1_prompt_from_history
from environment.trajectory_synthesis.main.action.assignment import _assignment
from environment.trajectory_synthesis.main.prompt_renderer import source_catalog


class ReferenceEvidenceTests(unittest.TestCase):
    def test_hidden_media_cue_becomes_necessary_typed_parent(self):
        p = "http://schema.org/"
        graph = KnowledgeGraph(edges=[
            Edge("https://example.org/person", p+"birthPlace", "https://example.org/town"),
            Edge("https://example.org/town", p+"containedInPlace", "https://example.org/region"),
            Edge("https://example.org/region", p+"containedInPlace", "https://example.org/country"),
        ], input_file="reference-fixture.ttl", scanned=3)
        index = YagoKnowledgeIndex(graph)
        spec = None
        for ordinal in range(40):
            candidate = make_spec(graph, seed=17, ordinal=ordinal, index=index,
                                  reference_media_probability=1.0,
                                  relation_profile="mixed_access")
            if len(candidate["macro_plan"].get("reference_acquisitions", [])) == 1:
                spec = candidate
                break
        self.assertIsNotNone(spec)
        ref = spec["macro_plan"]["reference_acquisitions"][0]
        cue = spec["macro_plan"]["clues"][ref["clue_source_id"]]["value"]
        field = ref["match_field"]
        other = ({"item_tag", "collection_tag"} - {field}).pop()
        scene = compile_and_validate(spec, reference_question(spec))
        program, world = scene["gold_program"], scene["world"]["sources"]
        nodes = program["nodes"]
        self.assertTrue(any(n["op"] == "join" and n.get("left_on") == "cue" for n in nodes))
        self.assertFalse(any(n["op"] == "filter_eq" and n.get("field") == "cue"
                             and n.get("value") == cue for n in nodes))
        prompt = o1_prompt_from_history(scene, "No subtasks completed yet.",
                                        attempt=1, max_attempts=16, sub_model="fixture")
        self.assertIn("Path: workspace://" + ref["source_id"], prompt)
        self.assertNotIn("'" + cue + "'", prompt)
        self.assertIn("UNANALYZED", prompt)
        tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
        producer = tasks["work_" + ref["macro_id"]]
        consumer = next(t for t in tasks.values() if ref["clue_source_id"] in t["source_ids"])
        self.assertIn(producer["task_id"], consumer["depends_on"])
        self.assertIn({"image":"ImageAnalysisAction","audio":"ParseAudioAction",
                       "video":"VideoAnalysisAction"}[ref["modality"]], producer["required_tools"])
        instruction = _assignment(producer, source_catalog(scene), {})["target_instruction"]
        self.assertNotIn("'" + cue + "'", instruction)
        changed = copy.deepcopy(world)
        changed[ref["source_id"]]["observations"][0]["values"][field] = "__unmatched_reference__"
        self.assertNotEqual(answer_values(evaluate_program(program, sources=changed)), scene["gold_answer"])
        self.assertEqual(answer_values(evaluate_program(program, sources=world)), scene["gold_answer"])
        # The SAME acquired source record also supplies ordinary relational
        # context; no separate media-only intervention representation.
        from environment.trajectory_synthesis.subagent.catalog_context import (
            selected_public_context, render_catalog, parse_catalog,
        )
        from environment.task_construction.execution.field_contract import macro_field_contract
        from environment.evidence_intervention.inspection.contextual_issues import contextual_issues
        from environment.evidence_intervention.runtime.contextual_mutations import _typed_mutations
        execution = evaluate_program(program, sources=world)
        tid = producer["task_id"]
        records = selected_public_context(scene, execution)[tid]
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["subject_field"], "tag_group_id")
        self.assertEqual(record["subject"], world[ref["source_id"]]["observations"][0]["values"]["tag_group_id"])
        matching_group = [obs for obs in world[ref["clue_source_id"]]["observations"]
                          if obs["values"]["tag_group_id"] == record["subject"]]
        self.assertGreater(len(matching_group), 1)
        self.assertTrue(all(obs["values"][field] == cue for obs in matching_group))
        # The other tag cannot distinguish candidate groups.
        self.assertEqual(len({obs["values"][other] for obs in
                              world[ref["clue_source_id"]]["observations"]}), 1)
        observation = world[ref["source_id"]]["observations"][0]
        self.assertIn(record["source_fact_ref"], observation["fact_refs"])
        self.assertGreaterEqual(len(record["values"]), 3)
        contract = macro_field_contract(scene, tid)
        self.assertIn(field, contract["sources"][ref["source_id"]]["decision_required_fields"])
        self.assertIn(other, contract["sources"][ref["source_id"]]["optional_fields"])
        self.assertEqual(set(record["values"]) & {"item_tag", "collection_tag"}, {"item_tag", "collection_tag"})
        self.assertEqual(record["values"][field], cue)
        self.assertIn(field.replace("_", " "), scene["question"])
        changed_optional = copy.deepcopy(world)
        changed_optional[ref["source_id"]]["observations"][0]["values"][other] = "__other_observation__"
        self.assertEqual(answer_values(evaluate_program(program, sources=changed_optional)), scene["gold_answer"])
        from environment.task_construction.execution.field_contract import contextual_field_role
        self.assertEqual(contextual_field_role(scene, tasks, tid, record, [field]), "required")
        self.assertEqual(contextual_field_role(scene, tasks, tid, record, [other]), "optional")
        self.assertNotIn("tag_group_id", contract["handoff_required_fields"])
        parsed = parse_catalog(render_catalog(records))
        self.assertEqual(parsed["records"], records)
        variants = _typed_mutations(parsed)
        self.assertTrue({"I1", "I2", "I3"} <= {v["scenario"] for v in variants})
        self.assertTrue({field, other} <= {v["path"][-1] for v in variants if v["scenario"] == "I2"})
        reports = {tid: {"finish_result": {"status": "done", "result": "",
                                               "summary": render_catalog(records)}}}
        self.assertEqual(contextual_issues(reports, tasks, tid), [])
        for variant in variants:
            mutated = copy.deepcopy(parsed)
            parent = mutated
            for key in variant["path"][:-1]:
                parent = parent[key]
            parent[variant["path"][-1]] = variant["replacement"]
            report = copy.deepcopy(reports)
            report[tid]["finish_result"]["summary"] = render_catalog(
                mutated["records"], mutated["notes"])
            findings = contextual_issues(report, tasks, tid)
            self.assertTrue(any(f["issue_type"] == variant["scenario"] for f in findings))
        # Actual parent/child acquisitions publish the same group subject,
        # distinct source refs and the three ordinary cross-report relations.
        child_tid = consumer["task_id"]
        child_records = selected_public_context(scene, execution)[child_tid]
        linked = [c for c in child_records if c["subject_field"] == "tag_group_id"
                  and c["subject"] == record["subject"]
                  and any(rel["parent_fact_ref"] == record["source_fact_ref"]
                          for rel in c["reference_relations"])]
        self.assertTrue(linked)
        self.assertTrue(all(c["source_fact_ref"] != record["source_fact_ref"] for c in linked))
        child_parsed = parse_catalog(render_catalog(child_records))
        child_variants = [v for v in _typed_mutations(child_parsed)
                          if v["scenario"].startswith("II")]
        self.assertEqual({v["scenario"] for v in child_variants}, {"II1", "II2", "II3"})
        reports[child_tid] = {"finish_result": {"status": "done", "result": "",
                                               "summary": render_catalog(child_records)}}
        self.assertEqual(contextual_issues(reports, tasks, child_tid), [])
        from environment.task_construction.execution.field_contract import contextual_issue_role
        roles = {}
        for variant in child_variants:
            mutated = copy.deepcopy(child_parsed)
            parent = mutated
            for key in variant["path"][:-1]:
                parent = parent[key]
            parent[variant["path"][-1]] = variant["replacement"]
            changed_reports = copy.deepcopy(reports)
            changed_reports[child_tid]["finish_result"]["summary"] = render_catalog(
                mutated["records"], mutated["notes"])
            findings = contextual_issues(changed_reports, tasks, child_tid)
            if len(findings) == 1 and findings[0].get("parent_fact_ref") == record["source_fact_ref"]:
                finding = findings[0]
                self.assertEqual(finding["issue_type"], variant["scenario"])
                roles.setdefault(finding["field"], set()).add(
                    contextual_issue_role(scene, tasks, changed_reports, finding))
        self.assertEqual(roles.get(field), {"required"})
        self.assertEqual(roles.get(other), {"optional"})
        # Source-scoped context does not create an extra executable source,
        # nor does it alter the goal if the context is omitted.
        from environment.task_construction.execution.contextual_evidence import strip_context
        self.assertEqual(answer_values(evaluate_program(program, sources=strip_context(world))),
                         scene["gold_answer"])

    def test_identification_criterion_varies_without_changing_evidence_schema(self):
        from environment.task_construction.planning.reference_evidence import (
            choose_references, source_schema, tag_values, add_reference_dependencies,
        )
        plan = {"macro_task_range": (5, 12),
                "clues": {"catalog": {"value": "helix", "alternative": "prism"}},
                "macro_tasks": [{"macro_id": "M1", "operation": "match_clues",
                                 "source_scope": ["catalog"], "depends_on": [],
                                 "input_contract": {}, "output_schema": {"case_id": "str"}}]}
        sources = [{"source_id": "catalog", "modality": "image"}]
        roles = set()
        for ordinal in range(32):
            reference = choose_references(plan, sources, seed=17, ordinal=ordinal)[0]
            field = reference["match_field"]
            roles.add(field)
            vals = tag_values(reference, plan["clues"]["catalog"])
            self.assertEqual(set(vals) | {"tag_group_id"}, set(source_schema()))
            self.assertEqual(vals[field], "helix")
            tasks = add_reference_dependencies(plan, [reference])
            self.assertEqual(tasks[0]["output_schema"], {field: "str"})
            self.assertEqual(tasks[1]["input_contract"][reference["macro_id"]], {field: "str"})
        self.assertEqual(roles, {"item_tag", "collection_tag"})

    def test_public_identification_criteria_allow_bound_coordination(self):
        from environment.task_construction.authoring.question import (
            _reference_identification_contract, _missing_reference_criteria,
        )
        contract = _reference_identification_contract({"reference_acquisitions": [
            {"modality": "audio", "match_field": "collection_tag", "source_id": "PRIVATE_SOURCE_123"},
            {"modality": "image", "match_field": "collection_tag"},
            {"modality": "video", "match_field": "item_tag"},
        ]})
        self.assertNotIn("PRIVATE_SOURCE_123", str(contract))
        for phrase in (
            "audio collection tag and image collection tag and video item tag",
            "audio and image collection tags plus video item tag",
            "collection tags from the supplied audio and image resources and the video item tag",
            "audio, image collection tags and the video item tag",
        ):
            self.assertEqual(_missing_reference_criteria(phrase, contract), [], phrase)
        for phrase in (
            "audio and image and video collection tags",
            "audio item tag and image collection tag and video collection tag",
            "audio and image descriptions with collection tags; video item tag",
            "audio, image, and video identification tags",
            "collection tags from audio and video item tag",
        ):
            self.assertTrue(_missing_reference_criteria(phrase, contract), phrase)
        self.assertEqual(
            _missing_reference_criteria("audio and image collection tags", contract),
            [{"modality": "video", "field": "item tag"}],
        )

    def test_author_and_critic_share_public_reference_contract(self):
        import json
        from environment.task_construction.authoring.question import (
            naturalize_one, guard_question,
        )
        from environment.task_construction.planning.goal_plan import goal_question
        from environment.tests.task_fixtures import question_graph as fixture
        graph = fixture()
        index = YagoKnowledgeIndex(graph)
        for ordinal in range(100):
            spec = make_spec(graph, seed=17, ordinal=ordinal, index=index,
                             reference_media_probability=1.0)
            refs = spec["macro_plan"].get("reference_acquisitions", [])
            if len(refs) >= 2:
                break
        else:
            self.fail("No multi-reference fixture")
        criteria = " and ".join(r["modality"] + " " + r["match_field"].replace("_", " ")
                                for r in refs)
        topic = spec["scenario"]["topic"]
        goal = goal_question(spec["macro_plan"])
        good = f"Using the supplied reference notes and {criteria} to identify the record in the {topic}, " + goal
        bad = f"Using the supplied reference notes to identify the record in the {topic}, " + goal
        self.assertIn("task_plan_reference_identification_criterion_missing", guard_question(bad, spec))
        self.assertEqual(guard_question(good, spec), [])
        authors, critics = [], []

        class Author:
            def complete_json(self, system, request):
                authors.append(json.loads(request)["contract"])
                return {"question": bad if len(authors) == 1 else good}

        class Critic:
            def complete_json(self, system, request):
                critics.append(json.loads(request)["frozen_contract"])
                return {"verdict": "pass", "all_constraints_preserved": True,
                        "no_unlicensed_facts": True, "same_answer_scope": True,
                        "natural": True}

        _, result = naturalize_one(spec, author=Author(), critic=Critic(), max_revisions=1)
        self.assertEqual(result["status"], "accepted", result)
        self.assertEqual(len(critics), 1)
        self.assertEqual(authors[0]["reference_identification"], critics[0]["reference_identification"])
        self.assertEqual(authors[1]["missing_reference_criteria"],
                         authors[0]["reference_identification"]["required_criteria"])

    def test_multiple_reference_roots_bind_only_their_own_candidate_queries(self):
        from environment.tests.task_fixtures import question_graph as fixture
        graph = fixture()
        index = YagoKnowledgeIndex(graph)
        for ordinal in range(100):
            spec = make_spec(graph, seed=17, ordinal=ordinal, index=index,
                             reference_media_probability=1.0)
            refs = spec["macro_plan"].get("reference_acquisitions", [])
            if len(refs) < 2:
                continue
            scene = compile_and_validate(spec, reference_question(spec))
            tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
            world, program = scene["world"]["sources"], scene["gold_program"]
            self.assertEqual(len({r["modality"] for r in refs}), len(refs))
            self.assertLessEqual(len(tasks), spec["macro_plan"]["macro_task_range"][1])
            prompt = o1_prompt_from_history(scene, "No subtasks completed yet.",
                                           attempt=1, max_attempts=16, sub_model="fixture")
            for ref in refs:
                tid = "work_" + ref["macro_id"]
                self.assertFalse(tasks[tid]["depends_on"])
                self.assertIn(tid, scene["macro_graph"]["reference_waves"][0])
                self.assertIn("Path: workspace://" + ref["source_id"], prompt)
                self.assertIn(ref["modality"] + " " + ref["match_field"].replace("_", " "), scene["question"])
                consumers = [t for t in tasks.values() if tid in t["depends_on"]]
                self.assertEqual(len(consumers), 1)
                self.assertIn(ref["clue_source_id"], consumers[0]["source_ids"])
                changed = copy.deepcopy(world)
                changed[ref["source_id"]]["observations"][0]["values"][ref["match_field"]] = "__unmatched_reference__"
                self.assertNotEqual(answer_values(evaluate_program(program, sources=changed)), scene["gold_answer"])
            self.assertEqual(answer_values(evaluate_program(program, sources=world)), scene["gold_answer"])
            return
        self.fail("No multiple-resource scene within the configured macro budget")


if __name__ == "__main__":
    unittest.main()
