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
from environment.trajectory_synthesis.main.action_assignment import _assignment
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
            if candidate["macro_plan"].get("reference_acquisition"):
                spec = candidate
                break
        self.assertIsNotNone(spec)
        ref = spec["macro_plan"]["reference_acquisition"]
        cue = spec["macro_plan"]["clues"][ref["clue_source_id"]]["value"]
        scene = compile_and_validate(spec, reference_question(spec))
        program, world = scene["gold_program"], scene["world"]["sources"]
        nodes = program["nodes"]
        self.assertTrue(any(n["op"] == "join" and n.get("left_on") == "cue" for n in nodes))
        self.assertFalse(any(n["op"] == "filter_eq" and n.get("field") == "cue"
                             and n.get("value") == cue for n in nodes))
        prompt = o1_prompt_from_history(scene, "No subtasks completed yet.",
                                        attempt=1, max_attempts=16, sub_model="fixture")
        self.assertIn("Path: workspace://reference_media", prompt)
        self.assertNotIn("'" + cue + "'", prompt)
        self.assertIn("UNANALYZED", prompt)
        tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
        producer = tasks["work_" + ref["macro_id"]]
        consumer = next(t for t in tasks.values() if ref["clue_source_id"] in t["source_ids"])
        self.assertIn(producer["task_id"], consumer["depends_on"])
        self.assertIn({"image":"ImageAnalysisAction","audio":"ParseAudioAction",
                       "video":"VideoAnalysisAction"}[ref["modality"]], producer["required_tools"])
        instruction = _assignment(producer, source_catalog(scene), {}, compile_contract=True)["target_instruction"]
        self.assertNotIn("'" + cue + "'", instruction)
        changed = copy.deepcopy(world)
        changed[ref["source_id"]]["observations"][0]["values"]["cue"] = "__unmatched_reference__"
        self.assertNotEqual(answer_values(evaluate_program(program, sources=changed)), scene["gold_answer"])
        self.assertEqual(answer_values(evaluate_program(program, sources=world)), scene["gold_answer"])


if __name__ == "__main__":
    unittest.main()
