"""Current-only Question Scene fixtures shared by downstream pipeline tests.

No retired approval/macro-first/typed-knowledge constructors are imported.
"""
from __future__ import annotations
from copy import deepcopy
from functools import lru_cache

@lru_cache(maxsize=128)
def _scene(i: int, difficulty: str | None, relation_profile: str = "mixed_access"):
    from environment.task_construction.grounding.yago import Edge, KnowledgeGraph
    from environment.task_construction.planning.knowledge_index import YagoKnowledgeIndex
    from environment.task_construction.planning.task_plan import make_spec
    from environment.task_construction.authoring.question import reference_question
    from environment.task_construction.auditing.quality import compile_and_validate
    p = "http://schema.org/"
    graph = KnowledgeGraph(edges=[
        Edge("https://example.org/person", p+"birthPlace", "https://example.org/town"),
        Edge("https://example.org/town", p+"containedInPlace", "https://example.org/region"),
        Edge("https://example.org/region", p+"containedInPlace", "https://example.org/country"),
    ], input_file="question-fixture.ttl", scanned=3)
    index = YagoKnowledgeIndex(graph)
    # A tiny three-edge fixture can have a coincidental reference-word/clue
    # collision for a handful of ordinals. Select the first fully guarded,
    # deterministic Task Plan rather than weakening the actual leakage guard.
    for attempt in range(32):
        ordinal = i + 1000 * attempt
        spec = make_spec(
            graph, seed=17, ordinal=ordinal, difficulty=difficulty,
            min_hops=2, max_hops=3, index=index, relation_profile=relation_profile,
        )
        try:
            return compile_and_validate(spec, reference_question(spec))
        except ValueError as exc:
            if "task_plan_answer_clues_leaked_into_question" not in str(exc):
                raise
    raise RuntimeError("unable_to_construct_valid_test_task_plan")

def current_scene(i: int = 0, difficulty: str = "hard", *, relation_profile: str = "mixed_access") -> dict:
    if difficulty not in {"medium", "hard"}:
        difficulty = "medium"
    return deepcopy(_scene(i, difficulty, relation_profile))


def canonical_reviewed_rows(scene):
    """Current cited, code-owned public handoffs (no historical prose adapter)."""
    from environment.trajectory_synthesis.subagent.realize import realize_scene
    from environment.trajectory_synthesis.subagent.report.rendering import code_owned_result
    rows = deepcopy(realize_scene(scene)["macro_tasks"])
    for row in rows:
        row["report_authoring"] = {"status": "accepted"}
        row["finish_result"] = {
            "status": "done",
            "result": code_owned_result(row),
            "summary": "Completed the assigned source-scoped evidence work.",
        }
    return rows


@lru_cache(maxsize=32)
def _canonical_fixture(i, difficulty, relation_profile):
    # Some generated reference waves are rightly rejected by the public
    # policy. Infrastructure tests require a positive fixture; choose one
    # deterministically without bypassing that policy or editing its evidence.
    from collections import Counter
    from environment.trajectory_synthesis.main.trajectory_builder import build_canonical_episode
    causes = Counter()
    for offset in range(32):
        try:
            if difficulty is None:
                # The production planner supplies relational delivery, compact
                # claims and diverse acquisition, unlike graded replay fixtures.
                scene = deepcopy(_scene(i + 1000 * offset, None, relation_profile))
            else:
                scene = current_scene(i + 1000 * offset, difficulty,
                                      relation_profile=relation_profile)
            episode, turns, _, status = build_canonical_episode(
                scene, canonical_reviewed_rows(scene), max_attempts=16)
        except ValueError as exc:
            causes[str(exc).split(":")[0]] += 1
            continue
        if status["status"] == "accepted" and episode is not None and len(turns) >= 3:
            return scene
        causes[status.get("cause", "short_episode")] += 1
    raise AssertionError(f"No accepted canonical fixture for {i}: {dict(causes)}")


def canonical_fixture(i, difficulty="hard", *, relation_profile="mixed_access"):
    """Use difficulty=None for the current production macro-budget planner."""
    return deepcopy(_canonical_fixture(i, difficulty, relation_profile))


def canonical_sample(i=0, difficulty="hard"):
    """Accepted current canonical bank for runner/export integration tests."""
    from environment.trajectory_synthesis.main.trajectory_builder import build_canonical_episode
    scene = canonical_fixture(i, difficulty)
    reports = canonical_reviewed_rows(scene)
    episode, _, _, status = build_canonical_episode(scene, reports, max_attempts=16)
    if status["status"] != "accepted":
        raise AssertionError(f"Canonical fixture drift: {status}")
    return scene, reports, episode
