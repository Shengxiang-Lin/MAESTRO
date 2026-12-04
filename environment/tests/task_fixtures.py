"""Current-only Question Scene fixtures shared by downstream pipeline tests.

No retired approval/macro-first/typed-knowledge constructors are imported.
"""
from __future__ import annotations
from copy import deepcopy
import json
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
def _canonical_case(i, difficulty, relation_profile):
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
            reports = canonical_reviewed_rows(scene)
            episode, turns, audit, status = build_canonical_episode(
                scene, reports, max_attempts=16)
        except ValueError as exc:
            causes[str(exc).split(":")[0]] += 1
            continue
        if status["status"] == "accepted" and episode is not None and len(turns) >= 3:
            return scene, reports, episode, turns, audit, status
        causes[status.get("cause", "short_episode")] += 1
    raise AssertionError(f"No accepted canonical fixture for {i}: {dict(causes)}")


def canonical_case(i=0, difficulty="hard", *, relation_profile="mixed_access"):
    """Independent copy of one fully accepted production replay and its audits.

    Only deterministic, default-configuration fixtures are cached. Tests of
    builders, callbacks, custom configurations or failures execute them directly.
    """
    return deepcopy(_canonical_case(i, difficulty, relation_profile))


def canonical_fixture(i, difficulty="hard", *, relation_profile="mixed_access"):
    """Use difficulty=None for the current production macro-budget planner."""
    return deepcopy(_canonical_case(i, difficulty, relation_profile)[0])


def canonical_sample(i=0, difficulty="hard"):
    """Accepted current canonical bank for runner/export integration tests."""
    return deepcopy(_canonical_case(i, difficulty, "mixed_access")[:3])


def question_graph():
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


def _mock_o1_draft(contract):
    """A complete, schema-independent human answer for typed task-plan tests."""
    rows = contract["exact_oracle_answer"]
    details = "; ".join(
        ", ".join(str(value) for value in row.values())
        for row in rows
    ) or "no matching observations"
    return {
        "answer": (
            f"The assigned investigation returned {len(rows)} records: "
            f"{details}. Further qualification has not been assessed."
        ),
        "summary": (
            "Reviewed the supplied evidence and established "
            f"{len(rows)} returned records for this delegated task. "
            "Later qualification remains unchecked."
        ),
        "trace_summary": (
            "- Reviewed the supplied source annotations to identify "
            "the evidence relevant to the delegated task.\n"
            "- Compared the documented observations using only "
            "the local task's established checks.\n"
            "- Returned the matching records for subsequent review "
            "without claiming unperformed eligibility checks."
        ),
    }


class ReportAuthor:
    """Current Task-Plan mock: Author owns only public answer and narrative."""
    def __init__(self, *, fail_signature=None, forged_tool=False):
        self.calls = []
        self.fail_signature = fail_signature
        self.forged_tool = forged_tool

    def complete_json(self, system_prompt, user_prompt):
        contract = json.loads(user_prompt)["frozen_task_and_evidence"]
        self.calls.append(contract)
        signature = json.dumps(contract["exact_oracle_answer"], sort_keys=True)
        if self.fail_signature == signature:
            return {"answer": "", "summary": "", "trace_summary": ""}
        result = _mock_o1_draft(contract)
        if self.forged_tool:
            result["trace_summary"] += " Used GoogleSearchAction."
        return result


class ReportCritic:
    def __init__(self, *, reject_first=False):
        self.calls = []
        self.reject_first = reject_first

    def complete_json(self, system_prompt, user_prompt):
        payload = json.loads(user_prompt)
        self.calls.append(payload)
        passed = not (self.reject_first and len(self.calls) == 1)
        return {
            "verdict": "pass" if passed else "fail",
            "grounded": passed,
            "answer_scope_preserved": True,
            "evidence_scope_respected": True,
            "natural": True,
            "reason": "Supported by frozen evidence." if passed
                      else "Explain source comparison more precisely.",
            "repair_hint": "Mention the actual matching workproduct.",
        }
