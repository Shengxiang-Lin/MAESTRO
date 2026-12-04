"""Retired Canonical construction helpers still used by old authoring fixtures.

No shared decision, recovery or reward replay policy uses these helpers.
They are temporary until the remaining Canonical fixtures use the current entrypoint.
"""
from __future__ import annotations

import re


def legacy_local_terminal(graph: dict) -> bool:
    terminal = next(row for row in graph["tasks"] if row["task_id"] ==
                    graph["terminal_task_id"])
    operations = [step["op"] for step in terminal["operator_chain"]]
    return (
        not terminal["source_ids"]
        and bool(set(operations) & {"derive_comparison", "derive_percentage"})
        and set(operations).issubset({
            "join", "project", "unique",
            "derive_comparison", "derive_percentage",
        })
    )


def legacy_local_answer_supported(scene: dict, delivered: dict,
                             tasks: dict) -> bool:
    """Use *delivered* trusted parent facts, not a private future result."""
    if not legacy_local_terminal(scene["macro_graph"]):
        return False
    terminal_id = scene["macro_graph"]["terminal_task_id"]
    terminal = tasks[terminal_id]
    parents = list(terminal["depends_on"])
    if len(parents) != 2 or not all(p in delivered for p in parents):
        return False
    plan = scene["problem_spec"].get("macro_plan", {})
    kind = plan.get("goal_resolution", {}).get("kind")
    if kind not in ("comparison", "calculation"):
        return False
    values = {}
    for parent in parents:
        row = delivered[parent]
        if len(row["answer"]) != 1:
            return False
        # A value in a private typed Oracle row is NOT sufficient to
        # justify a Main-local calculation: the Sub-Agent must actually
        # have communicated that value in the preceding visible message.
        visible_text = (
            row["finish_result"]["result"] + " " +
            row["finish_result"]["summary"]
        )
        for value in row["answer"][0].values():
            if type(value) is int and not re.search(
                r"(?<!\d)" + re.escape(str(value)) + r"(?!\d)",
                visible_text,
            ):
                return False
        values.update(row["answer"][0])
    first, second = (
        ("metric_a", "metric_b") if kind == "comparison"
        else ("completed_count", "total_count")
    )
    if first not in values or second not in values:
        return False
    from environment.task_construction.planning.goal_resolution import goal_values
    actual = goal_values(kind, values[first], values[second])
    field = plan["goal"]["answer_field"]
    return scene["gold_answer"] == [{field: actual}]


def legacy_visible_answer_supported(scene: dict, delivered: dict,
                             tasks: dict) -> bool:
    """Allow only answer-preserving terminal transforms over visible results.

    In archived Easy plans, an initial Sub-Agent may already identify all
    active Entry labels or the unique top-ranked Entry; a separate
    take/project/unique delegation adds no evidence. Do not generalize this
    to new-source, join, arithmetic, or otherwise nontrivial terminals.
    The comparison uses the *public finish result*, not a private Oracle
    value in the Sub-Agent's structured answer. Gold is only a verifier.
    """
    graph = scene["macro_graph"]
    terminal_id = graph["terminal_task_id"]
    if terminal_id in delivered:
        return False
    terminal = tasks[terminal_id]
    if terminal["source_ids"] or len(terminal["depends_on"]) != 1:
        return False
    operators = [step["op"] for step in terminal["operator_chain"]]
    if not operators or not set(operators).issubset(
        {"take", "project", "unique"}
    ):
        return False
    upstream = terminal["depends_on"][0]
    if upstream not in delivered:
        return False
    answer = scene["gold_answer"]
    if not answer or any(
        set(row) != {"entry_label"} or
        not isinstance(row["entry_label"], str) or
        not re.fullmatch(r"Entry-\d+", row["entry_label"])
        for row in answer
    ):
        return False
    public_result = delivered[upstream]["finish_result"]["result"]
    observed = set(re.findall(r"\bEntry-\d+\b", public_result))
    expected = {row["entry_label"] for row in answer}
    return bool(observed) and observed == expected


def legacy_completion_reasoning(delivered: dict, *,
                                   shortcut: bool,
                                   main_compute: bool) -> str:
    """Phrase completion only from delivered Sub-Agent public feedback."""
    if not delivered:
        raise ValueError("completion_requires_visible_feedback")
    recent = list(delivered.values())[-2:] if main_compute else [
        list(delivered.values())[-1]
    ]
    excerpts = []
    for report in recent:
        finish = report["finish_result"]
        statement = finish["result"].strip().replace("\n", " ")
        # This is a quoted, already-visible Sub-Agent response, not the
        # private target answer or an imagined tool result.
        if statement:
            excerpts.append(statement[:360].rstrip())
    if not excerpts:
        raise ValueError("completion_lacks_public_evidence")
    cited = " ".join('The returned finding states: "' + part + '".'
                     for part in excerpts)
    if shortcut:
        conclusion = (
            "These observations already identify every requested entry. "
            "A further extraction or deduplication delegation would not "
            "add evidence, so I can finish using the reported result."
        )
    elif main_compute:
        conclusion = (
            "The required numerical inputs are now available in the "
            "earlier feedback. Their verified comparison or calculation "
            "determines the requested answer without another lookup."
        )
    else:
        conclusion = (
            "The completed investigation has supplied the requested "
            "finding with its supporting evidence. No additional "
            "Sub-Agent delegation is needed to answer."
        )
    return cited + " " + conclusion
