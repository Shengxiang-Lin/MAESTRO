"""Source-free terminal replay for the current Goal Plan.

Only received Result rows supply values. The compiled goal contract supplies
operations, field bindings and source scopes. Frozen products and Gold can
veto an incomplete or incorrectly bound public proof; never fill it in.
Scheduling policy is deliberately separate from computational sufficiency.
"""
from __future__ import annotations

from collections import Counter
import re

from environment.task_construction.execution.program_ir import Relation, ProgramError, _apply
from environment.evidence_semantics import goal_rows

_SIMPLE = {"arithmetic", "compare_select", "verify"}


def replay_public_goal(scene, reports):
    """Public replay with a private negative-only admission check."""
    return _replay_public_goal(scene, reports, validate_frozen=True)


def _replay_public_goal(scene, reports, *, validate_frozen, policy=None, allow_ambiguous=False):
    """Public calculation; the witness path never reads frozen rows or Gold."""
    def reject(reason, **details):
        return {"status": reason, "completion_supported": False, **details}
    try:
        graph = scene["macro_graph"]
        tasks = {t["task_id"]:t for t in graph["tasks"]}
        tid = graph["terminal_task_id"]
        terminal = tasks[tid]
        if terminal["source_ids"]:
            return reject("requires_source")
        spec = scene["problem_spec"]["macro_plan"].get("goal_spec")
        if not spec:
            return reject("unsupported_goal_contract")
        chain = terminal["operator_chain"]
        from environment.evidence_semantics.policy import POLICY, PUBLIC_OPERATORS
        policy = policy or POLICY
        if len(chain) > policy.max_operators:
            return reject("operator_budget_exceeded")
        parents = terminal["depends_on"]
        external = terminal["external_inputs"]
        if (not chain or chain[-1]["op"] != "goal_format" or
                any(s["op"] not in PUBLIC_OPERATORS for s in chain) or
                not parents or len(parents) != len(set(parents)) or
                len(parents) != len(external) or len(set(external)) != len(external)):
            return reject("unsupported_terminal_chain")
        operations = {o["output"]:o for o in spec["operations"]}
        fmt = chain[-1]
        out_spec = spec["output_spec"]
        aliases = {o["output"]:o["source_field"] for o in spec["operations"] if o["op"] == "source_value"}
        aliases.update({o["output"]:"entity_final" for o in spec["operations"] if o["op"] == "lookup" and o.get("source") == "relation_chain"})
        if (fmt["output_kind"] != out_spec["kind"] or fmt["field_types"] != out_spec["fields"]
                or fmt["bindings"] != {k:aliases.get(v,v) for k,v in out_spec["bindings"].items()}):
            return reject("goal_format_contract_mismatch")
        kinds = []
        for step in chain:
            if step["op"] == "goal_compute":
                op = step["goal_operation"]
                if operations.get(step["output_field"]) != op:
                    return reject("goal_operation_contract_mismatch")
                # The current frozen compiler binds the first and second
                # source operands to their original roles, never sorted values.
                kind = op["op"]
                expected = (["coords_a","coords_b"] if kind == "geographic_distance"
                            else ["date_a","date_b"] if kind.startswith("temporal_")
                            else ["metric_a","metric_b"])
                if kind == "verify" and len(op["inputs"]) == 3:
                    expected = [op["inputs"][0], *expected]
                if step["input_fields"] != expected:
                    return reject("goal_operand_order_mismatch")
                kinds.append(kind)
        products, operands = {}, {}
        for i,(pid,node) in enumerate(zip(parents,external)):
            fields = tasks[pid]["outputs"]["typed_relation"]
            if tasks[pid]["program_node_id"] != node or terminal["input_schema"].get("input_"+str(i)) != fields:
                return reject("parent_binding_mismatch",parent=pid)
            rows = goal_rows.parse_goal_rows(reports.get(pid),fields, allow_ambiguous=allow_ambiguous)
            if rows is None:
                return reject("public_parent_parse_failed",parent=pid,fields=fields)
            if len(rows) > policy.max_input_rows:
                return reject("input_row_budget_exceeded", parent=pid)
            operands[pid] = rows
            products[node] = Relation(tuple(fields),tuple({"values":r,"support":(pid,)} for r in rows))
        for step in chain:
            inputs = [products[k] for k in step["inputs"]]
            if step["op"] == "goal_compute" and (len(inputs)!=1 or len(inputs[0].rows)!=1):
                return reject("ambiguous_goal_binding")
            if step["op"] == "group_count":
                vals = [r["values"] for r in inputs[0].rows]
                if not vals or any("observation_id" not in r for r in vals) or len({r["observation_id"] for r in vals}) != len(vals):
                    return reject("unproven_distinct_observation_count")
            if step["op"] == "join" and len(inputs[0].rows) * len(inputs[1].rows) > policy.max_intermediate_rows:
                return reject("join_work_budget_exceeded")
            products[step["id"]] = _apply(step,inputs)
            if len(products[step["id"]].rows) > policy.max_intermediate_rows:
                return reject("intermediate_row_budget_exceeded")
        result = products[terminal["program_node_id"]]
        if list(result.columns) != terminal["outputs"]["typed_relation"] or len(result.rows)!=1:
            return reject("ambiguous_goal_output")
        if set(result.rows[0]["support"]) != set(parents):
            return reject("incomplete_public_support")
        rows = [r["values"] for r in result.rows]
        # Private checks occur only AFTER public parsing and execution.
        # Full input-set equality deliberately rejects missing, reordered
        # value bindings, and wrong-but-answer-preserving operands.
        if validate_frozen:
            frozen = {r["task_id"]:[v["values"] for v in r["workproduct"]] for r in scene["task_feedback"]}
            for pid, actual in operands.items():
                if goal_rows._bag(actual) != goal_rows._bag(frozen[pid]):
                    return reject("public_parent_validation_failed",parent=pid)
            if goal_rows._bag(rows) != goal_rows._bag(scene["gold_answer"]):
                return reject("independent_answer_validation_failed")
        simple = bool(kinds) and set(kinds) <= _SIMPLE and not any(s["op"] in {"group_count","filter_gte","filter_eq"} for s in chain)
        return {"status":"satisfied","completion_supported":True,"terminal_task_id":tid,
                "supporting_task_ids":parents,"public_operands":operands,"expected":rows,
                "relation":"+".join(dict.fromkeys(kinds)) or "projection",
                "main_local_recommended":simple}
    except (ProgramError, KeyError, TypeError, ValueError, IndexError, ZeroDivisionError, OverflowError):
        return reject("invalid_or_unreplayable_goal_contract")



def comparison_conclusion_node(task):
    """Bound final verification output; never corrupt its input operands."""
    chain = task.get("operator_chain", [])
    if not chain or chain[-1].get("op") != "goal_format":
        return False
    fmt = chain[-1]
    if (fmt.get("output_kind") != "evidence_based_explanation"
            or fmt.get("field_types") != {"conclusion":"str","first_count":"int","second_count":"int"}
            or fmt.get("bindings") != {"conclusion":"conclusion","first_count":"metric_a","second_count":"metric_b"}):
        return False
    nodes = [s.get("goal_operation", {}) for s in chain if s["op"] == "goal_compute"]
    if (len(nodes) != 2 or nodes[0].get("op") != "compare_select"
            or nodes[0].get("direction") != "higher" or nodes[1].get("op") != "verify"
            or nodes[1].get("relation") != "higher_count"):
        return None
    verify = [s for s in chain if s.get("op") == "goal_compute"
              and s.get("goal_operation", {}).get("op") == "verify"]
    if (task.get("source_ids") or len(verify) != 1
            or chain[-2] != verify[0] or fmt.get("inputs") != [verify[0].get("id")]
            or verify[0].get("output_field") != "conclusion"):
        return None
    return verify[0]["id"]


def compare_verify_contract(scene, task, report):
    """Require the current comparison contract and its actual public request."""
    if not comparison_conclusion_node(task):
        return False
    question = str(scene.get("question", "")).casefold()
    instruction = str((report or {}).get("task_instruction", "")).casefold()
    for text in (question, instruction):
        if not all(re.search(r"\b" + key.replace("_", "[ _]") + r"\b", text)
                   for key in ("conclusion","first_count","second_count")):
            return False
        if not re.search(r"\bcompar(?:e|ing|ison)\b", text):
            return False
    # Never treat first/second as sorted lower/higher values.
    if re.search(r"\b(?:first|second)[ _]count\s*\(\s*(?:the\s+)?(?:lower|higher|smaller|larger)", instruction):
        return False
    return not task.get("source_ids")


def _comparison_answer(report, task):
    from environment.evidence_semantics.public_records import joint_result_rows
    fmt = task["operator_chain"][-1]
    rows = joint_result_rows(report, ["answer"],
                             {"bindings":fmt["bindings"],"types":fmt["field_types"]})
    if rows is None:
        raw = (report.get("finish_result") or {}).get("result")
        if not isinstance(raw, str):
            return None
        # Attested report form, with explicit first/second labels.
        m = re.fullmatch(r"The (?:(?:count|source) )?comparison conclude[sd]\s+['\"]?(first|second|equal)['\"]?"
                         r"\s+with (?:a first_count of (\d+) and a second_count of (\d+)|"
                         r"counts of (\d+) and (\d+)|a count of (\d+) versus (\d+))",
                         raw.strip().removesuffix("."), re.I)
        if m:
            first, second = (m[2],m[3]) if m[2] else (m[4],m[5]) if m[4] else (m[6],m[7])
            rows = [{"answer":{"conclusion":m[1].lower(),"first_count":int(first),"second_count":int(second)}}]
        else:
            m = re.fullmatch(r"The first source provides a count of (\d+), while the second source provides a count of (\d+); the conclusion is ['\"]?(first|second|equal)['\"]?",
                             raw.strip().removesuffix("."), re.I)
            if not m:
                return None
            rows = [{"answer":{"conclusion":m[3].lower(),"first_count":int(m[1]),"second_count":int(m[2])}}]
    if len(rows)!=1:
        return None
    value = rows[0]["answer"]
    if value["conclusion"] not in {"first","second","equal"}:
        return None
    return rows


def public_comparison_witness(scene, task_id, reports):
    """Detect a wrong comparison from earlier received operands, never Gold.

    Only a single wrong derived conclusion is supported. Changed source
    counts, unresolved binding, or an unparseable Result must not use this
    shortcut. The execution admission path separately validates all inputs.
    """
    # This witness applies only to current Goal Plans. Other evidence
    # inspectors also operate on graph fragments without a terminal task
    # definition; an unsupported contract is not an arithmetic anomaly.
    if not scene.get("problem_spec", {}).get("macro_plan", {}).get("goal_spec"):
        return None
    graph = scene.get("macro_graph", {})
    if task_id != graph.get("terminal_task_id"):
        return None
    matches = [t for t in graph.get("tasks", []) if t.get("task_id") == task_id]
    if len(matches) != 1:
        return None
    task = matches[0]
    report = reports.get(task_id) or {}
    if ((report.get("finish_result") or {}).get("status") != "done"
            or not compare_verify_contract(scene, task, report)):
        return None
    returned = _comparison_answer(report, task)
    if not returned:
        return None
    value = returned[0]["answer"]
    first, second = value["first_count"], value["second_count"]
    implied = "first" if first>second else "second" if second>first else "equal"
    if value["conclusion"] == implied:
        return None
    proof = _replay_public_goal(scene, reports, validate_frozen=False)
    if not proof.get("completion_supported") or not proof.get("main_local_recommended"):
        return None
    expected = proof["expected"][0]["answer"]
    if expected != {**value, "conclusion":implied}:
        return None
    return {"relation":"compare_select", "field":"answer", "issue_type":"I2",
            "expected":proof["expected"], "returned":returned,
            "operands":proof["public_operands"],
            "calculation_operands":[first,second], "changed_field":"conclusion",
            "parent_task_ids":proof["supporting_task_ids"],
            "evidence":("The returned conclusion is " + value["conclusion"]
                        + ", but the same report's first_count " + str(first)
                        + " and second_count " + str(second)
                        + " imply " + implied + " under the requested comparison."
                        + " The counts also agree with the earlier received source reports.")}


def replace_comparison_conclusion(text, old, new):
    """Replace only an explicitly labelled conclusion, never source ordinals."""
    pattern = (r"(\b(?:conclusion['\"]?\s*(?::|=|\bis\b|\bwas\b|\bas\b)"
               r"|conclude[sd])\s*['\"]?)(" + re.escape(old) + r")(?=['\"]?(?:\s|[,.;}]|$))")
    return re.sub(pattern, lambda m: m[1]+new, text, flags=re.I)


def comparison_delivery_surface(report, task, old_answer, new_answer):
    """Keep the reviewed surface and mutate the one verified output literal."""
    from copy import deepcopy
    if (not comparison_conclusion_node(task) or not isinstance(old_answer,dict)
            or not isinstance(new_answer,dict)
            or set(old_answer)!= {"conclusion","first_count","second_count"}
            or set(new_answer)!=set(old_answer)
            or any(new_answer[k]!=old_answer[k] for k in ("first_count","second_count"))
            or old_answer["conclusion"]==new_answer["conclusion"]
            or new_answer["conclusion"] not in {"first","second","equal"}):
        return None
    if _comparison_answer(report,task)!=[{"answer":old_answer}]:
        return None
    result=deepcopy(report)
    old,new=old_answer["conclusion"],new_answer["conclusion"]
    for key in ("result","summary"):
        if isinstance(result["finish_result"].get(key),str):
            result["finish_result"][key]=replace_comparison_conclusion(result["finish_result"][key],old,new)
    if isinstance(result.get("trace_summary"),str):
        result["trace_summary"]=replace_comparison_conclusion(result["trace_summary"],old,new)
    if _comparison_answer(result,task)!=[{"answer":new_answer}]:
        return None
    return result


def comparison_fault_surface_available(scene,task,reports):
    """Preflight one report-local calculation fault from the actual prefix."""
    report=reports.get(task["task_id"]) or {}
    if not compare_verify_contract(scene,task,report):
        return False
    proof=replay_public_goal(scene,reports)
    if not proof.get("completion_supported") or not proof.get("main_local_recommended"):
        return False
    old=proof["expected"][0]["answer"]
    new={**old,"conclusion":"first" if old["conclusion"]!="first" else "second"}
    altered=comparison_delivery_surface(report,task,old,new)
    return bool(altered and public_comparison_witness(scene,task["task_id"],{**reports,task["task_id"]:altered}))


def audit_public_goals(scenes, episodes):
    index = {ep["task_id"]:ep for ep in episodes}
    if len(index) != len(episodes):
        raise ValueError("duplicate_public_goal_episode")
    rows = []
    for scene in scenes:
        sid = scene["task_id"]
        ep = index.get(sid)
        graph = scene["macro_graph"]
        reports = {}
        if (ep is None or ep.get("question") != scene["question"]
                or not ep.get("trajectory") or ep["trajectory"][-1].get("action") != "complete"):
            rows.append({"scene_id":sid,"status":"episode_missing_or_incomplete"})
            continue
        delegates = [s for s in ep["trajectory"] if s.get("action")=="delegate_task"]
        waves = graph["reference_waves"]
        if (len(delegates) not in {len(waves), len(waves)-1}
                or len(delegates)+1 != len(ep["trajectory"])
                or (len(delegates)==len(waves)-1 and waves[-1]!=[graph["terminal_task_id"]])):
            rows.append({"scene_id":sid,"status":"episode_wave_alignment_failed"})
            continue
        for ordinal,(wave, step) in enumerate(zip(waves,delegates),1):
            batch = (step.get("result") or {}).get("subtask_results",[])
            if step.get("attempt")!=ordinal or len(wave)!=len(batch):
                break
            for pid,report in zip(wave,batch):
                reports[pid] = report
        else:
            proof = replay_public_goal(scene,reports)
            rows.append({"scene_id":sid,**proof})
            continue
        rows.append({"scene_id":sid,"status":"episode_wave_alignment_failed"})
    return {"counts":dict(Counter(r["status"] for r in rows)),
            "main_local_recommended":sum(bool(r.get("main_local_recommended")) for r in rows),
            "by_scene":rows,
            "limits":"Complete closed public Result sets only; eligibility is not a scheduling requirement."}
