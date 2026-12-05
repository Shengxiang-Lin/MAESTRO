"""Comparison witnesses and report mutation for intervention inspection.

The source-free goal replay is owned by evidence_semantics.support.
"""
from __future__ import annotations

from collections import Counter
import re

from environment.evidence_semantics import support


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
    proof = support.replay_goal_operands(scene, reports, validate_frozen=False)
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
    proof=support.replay_public_goal(scene,reports)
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
            proof = support.replay_public_goal(scene,reports)
            rows.append({"scene_id":sid,**proof})
            continue
        rows.append({"scene_id":sid,"status":"episode_wave_alignment_failed"})
    return {"counts":dict(Counter(r["status"] for r in rows)),
            "main_local_recommended":sum(bool(r.get("main_local_recommended")) for r in rows),
            "by_scene":rows,
            "limits":"Complete closed public Result sets only; eligibility is not a scheduling requirement."}
