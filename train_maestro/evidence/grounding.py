"""Bind only actually delivered reports to the exact public O1 history."""
from __future__ import annotations

from environment.trusted.main.prompt_renderer import o1_initial_instruction, o1_history
from environment.untrusted.state_machine import public_history_item


def bind_reports(scene, case, decision):
    rnd = decision["decision_round"]
    clean = case["clean"]["trajectory"]
    trajectory = clean if decision["source"] == "clean" else case["untrusted"]["episode"]["trajectory"]
    waves = scene["macro_graph"]["reference_waves"]
    history = decision["visible_state"]["subtask_history"]
    prompt = decision["prompt"][0]["content"]
    initial = o1_initial_instruction(scene)
    if not history or prompt.count(history) != 1 or initial not in prompt:
        raise ValueError("public_context_not_rendered")
    rounds = {}
    for step in clean:
        n = step["attempt"]
        if n < rnd and step["action"] == "delegate_task":
            if n in rounds or len(waves[n-1]) != len(step["result"]["subtask_results"]):
                raise ValueError("clean_reference_wave_mismatch")
            rounds[n] = waves[n-1]
    reports, locations, entries = {}, {}, []
    visited = set()
    for step in trajectory:
        n = step["attempt"]
        if n >= rnd or step["action"] != "delegate_task":
            continue
        if n in visited or n not in rounds:
            raise ValueError("unexpected_report_round")
        visited.add(n)
        tasks = rounds[n]
        returned = step["result"]["subtask_results"]
        if len(tasks) != len(returned):
            raise ValueError("public_report_count_mismatch")
        batch = []
        for pos, (tid, raw) in enumerate(zip(tasks, returned), 1):
            if tid in locations:
                raise ValueError("duplicate_report_task")
            # Reuse exactly the same formatter as Environment. Never parse
            # hidden WorkProducts, unrendered assignment context, or future results.
            public = public_history_item(raw, pos-1)
            batch.append(public)
            finish = raw.get("finish_result")
            result, summary = public["result"], public["summary"]
            if not isinstance(result, (str, type(None))) or not isinstance(summary, (str, type(None))):
                raise ValueError("unsupported_public_finish")
            trace = public["trace_summary"]
            trace = str(trace) if trace and trace != "N/A" else ""
            reports[tid] = {"task_instruction": public["instruction"],
                            "finish_result": {"status": public["status"],
                                              "result": result if result and result != "-" else "",
                                              "summary": summary or ""} if finish else None,
                            "trace_summary": trace}
            locations[tid] = (n, pos)
        entries.append({"attempt": n, "is_parallel_batch": True, "subtask_results": batch})
    if visited != set(rounds) or o1_history(entries) != history:
        raise ValueError("public_history_reconstruction_mismatch")
    return {"reports": reports, "locations": locations}



def original_prompt(decision):
    """Copy the single original O1 user message without adding labels or instructions."""
    prompt = decision.get("prompt")
    if (not isinstance(prompt, list) or len(prompt) != 1
            or not isinstance(prompt[0], dict) or set(prompt[0]) != {"role", "content"}
            or prompt[0]["role"] != "user" or not isinstance(prompt[0]["content"], str)
            or not prompt[0]["content"].strip()):
        raise ValueError("invalid original O1 prompt")
    return prompt


def valid_implication(text):
    """Verified public statement must be plain text, without control tokens."""
    return (isinstance(text, str) and bool(text.strip())
            and not any(tag in text for tag in ("<think>", "</think>", "<|", "|>"))
            and not text.lstrip().startswith(("{", "[", chr(96)*3)))
