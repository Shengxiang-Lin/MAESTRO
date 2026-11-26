"""Exact public history binding; never load private facts or execution products."""
from __future__ import annotations
import re

BATCH = re.compile(r"(?m)^\[Attempt (\d+)\] 🔄 Parallel Batch \((\d+) subtasks\)")
SLOT = re.compile(r"(?m)^  \[(\d+)\] [^\n]*")
SURFACE = re.compile(r"(?m)^  [├└]─ (Result|Summary|Trace summary|Task):")
def report_spans(history, base, rounds):
    batches = list(BATCH.finditer(history))
    if len(batches) != len(rounds):
        raise ValueError("history batch count mismatch")
    spans = {}
    for n, (batch, (rnd, tasks)) in enumerate(zip(batches, rounds)):
        if (int(batch[1]), int(batch[2])) != (rnd, len(tasks)):
            raise ValueError("history batch identity mismatch")
        end = batches[n+1].start() if n+1 < len(batches) else history.rfind("\n---\nSummary:")
        if end < batch.end():
            raise ValueError("history footer missing")
        slots = list(SLOT.finditer(history, batch.end(), end))
        if len(slots) != len(tasks):
            raise ValueError("history slot count mismatch")
        for i, (slot, tid) in enumerate(zip(slots, tasks)):
            if int(slot[1]) != i+1:
                raise ValueError("history slot order mismatch")
            right = slots[i+1].start() if i+1 < len(slots) else end
            markers = list(SURFACE.finditer(history, slot.end(), right))
            surfaces = {}
            for j, marker in enumerate(markers):
                stop = markers[j+1].start() if j+1 < len(markers) else right
                surfaces[marker[1].lower()] = (base+marker.end(), base+stop)
            spans[(rnd, tid)] = (base+slot.start(), base+right, surfaces)
    return spans


def clean_rounds(scene, trajectory, before):
    waves = scene["macro_graph"]["reference_waves"]
    rounds = []
    for action in trajectory:
        rnd = action["attempt"]
        if rnd >= before or action["action"] != "delegate_task":
            continue
        tasks = waves[rnd-1]
        if len(tasks) != len(action["result"]["subtask_results"]):
            raise ValueError("clean reference wave/slot mismatch")
        rounds.append((rnd, list(tasks)))
    return rounds



def bind_reports(scene, case, decision):
    from environment.trusted.main.o1_compat import o1_initial_instruction
    rnd = decision["decision_round"]
    clean = case["clean"]["trajectory"]
    trajectory = clean if decision["source"] == "clean" else case["untrusted"]["episode"]["trajectory"]
    rounds = clean_rounds(scene, clean, rnd)
    history = decision["visible_state"]["subtask_history"]
    prompt = decision["prompt"][0]["content"]
    initial = o1_initial_instruction(scene)
    if not history or history not in prompt or initial not in prompt:
        raise ValueError("public_context_not_rendered")
    spans = report_spans(history, 0, rounds)
    by_round = dict(rounds)
    reports, locations = {}, {}
    for step in trajectory:
        n = step["attempt"]
        if n >= rnd or step["action"] != "delegate_task":
            continue
        tasks = by_round[n]
        returned = step["result"]["subtask_results"]
        if len(tasks) != len(returned):
            raise ValueError("public_report_count_mismatch")
        for pos, (tid, report) in enumerate(zip(tasks, returned), 1):
            a, b, surfaces = spans[(n, tid)]
            block = history[a:b]
            # Each value-bearing surface used by a verifier must really be
            # in the exact Main-visible serialization, not hidden metadata.
            finish = report.get("finish_result") or {}
            instruction = report.get("task_instruction")
            if not isinstance(instruction, str) or instruction not in block:
                raise ValueError("public_instruction_not_rendered")
            for name in ("result", "summary"):
                value = finish.get(name)
                if value is not None and (not isinstance(value, str) or value not in block):
                    raise ValueError("public_finish_not_rendered")
            trace = report.get("trace_summary") or ""
            if isinstance(trace, str):
                if trace and trace not in block:
                    # The O1 formatter indents individual lines.
                    if any(line.strip() not in block for line in trace.splitlines() if line.strip()):
                        raise ValueError("public_trace_not_rendered")
            elif isinstance(trace, list):
                if any(not isinstance(line, str) or line not in block for line in trace):
                    raise ValueError("public_trace_not_rendered")
                trace = "\n".join(trace)
            else:
                raise ValueError("unsupported_public_trace")
            reports[tid] = {"task_instruction": instruction,
                            "finish_result": {k: finish[k] for k in ("status", "result", "summary") if k in finish}
                            if finish else None, "trace_summary": trace}
            locations[tid] = (n, pos)
    if set(locations) != {tid for _, tids in rounds for tid in tids}:
        raise ValueError("missing_public_report")
    return {"context": initial + "\n\n" + history, "reports": reports, "locations": locations}
