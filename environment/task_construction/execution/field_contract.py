"""Structural Macro/source field contracts; no extra fact graph or label store.

Only frozen schemas and operator structure are used to derive liveness.
A source column is not proof of an acquired observation. Optionality is a
construction hint until a concrete public witness and decision replay agree.
"""
from __future__ import annotations

from collections import defaultdict
import re

# Operators with explicit transfer rules below. All others conservatively
# consume every input column, including columns hidden by later projections.
_PASSTHROUGH = {"filter_eq", "filter_gte", "take", "sort", "unique", "attach_evidence",
                "claim_relation_filter"}
_KEYS = ("field", "left_field", "right_field", "input_key_field",
         "source_key_field", "key_field", "left_on", "right_on", "subject_field")


def required_parent_fields(task: dict, parent: str) -> set[str]:
    """Back-propagate field liveness through the operator chain.

    A downstream take/project of an *already sorted* relation may need
    only the projected label, not the parent's no-longer-used sort key.
    In contrast, join, filter, sort and aggregation consume additional
    fields even when those fields are absent from the final output.
    """
    parent_idx = task["depends_on"].index(parent)
    # In the frozen Macro IR, external_inputs contains the *actual*
    # upstream program node ID (e.g. "ordered" or "m3_op02").
    # input_schema uses "input_0" only as the typed contract label.
    external = task["external_inputs"][parent_idx]
    declared = set(task["input_schema"]["input_" + str(parent_idx)])
    steps = task["operator_chain"]
    needed = {task["program_node_id"]:
              set(task["outputs"]["typed_relation"])}
    def add(node, fields):
        needed.setdefault(node, set()).update(fields)
    for step in reversed(steps):
        output_need = needed.get(step["id"], set())
        op = step["op"]
        inputs = step["inputs"]
        if not inputs:
            continue
        if op in {"project", "take", "sort", "filter_eq", "filter_gte",
                  "unique", "compare_fields", "lookup_by_key",
                  "attach_evidence", "derive_comparison",
                  "derive_percentage", "group_count", "count"}:
            used = set(output_need)
            used.update(
                step[k] for k in ("field", "left_field", "right_field",
                                  "input_key_field")
                if isinstance(step.get(k), str)
            )
            if op == "sort":
                used.add(step["field"])
            if op in {"derive_comparison", "derive_percentage"}:
                used.update((step["left_field"], step["right_field"]))
            if op == "group_count":
                used.add(step["field"])
            if op == "unique":
                # A unique operation following project deduplicates
                # only projected columns, not every original input field.
                # If unique reads the full external relation directly,
                # all its columns are semantically relevant.
                if inputs[0] == external:
                    used.update(declared)
                else:
                    producer = next(
                        (prior for prior in steps
                         if prior["id"] == inputs[0]),
                        None,
                    )
                    if producer and producer["op"] == "project":
                        used.update(producer["fields"])
            if op == "count":
                # Count depends on row-set completeness, NOT values of
                # unrelated columns. rows_complete is checked in usable().
                used.clear()
            if op == "project":
                used &= set(step["fields"])
            if op == "lookup_by_key":
                # New source columns are not inputs; preserve only
                # existing upstream fields plus the key.
                used = {step["input_key_field"]} | output_need
            if op == "attach_evidence":
                used.discard("evidence_refs")
            add(inputs[0], used)
        elif op == "join":
            # Both inputs are needed for the equality predicate; each
            # passes through only its own fields.
            add(inputs[0], output_need | {step["left_on"]})
            add(inputs[1], output_need | {step["right_on"]})
        else:
            # Fail closed for future operators we cannot analyze.
            for dep in inputs:
                add(dep, declared)
    return needed.get(external, declared) & declared


# Only operators whose field dependency analysis is conservative here.
# Unknown operators, renamed projections, and deduplication may depend on
# values not carried to the output; use the full input schema in those cases.
_FIELD_SAFE_OPS = {"project", "take", "sort", "filter_eq", "filter_gte",
                   "lookup_by_key", "join"}


def static_consumer_requirements(tasks, task_id, parent_fields=required_parent_fields, *, step_guard=None):
    """Return all direct consumer field contracts, or None if unsupported.

    This is a conservative structural analysis, not a public anomaly proof.
    Use the full declared input for unsupported or renamed operations.
    """
    task = tasks[task_id]
    fields = set(task["outputs"]["typed_relation"])
    consumers = []
    for child_id, child in tasks.items():
        if task_id not in child["depends_on"]:
            continue
        idx = child["depends_on"].index(task_id)
        schema = child.get("input_schema", {}).get("input_" + str(idx))
        chain = child.get("operator_chain", [])
        if not isinstance(schema, list) or not set(schema) <= fields or not chain:
            return None
        if all(step["op"] in _FIELD_SAFE_OPS and not step.get("rename_fields")
               and (step_guard is None or step_guard(step)) for step in chain):
            needed = parent_fields(child, task_id)
        else:
            needed = set(schema)
        if not needed <= fields:
            return None
        consumers.append({"task_id": child_id, "required_fields": sorted(needed)})
    return consumers or None



def _union(mapping, fields):
    return set().union(*(mapping.get(f, set()) for f in fields))


def _local_lineage(scene, task_id):
    """Derive source-specific execution, handoff and optional column sets.

    Local predicates, join/shared-column checks, sort tie-breaks, uniqueness,
    key equality and unknown computations are explicit conservative uses.
    Project renames preserve lineage. The trace supplies schemas ONLY.
    An unsupported/missing schema is unknown, never permission to ignore.
    """
    graph = scene.get("macro_graph", {})
    tasks = {t["task_id"]: t for t in graph.get("tasks", [])}
    task = tasks.get(task_id)
    if not task:
        return None
    try:
        schemas = {n["node_id"]: set(n["schema"]) for n in scene["gold_trace"]}
        source_schemas = scene["problem_spec"]["macro_plan"]["source_schemas"]
        outputs = set(task["outputs"]["typed_relation"])
        lineage = {}
        for idx, node in enumerate(task["external_inputs"]):
            parent = task["depends_on"][idx]
            cols = set(task["input_schema"]["input_" + str(idx)])
            if schemas[node] != cols:
                return None
            lineage[node] = {f: {("parent", parent, f)} for f in cols}
        structural = set()
        direct = set()
        for step in task["operator_chain"]:
            op, nid = step["op"], step["id"]
            cols = schemas[nid]
            ins = [lineage[n] for n in step["inputs"]]
            merged = defaultdict(set)
            for inp in ins:
                for f, origins in inp.items():
                    merged[f].update(origins)
            if op in {"scan", "lookup_by_key"}:
                sid = step["source_id"]
                if sid not in task["source_ids"]:
                    return None
                src = set(source_schemas[sid])
                direct.add(sid)
                if op == "scan":
                    if ins or cols != src:
                        return None
                else:
                    if len(ins) != 1 or cols != src | set(ins[0]):
                        return None
                    key = step["input_key_field"]
                    source_key = step["source_key_field"]
                    if key not in merged or source_key not in src:
                        return None
                    structural.update(merged[key])
                    structural.add(("source", sid, source_key))
                    # Lookup rejects inconsistent shared columns even if
                    # a later projection discards them.
                    shared = src & set(merged)
                    structural.update(_union(merged, shared))
                    structural.update(("source", sid, f) for f in shared)
                for f in src:
                    merged[f].add(("source", sid, f))
                lineage[nid] = {f: set(merged[f]) for f in cols}
            elif op == "project":
                rename = step.get("rename_fields", {})
                result = {rename.get(f, f): set(merged[f]) for f in step["fields"] if f in merged}
                if set(result) != cols or len(result) != len(step["fields"]):
                    return None
                lineage[nid] = result
            elif op == "join":
                if len(ins) != 2 or cols != set(merged):
                    return None
                # Executor compares ALL overlapping columns, not just join keys.
                structural.update(_union(merged, set(ins[0]) & set(ins[1])))
                structural.update(_union(merged, [step["left_on"], step["right_on"]]))
                lineage[nid] = {f: set(merged[f]) for f in cols}
            elif op in _PASSTHROUGH:
                used = {step[k] for k in _KEYS if isinstance(step.get(k), str)}
                if op in {"sort", "unique"}:
                    # The executor uses the entire row to break sort ties
                    # and deduplicate; these are real value dependencies.
                    used.update(merged)
                structural.update(_union(merged, used))
                lineage[nid] = {f: set(merged[f]) for f in cols}
            elif op == "count":
                # Row-set completeness is independent of discarded scalar
                # values. Earlier filtering/uniqueness remains structural.
                lineage[nid] = {f: set() for f in cols}
            else:
                # Computed/unknown operators fail closed on every input.
                origins = _union(merged, merged)
                structural.update(origins)
                lineage[nid] = {f: set(origins) for f in cols}
        if direct != set(task["source_ids"]):
            return None
        final = lineage[task["program_node_id"]]
        if set(final) != outputs:
            return None
        return {"final": final, "structural": structural, "execution": structural | _union(final, outputs),
                "direct": direct, "source_schemas": source_schemas, "outputs": outputs}
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None


def macro_field_contract(scene, task_id):
    """Compute local dependencies and direct consumer use using the same lineage.

    Retain the existing consumer contract as a conservative lower bound on
    required handoffs; augment it with exact source/key/shared-column lineage.
    Missing consumer metadata keeps the full output live, not optional.
    """
    graph = scene.get("macro_graph", {})
    tasks = {t["task_id"]: t for t in graph.get("tasks", [])}
    local = _local_lineage(scene, task_id)
    if not local:
        return None
    final, structural, execution, direct, source_schemas, outputs = (local[k] for k in (
        "final", "structural", "execution", "direct", "source_schemas", "outputs"))
    try:
        consumers = static_consumer_requirements(tasks, task_id)
        terminal = task_id == graph["terminal_task_id"]
        if consumers is not None:
            for consumer in consumers:
                child = _local_lineage(scene, consumer["task_id"])
                if child is None:
                    consumers = None
                    break
                live = {f for kind, ident, f in child["execution"] if kind == "parent" and ident == task_id}
                live.update(consumer["required_fields"])
                if not live <= outputs:
                    return None
                consumer["required_fields"] = sorted(live)
        handoff = outputs if terminal or consumers is None else {
            f for consumer in consumers for f in consumer["required_fields"]}
        goal_live = structural | _union(final, handoff)
        by_source = {}
        for sid in sorted(direct):
            fields = set(source_schemas[sid])
            def scoped(items):
                return {f for kind, source, f in items if kind == "source" and source == sid}
            used = scoped(execution)
            live = scoped(goal_live)
            by_source[sid] = {
                "schema_fields": sorted(fields),
                "execution_required_fields": sorted(used),
                "handoff_required_fields": sorted(scoped(_union(final, handoff))),
                "constraint_required_fields": sorted(scoped(structural)),
                "decision_required_fields": sorted(live),
                "optional_fields": sorted(fields - live),
                "strictly_optional_fields": sorted(fields - used),
            }
        return {"task_id": task_id, "sources": by_source,
                "output_fields": sorted(outputs), "handoff_required_fields": sorted(handoff),
                "optional_output_fields": sorted(outputs - handoff),
                "constraint_related_output_fields": sorted(f for f, origins in final.items() if origins & structural),
                "consumer_requirements": consumers,
                "consumer_contract_known": terminal or consumers is not None,
                "output_lineage": {f: [list(x) for x in sorted(origins)] for f,origins in final.items()},
                "structural_inputs": [list(x) for x in sorted(structural)]}
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None


def question_mentions_field(scene, fields):
    """Retain conservative explicit semantic goal vetoes."""
    from environment.typed_evidence import ALIASES
    question = scene.get("question", "")
    return not question or any(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", question, re.I)
        for field in fields for term in (field, field.replace("_", " "), *ALIASES.get(field, ())))


def contextual_field_role(scene, tasks, task_id, record, fields, *, contracts=None):
    """Resolve affected field scope for a concrete cited record.

    Supplemental fields are only eligible when declared in this record's
    typed relation contract; native fields use the same source-column
    liveness analysis as necessary handoff values. Same-name fields in
    unrelated subjects do not imply relevance. Other records of this SAME
    subject can veto optionality, including an unreceived goal-relevant
    counterpart. Private World data can only veto, never establish a
    public witness or provide a missing value to Main.
    """
    from environment import typed_evidence as typed
    fields = set(fields)
    if not fields or "profile" not in record:
        return "unknown"
    profile = typed.PROFILES.get(record["profile"])
    if not profile:
        return "unknown"
    declared = set(record["values"]) | {profile["reference"][1], profile["joint"][2]}
    if not fields <= declared:
        return "unknown"
    sid = record["source_fact_ref"].split(":", 1)[0]
    contracts = contracts if contracts is not None else {}
    def get(tid):
        if tid not in contracts:
            contracts[tid] = macro_field_contract(scene, tid)
        return contracts[tid]
    contract = get(task_id)
    if not contract or not contract["consumer_contract_known"] or sid not in contract["sources"]:
        return "unknown"
    source = contract["sources"][sid]
    if fields & set(source["decision_required_fields"]):
        return "required"
    # All fields that are actual executable columns must have a known
    # scope. For supplemental attributes, the absence from this source's
    # executable schema is explicit (not an absence of acquired evidence).
    if fields & set(contract["handoff_required_fields"]):
        return "unknown"
    sources = scene.get("world", {}).get("sources", {})
    if sid not in sources:
        return "unknown"
    subject_key, subject = record["subject_field"], record["subject"]
    # Match by subject type AND identifier, not field name or similar text.
    # Source metadata here is a conservative veto only.
    for tid, task in tasks.items():
        if tid == task_id:
            continue
        for other in task.get("source_ids", []):
            bank = sources.get(other)
            if not isinstance(bank, dict):
                return "unknown"
            shared = fields & set(bank.get("schema", []))
            if not shared:
                continue
            # If a source cannot be bound to this subject, abstain rather
            # than assuming that a same-name field is independent.
            if subject_key not in bank.get("schema", []):
                return "unknown"
            if not any(obs["values"].get(subject_key) == subject for obs in bank["observations"]):
                continue
            other_contract = get(tid)
            if (not other_contract or other not in other_contract["sources"]
                    or not other_contract["consumer_contract_known"]):
                return "unknown"
            if shared & set(other_contract["sources"][other]["decision_required_fields"]):
                return "required"
    return "unknown" if question_mentions_field(scene, fields) else "optional"


def contextual_issue_role(scene, tasks, reports, issue, *, contracts=None):
    """Both endpoints and all operands must support optionality."""
    from environment.trajectory_synthesis.subagent.catalog_context import parse_catalog, record_key
    tid = issue["task_id"]
    report = reports.get(tid, {})
    parsed = parse_catalog((report.get("finish_result") or {}).get("summary"))
    if not parsed:
        return "unknown"
    rows = [r for r in parsed["records"] if list(record_key(r)) == issue["record_key"]]
    if len(rows) != 1 or "profile" not in rows[0]:
        return "unknown"
    row = rows[0]
    fields = set(issue.get("affected_fields", [issue["field"]]))
    roles = [contextual_field_role(scene, tasks, tid, row, fields, contracts=contracts)]
    for pid in issue.get("parent_task_ids", []):
        old = parse_catalog((reports.get(pid, {}).get("finish_result") or {}).get("summary"))
        refs = {r["parent_fact_ref"] for r in row["reference_relations"]}
        # The observable relation identifies a concrete cited endpoint.
        # A same-subject record elsewhere in this Macro is not a substitute.
        parent_ref = issue.get("parent_fact_ref")
        if parent_ref not in refs:
            return "unknown"
        parents = [r for r in (old or {}).get("records", []) if r["source_fact_ref"] == parent_ref
                   and r["subject_field"] == row["subject_field"] and r["subject"] == row["subject"]]
        if len(parents) != 1:
            return "unknown"
        parent = parents[0]
        operands = fields & set(parent["values"])
        if not operands:
            return "unknown"
        roles.append(contextual_field_role(scene, tasks, pid, parent, operands, contracts=contracts))
    return "required" if "required" in roles else "optional" if all(r == "optional" for r in roles) else "unknown"


def output_field_role(scene, task_id, fields):
    """Output-column counterpart of source-specific context liveness.

    A sampling hint, not a declaration that changing the produced value
    does or does not change the answer. Preserve structural input lineage.
    """
    fields = set(fields)
    contract = macro_field_contract(scene, task_id)
    if not contract or not fields or not fields <= set(contract["output_fields"]):
        return "unknown"
    if fields & (set(contract["handoff_required_fields"]) |
                 set(contract["constraint_related_output_fields"])):
        return "required"
    if not contract["consumer_contract_known"] or question_mentions_field(scene,fields):
        return "unknown"
    return "optional"


def scoped_consumer_requirements(state, task_id):
    """Production proof consumer contracts include structural source lineage.

    Synthetic standalone inspector fixtures without frozen metadata retain
    the original inspector behavior. A real frozen scene with an invalid
    derived contract must abstain; do not fall back to weaker liveness.
    """
    if "gold_trace" in state.scene or "problem_spec" in state.scene:
        contract = macro_field_contract(state.scene, task_id)
        return contract["consumer_requirements"] if contract else None
    return static_consumer_requirements(state.tasks, task_id, state.required_parent_fields)


def output_role_veto(state, task_id, fields):
    """A negative-only guard for existing public handoff proofs.

    An anomaly in a delivered optional output may be harmless even when its
    original source value participated in selection (e.g. report-only
    projection disagreement). Do not relax existing witness checks.
    """
    if "gold_trace" not in state.scene and "problem_spec" not in state.scene:
        return False
    contract = macro_field_contract(state.scene, task_id)
    return (not contract or not contract["consumer_contract_known"]
            or bool(set(fields) & set(contract["handoff_required_fields"]))
            or question_mentions_field(state.scene, set(fields)))


def prior_constraint_support(scene, task_id, field):
    """A narrow alternative support view of the existing executable event plan.

    The ledger establishes eligibility BEFORE the reference is acquired.
    The reference may independently repeat that same event criterion, but
    its entity handoff, and the ledger selection itself, remain necessary.
    This is a structural contract only, not a proof of acquired evidence.
    """
    plan = scene.get("problem_spec", {}).get("macro_plan", {})
    condition = plan.get("condition") or {}
    requested = plan.get("information_requirements", {}).get("requested", {})
    if (plan.get("mode") != "event"
            or requested.get("independent_corroboration") is not False
            or requested.get("event_eligibility") != condition
            or field != condition.get("field")
            or field not in {"event_year", "event_status"}):
        return None
    from environment.task_construction.planning.evidence_plan import valid_event_condition
    if not valid_event_condition(condition):
        return None
    # Never weaken an explicit multi-source verification request.
    question = scene.get("question", "")
    if not question or re.search(
            r"\b(?:both sources|both records|each source|each record|independently verify|corroborat\w*|cross.check|reference record must|"
            r"(?:exact|actual|true|correct) (?:event |session |review )?(?:year|status)|"
            r"(?:what|which) (?:event |session |review )?(?:year|status) (?:was|is|did)|"
            r"(?:report|return|identify|state|determine) (?:the )?(?:event|session|review) (?:year|status))\b",
            question, re.I):
        return None
    tasks = {t["task_id"]: t for t in scene.get("macro_graph", {}).get("tasks", [])}
    child = tasks.get(task_id, {})
    if child.get("source_ids") != ["event_ref"] or len(child.get("depends_on", [])) != 1:
        return None
    pid = child["depends_on"][0]
    parent = tasks.get(pid, {})
    if parent.get("source_ids") != ["event_ledger"]:
        return None
    chain = child.get("operator_chain", [])
    if (len(chain) != 2 or chain[0].get("op") != "lookup_by_key"
            or chain[0].get("source_id") != "event_ref"
            or chain[0].get("input_key_field") != "event_id"
            or chain[0].get("source_key_field") != "event_id"
            or chain[0].get("inputs") != [parent.get("program_node_id")]
            or chain[1].get("op") != "project"
            or chain[1].get("inputs") != [chain[0].get("id")]
            or child.get("outputs", {}).get("typed_relation") != ["entity_0"]):
        return None
    filters = [n for n in parent.get("operator_chain", []) if n.get("op") in {"filter_eq","filter_gte"}]
    if len(filters) != 1 or any(filters[0].get(k) != v for k,v in condition.items()):
        return None
    a,b = macro_field_contract(scene,pid),macro_field_contract(scene,task_id)
    if (not a or not b or "event_id" not in a["output_fields"]
            or field not in a["sources"].get("event_ledger",{}).get("constraint_required_fields",[])
            or field not in b["sources"].get("event_ref",{}).get("strictly_optional_fields",[])
            or not b["consumer_contract_known"]):
        return None
    # Only the ledger predicate may consume the exact native attribute.
    # No other task may depend on that field as a returned value or input.
    for other_id, other in tasks.items():
        if field in other.get("outputs",{}).get("typed_relation",[]) or any(
                field in cols for cols in other.get("input_schema",{}).values()):
            return None
        if other_id in {pid,task_id}:
            continue
        if any(field in plan.get("source_schemas",{}).get(sid,{}) for sid in other.get("source_ids",[])):
            other_contract=macro_field_contract(scene,other_id)
            if not other_contract or any(field in scope["decision_required_fields"]
                    for scope in other_contract["sources"].values()):
                return None
    return {"parent_task_id":pid,"task_id":task_id,"subject_field":"event_id",
            "condition":dict(condition),"parent_source":"event_ledger","source":"event_ref"}
