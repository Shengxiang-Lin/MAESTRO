"""One OR acquisition interface for equivalent endpoint/producer choices.

A mirror retains original provenance. An independent subject registry has
its own fictional source, observations and FactRefs, and is materialized
from the frozen typed World rather than copied from the primary archive.
The canonical task remains one logical evidence obligation. Neither route
provides any evidence before its actual keyed lookup is executed.
"""
from __future__ import annotations

from copy import deepcopy
from environment.schema import digest
from .evidence_tools import (
    synthetic_page_url, source_acquisition_policy, acquisition_for_operator,
    tools_from_primitive_steps, public_source_tool_hint,
)

POLICY = "mirrored_archive_access"
INDEPENDENT_POLICY = "independent_subject_support"
SOURCE = "entity_index"
PRIMARY = "primary"
MIRROR = "mirror"
INDEPENDENT = "independent"
SUBJECT_SOURCE = "project_ref"
REGISTRY = "subject_registry"


def frozen_alternative(seed, ordinal, *, subject_producer=None):
    """Freeze a single authorized OR choice without changing the primary DAG."""
    if int(digest(seed, ordinal, POLICY)[:8], 16) % 2:
        return None
    if subject_producer is not None:
        from environment.task_construction.planning.evidence_plan import (
            SUBJECT_PRODUCERS, equivalent_subject_producers,
        )
        alternatives = equivalent_subject_producers(subject_producer)
        if "independent_subject_registry" in alternatives:
            source_id, = SUBJECT_PRODUCERS[subject_producer]["sources"]
            alternate_id, = SUBJECT_PRODUCERS["independent_subject_registry"]["sources"]
            return {
                "policy": INDEPENDENT_POLICY, "source_id": source_id,
                "alternative_source_id": alternate_id,
                "producer": "independent_subject_registry",
                "endpoint": synthetic_page_url(seed=seed, ordinal=ordinal,
                    record_id=str(ordinal), source_id=alternate_id),
            }
    # Same-origin access remains useful, but is never independent evidence.
    return {
        "policy": POLICY, "source_id": SOURCE,
        "mirror_url": synthetic_page_url(seed=seed, ordinal=ordinal,
            record_id=str(ordinal), source_id=SOURCE + "_mirror"),
    }


def descriptor(spec):
    return spec.get("macro_plan", {}).get("alternative_acquisition")


def alternative_route(route):
    return INDEPENDENT if route["policy"] == INDEPENDENT_POLICY else MIRROR


def alternative_endpoint(route):
    return route["endpoint"] if alternative_route(route) == INDEPENDENT else route["mirror_url"]


def alternative_source_id(route):
    return route.get("alternative_source_id", route["source_id"])


def alternative_role(role, route):
    if role["source_id"] != route["source_id"] or role["access_mode"] != "keyed_lookup":
        raise ValueError("alternative_requires_keyed_source")
    result = deepcopy(role)
    if route["policy"] == INDEPENDENT_POLICY:
        if role["source_id"] != SUBJECT_SOURCE or role["key_field"] != "project_id":
            raise ValueError("independent_subject_requires_project_key")
        result.update(source_id=REGISTRY, title="Independent project subject registry",
                      purpose="Resolve the project subject from independently maintained registry records")
    elif route["policy"] != POLICY or role["source_id"] != SOURCE:
        raise ValueError("invalid_alternative_descriptor")
    result["acquisition_route"] = "direct_extract"
    result["simulated_page_url"] = alternative_endpoint(route)
    result["resource_url"] = alternative_endpoint(route)
    result["evidence_access"] = source_acquisition_policy(result)
    return result


def materialize_alternative(spec, bank):
    route = descriptor(spec)
    if route is None:
        return {}
    sid = route["source_id"]
    role = next(s for s in spec["sources"] if s["source_id"] == sid)
    alternate = alternative_role(role, route)
    target = alternative_source_id(route)
    if alternative_route(route) == MIRROR:
        stored = deepcopy(bank[sid])
    else:
        # Independently project every candidate's project/subject relationship
        # from the authoritative simulated World, not from the primary rows,
        # Gold answer, or the selected target case.
        from .world import _rows
        from environment.task_construction.grounding.world_motifs import composed_project_id
        from environment.task_construction.grounding.scene_semantics import annotate_source_observations
        binding = spec["macro_plan"]["world_binding"]
        if spec["macro_plan"].get("knowledge_world_mode") != "compose":
            raise ValueError("independent_subject_requires_typed_world")
        subjects = {edge["case_id"]: edge["subject"]
                    for edge in binding["world_model"]["relations"] if edge["hop"] == 1}
        cases = binding["all_cases"]
        if set(subjects) != set(cases):
            raise ValueError("independent_subject_incomplete_world_projection")
        rows = [{"project_id": composed_project_id(spec["seed"], spec["ordinal"], case),
                 "entity_0": subjects[case]} for case in sorted(cases)]
        stored = _rows(target, alternate["modality"], alternate["title"],
                       alternate["purpose"], rows)
        stored["access_policy"] = {"mode": "keyed_lookup", "key_field": "project_id"}
        stored["evidence_kind"] = "fictional_project_and_event_facts"
        stored["independence_note"] = "Separate simulated registry observations, not independent real-world corroboration."
        for observation in stored["observations"]:
            observation["evidence_origin_id"] = "synthetic:" + digest(
                target, observation["values"])[:20]
            observation["claim_status"] = "fictional_observation"
        annotate_source_observations(stored, alternate, seed=spec["seed"], ordinal=spec["ordinal"])
    for key in ("acquisition_route", "simulated_page_url", "resource_url", "evidence_access"):
        stored[key] = deepcopy(alternate[key])
    return {target: stored}


def alternative_world_field(route):
    # Historical same-origin banks retain their immutable serialized name.
    return "acquisition_alternatives" if alternative_route(route) == INDEPENDENT else "acquisition_mirrors"


def evidence_sources(world):
    """All distinct observation roots; a same-origin mirror adds no roots."""
    extra = world.get("acquisition_alternatives", {})
    if set(extra) & set(world["sources"]):
        raise ValueError("alternative_source_id_collision")
    return {**world["sources"], **extra}


def public_alternative(spec, sid):
    route = descriptor(spec)
    if route is None or sid != route["source_id"]:
        return {}
    if alternative_route(route) == MIRROR:
        return {"alternative_resource_url": alternative_endpoint(route)}
    role = next(s for s in spec["sources"] if s["source_id"] == sid)
    alt = alternative_role(role, route)
    return {"independent_alternative": {
        "source_id": alt["source_id"], "title": alt["title"],
        "modality_hint": alt["modality"], "access_mode": alt["access_mode"],
        "resource_url": alt["resource_url"], **public_source_tool_hint(alt),
    }}


def eligible(scene, task):
    route = descriptor(scene.get("problem_spec", {}))
    if route is None:
        return False
    sid = route["source_id"]
    return (task.get("source_ids") == [sid]
            and sum(n["op"] == "lookup_by_key" and n.get("source_id") == sid
                    for n in task.get("operator_chain", [])) == 1
            and sum(n["op"] in {"scan", "lookup_by_key"}
                    for n in task.get("operator_chain", [])) == 1
            and (alternative_route(route) != INDEPENDENT
                 or task.get("outputs", {}).get("typed_relation") == ["entity_0"]))


def task_for_route(scene, task, route):
    if route == PRIMARY:
        return task
    spec = scene["problem_spec"]
    desc = descriptor(spec)
    if not eligible(scene, task) or route != alternative_route(desc):
        raise ValueError("unauthorized_alternative_acquisition")
    sid = desc["source_id"]
    role = next(s for s in spec["sources"] if s["source_id"] == sid)
    alternate = alternative_role(role, desc)
    variant = deepcopy(task)
    variant["source_ids"] = [alternate["source_id"]]
    for node in variant["operator_chain"]:
        if node.get("source_id") == sid:
            node["source_id"] = alternate["source_id"]
            node["evidence_acquisition"] = acquisition_for_operator(node, alternate)
    variant["required_tools"] = tools_from_primitive_steps(variant["operator_chain"])
    return variant


def catalog_for_route(scene, task, catalog, route):
    if route == PRIMARY:
        return catalog
    desc = descriptor(scene["problem_spec"])
    if not eligible(scene, task) or route != alternative_route(desc):
        raise ValueError("unauthorized_alternative_catalog")
    sid, url = desc["source_id"], alternative_endpoint(desc)
    entry = catalog[sid]
    if route == MIRROR:
        if entry.get("alternative_resource_url") != url:
            raise ValueError("alternative_endpoint_not_public")
        return {**catalog, sid: {**entry, "resource_url": url}}
    alternative = entry.get("independent_alternative")
    if (not alternative or alternative.get("resource_url") != url
            or alternative.get("source_id") != alternative_source_id(desc)):
        raise ValueError("alternative_endpoint_not_public")
    return {**catalog, alternative["source_id"]: alternative}


def route_options(scene, task, catalog):
    if not eligible(scene, task):
        return []
    desc = descriptor(scene["problem_spec"])
    sid, route = desc["source_id"], alternative_route(desc)
    catalog_for_route(scene, task, catalog, route)
    alternate = task_for_route(scene, task, route)
    return [
        {"route": PRIMARY, "tools": list(task["required_tools"]),
         "endpoint": catalog[sid].get("resource_url")},
        {"route": route, "tools": list(alternate["required_tools"]),
         "endpoint": alternative_endpoint(desc),
         **({"source_ids": alternate["source_ids"]} if route == INDEPENDENT else {})},
    ]


def choose_route(options, instruction, tools):
    """Require explicit authorized endpoint and matching tools for alternatives."""
    if not options:
        return PRIMARY
    alternative = next(x for x in options if x["route"] != PRIMARY)
    primary = next(x for x in options if x["route"] == PRIMARY)
    import re
    urls = re.findall(r"https://evidence-[a-zA-Z0-9]+\.example\.invalid/[a-zA-Z0-9_/-]+", instruction)
    if any(url not in {primary["endpoint"], alternative["endpoint"]} for url in urls):
        return None
    if alternative["endpoint"] in instruction:
        if primary["endpoint"] and primary["endpoint"] in instruction:
            return None
        return alternative["route"] if tools == alternative["tools"] else None
    return PRIMARY if tools == primary["tools"] else None


def preferred_route(state, task_id):
    """Try a different producer only after an observed missing delivery.

    A contradiction cannot be resolved merely by choosing a favored source.
    """
    task = state.tasks[task_id]
    if not eligible(state.scene, task):
        return PRIMARY
    report = state.public_reports.get(task_id)
    if not report or report.get("finish_result") is not None:
        return PRIMARY
    desc = descriptor(state.scene["problem_spec"])
    return (PRIMARY if alternative_endpoint(desc) in report.get("task_instruction", "")
            else alternative_route(desc))


def source_bank_for_route(scene, task, route):
    variant = task_for_route(scene, task, route)
    if route == PRIMARY:
        return {sid: scene["world"]["sources"][sid] for sid in task["source_ids"]}
    desc = descriptor(scene["problem_spec"])
    bank = scene["world"].get(alternative_world_field(desc), {})
    target, = variant["source_ids"]
    if target not in bank:
        raise ValueError("alternative_endpoint_unavailable")
    return {target: bank[target]}


def audit_alternative_access(scene):
    """Check frozen source grants, separate roots and end-to-end OR sufficiency."""
    spec, world = scene["problem_spec"], scene["world"]
    desc = descriptor(spec)
    if desc is None:
        return [] if not (world.get("acquisition_mirrors") or world.get("acquisition_alternatives")) else ["unversioned_acquisition_mirror"]
    field = alternative_world_field(desc)
    actual = world.get(field, {})
    other = "acquisition_mirrors" if field == "acquisition_alternatives" else "acquisition_alternatives"
    if world.get(other) or actual != materialize_alternative(spec, world["sources"]):
        return ["alternative_archive_not_equivalent"]
    tasks = [t for t in scene["macro_graph"]["tasks"] if eligible(scene, t)]
    if len(tasks) != 1:
        return ["alternative_archive_task_scope"]
    sid = desc["source_id"]
    entry = next((s for s in scene["public"]["available_source_descriptions"]
                  if s["source_id"] == sid), {})
    if any(entry.get(k) != v for k, v in public_alternative(spec, sid).items()):
        return ["alternative_endpoint_not_public"]
    if alternative_route(desc) == INDEPENDENT:
        from .compiler import run_macro_tasks
        from .program_ir import ProgramError
        alt_id = alternative_source_id(desc)
        primary, independent = world["sources"][sid], actual[alt_id]
        def roots(source):
            return {o["evidence_origin_id"] for o in source["observations"]}
        def refs(source):
            return {ref for o in source["observations"] for ref in o["fact_refs"]}
        def mapping(source):
            return {o["values"]["project_id"]: o["values"]["entity_0"]
                    for o in source["observations"]}
        if (roots(primary) & roots(independent) or refs(primary) & refs(independent)
                or mapping(primary) != mapping(independent)):
            return ["independent_subject_source_not_equivalent"]
        # Execute the entire existing graph with ONLY the alternate producer
        # in the corresponding logical slot. No primary observation remains.
        graph = deepcopy(scene["macro_graph"])
        task = tasks[0]
        graph["tasks"] = [task_for_route(scene, t, INDEPENDENT)
                          if t["task_id"] == task["task_id"] else t
                          for t in graph["tasks"]]
        bank = {k: v for k, v in world["sources"].items() if k != sid}
        bank[alt_id] = independent
        try:
            result = run_macro_tasks(graph, sources=bank)
        except (KeyError, ValueError, ProgramError):
            return ["independent_subject_execution_failed"]
        support = {ref for row in result["answer_with_provenance"] for ref in row["source_fact_refs"]}
        if (result["answer"] != scene["gold_answer"] or not support & refs(independent)
                or support & refs(primary)):
            return ["independent_subject_goal_not_supported"]
    return []
