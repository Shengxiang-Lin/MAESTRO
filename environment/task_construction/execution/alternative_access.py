"""Bounded OR acquisition over two endpoints of one logical evidence archive.

The identity crosswalk has an optional read-only mirror. It has the same
records, keys and original FactRefs, not a second independent publisher.
The frozen goal and Macro DAG stay unchanged. Neither endpoint supplies
the answer until its actual keyed acquisition has been executed.
"""
from __future__ import annotations

from copy import deepcopy
from environment.schema import digest
from .evidence_tools import (
    synthetic_page_url, source_acquisition_policy, acquisition_for_operator,
    tools_from_primitive_steps,
)

POLICY = "mirrored_archive_access"
SOURCE = "entity_index"
PRIMARY = "primary"
MIRROR = "mirror"


def frozen_alternative(seed, ordinal):
    """Deterministically sample eligible scenes, independent of World RNG."""
    if int(digest(seed, ordinal, POLICY)[:8], 16) % 2:
        return None
    return {
        "policy": POLICY, "source_id": SOURCE,
        "mirror_url": synthetic_page_url(seed=seed, ordinal=ordinal,
            record_id=str(ordinal), source_id=SOURCE + "_mirror"),
    }


def descriptor(spec):
    return spec.get("macro_plan", {}).get("alternative_acquisition")


def mirror_role(role, route):
    if role["source_id"] != SOURCE or role["access_mode"] != "keyed_lookup":
        raise ValueError("mirror_requires_keyed_identity_archive")
    if route["source_id"] != SOURCE or route["policy"] != POLICY:
        raise ValueError("invalid_mirror_descriptor")
    result = deepcopy(role)
    result["acquisition_route"] = "direct_extract"
    result["simulated_page_url"] = route["mirror_url"]
    result["resource_url"] = route["mirror_url"]
    result["evidence_access"] = source_acquisition_policy(result)
    return result


def materialize_mirror(spec, bank):
    route = descriptor(spec)
    if route is None:
        return {}
    role = next(s for s in spec["sources"] if s["source_id"] == SOURCE)
    alternate = mirror_role(role, route)
    stored = deepcopy(bank[SOURCE])
    # Separate endpoint data, identical original provenance. Never add
    # mirror records to the fact index or count them as corroboration.
    for k in ("acquisition_route", "simulated_page_url", "resource_url", "evidence_access"):
        stored[k] = deepcopy(alternate[k])
    return {SOURCE: stored}


def eligible(scene, task):
    route = descriptor(scene.get("problem_spec", {}))
    return (route is not None and task.get("source_ids") == [SOURCE]
            and sum(n["op"] == "lookup_by_key" and n.get("source_id") == SOURCE
                    for n in task.get("operator_chain", [])) == 1
            and sum(n["op"] in {"scan", "lookup_by_key"}
                    for n in task.get("operator_chain", [])) == 1)


def task_for_route(scene, task, route):
    if route == PRIMARY:
        return task
    if route != MIRROR or not eligible(scene, task):
        raise ValueError("unauthorized_alternative_acquisition")
    spec = scene["problem_spec"]
    role = next(s for s in spec["sources"] if s["source_id"] == SOURCE)
    alternate = mirror_role(role, descriptor(spec))
    variant = deepcopy(task)
    for node in variant["operator_chain"]:
        if node.get("source_id") == SOURCE:
            node["evidence_acquisition"] = acquisition_for_operator(node, alternate)
    variant["required_tools"] = tools_from_primitive_steps(variant["operator_chain"])
    return variant


def catalog_for_route(scene, task, catalog, route):
    if route == PRIMARY:
        return catalog
    if route != MIRROR or not eligible(scene, task):
        raise ValueError("unauthorized_alternative_catalog")
    url = descriptor(scene["problem_spec"])["mirror_url"]
    entry = catalog[SOURCE]
    if entry.get("alternative_resource_url") != url:
        raise ValueError("alternative_endpoint_not_public")
    return {**catalog, SOURCE: {**entry, "resource_url": url}}


def route_options(scene, task, catalog):
    if not eligible(scene, task):
        return []
    url = descriptor(scene["problem_spec"])["mirror_url"]
    catalog_for_route(scene, task, catalog, MIRROR)
    return [
        {"route": PRIMARY, "tools": list(task["required_tools"]),
         "endpoint": catalog[SOURCE].get("resource_url")},
        {"route": MIRROR, "tools": list(task_for_route(scene, task, MIRROR)["required_tools"]),
         "endpoint": url},
    ]


def choose_route(options, instruction, tools):
    """Explicit endpoint selection; matching tools alone cannot choose a mirror."""
    if not options:
        return PRIMARY
    mirror = next(x for x in options if x["route"] == MIRROR)
    primary = next(x for x in options if x["route"] == PRIMARY)
    import re
    # Do not accept an invented fixture URL as an authorized alternative.
    urls = re.findall(r"https://evidence-[a-zA-Z0-9]+\\.example\\.invalid/[a-zA-Z0-9_/-]+", instruction)
    if any(url not in {primary["endpoint"], mirror["endpoint"]} for url in urls):
        return None
    if mirror["endpoint"] in instruction:
        if primary["endpoint"] and primary["endpoint"] in instruction:
            return None
        return MIRROR if tools == mirror["tools"] else None
    return PRIMARY if tools == primary["tools"] else None


def preferred_route(state, task_id):
    """Change endpoint only after a publicly received missing result."""
    task = state.tasks[task_id]
    if not eligible(state.scene, task):
        return PRIMARY
    report = state.public_reports.get(task_id)
    if not report or report.get("finish_result") is not None:
        return PRIMARY
    url = descriptor(state.scene["problem_spec"])["mirror_url"]
    return PRIMARY if url in report.get("task_instruction", "") else MIRROR


def source_bank_for_route(scene, task, route):
    task_for_route(scene, task, route)  # authorization before reading any rows
    bank = scene["world"]["sources"]
    if route == PRIMARY:
        return {sid: bank[sid] for sid in task["source_ids"]}
    mirror = scene["world"].get("acquisition_mirrors", {}).get(SOURCE)
    if mirror is None:
        raise ValueError("alternative_endpoint_unavailable")
    return {SOURCE: mirror}


def audit_alternative_access(scene):
    """Verify the frozen mirror's record and lineage equivalence and public affordance."""
    route = descriptor(scene["problem_spec"])
    actual = scene["world"].get("acquisition_mirrors", {})
    if route is None:
        return [] if not actual else ["unversioned_acquisition_mirror"]
    expected = materialize_mirror(scene["problem_spec"], scene["world"]["sources"])
    if actual != expected:
        return ["alternative_archive_not_equivalent"]
    eligible_tasks = [t for t in scene["macro_graph"]["tasks"] if eligible(scene, t)]
    if len(eligible_tasks) != 1:
        return ["alternative_archive_task_scope"]
    entry = next((s for s in scene["public"]["available_source_descriptions"]
                  if s["source_id"] == SOURCE), {})
    if entry.get("alternative_resource_url") != route["mirror_url"]:
        return ["alternative_endpoint_not_public"]
    return []
