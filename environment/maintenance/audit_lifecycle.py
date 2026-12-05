"""Read-only lifecycle and goal-conditioned distribution audit of a frozen Unified bank."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from environment.console import add_report_output, emit_report
from environment.maintenance.audit_input_contract import configuration_contract, check_prompt
from environment.supervision.readiness import supervision_issue, supervision_readiness

SCENARIOS = ("I1", "I2", "I3", "II1", "II2", "II3")
from environment.data_export.identity import DECISION_SOURCES


def _index(rows, key):
    result = {}
    for row in rows:
        value = row[key]
        if value in result:
            raise ValueError("duplicate_audit_identity:" + str(value))
        result[value] = row
    return result


def distribution(decisions, cases, supervision, thinking, contract, *, selected_splits=None):
    ds = _index(decisions, "decision_id")
    cs = _index(cases, "case_id")
    ss = _index(supervision, "decision_id")
    ts = _index(thinking, "decision_id")
    if set(ds) != set(ss) or set(ds) != set(ts):
        raise ValueError("lifecycle_audit_coverage_mismatch")
    clean = {(d["scene_id"], d["decision_round"]): d for d in decisions if d["source"] == "canonical"}
    if len(clean) != sum(d["source"] == "canonical" for d in decisions):
        raise ValueError("duplicate_canonical_round")
    groups = {"published": [], "supervision_ready": []}
    by_id = {}
    rejected = Counter()
    for did, d in ds.items():
        rnd = check_prompt(d, contract)
        s, t, c = ss[did], ts[did], cs[d["case_id"]]
        if s["state_type"] != t["state_type"] or c["scene_id"] != d["scene_id"]:
            raise ValueError("lifecycle_audit_identity_mismatch:" + did)
        source = d["source"]
        action = d["reference_action"]["action"]
        if action not in ("complete", "delegate_task"):
            raise ValueError("invalid_action:" + did)
        base = clean[(d["scene_id"], rnd)]["reference_action"]["action"]
        scenario = ((c.get("intervention") or {}).get("observable_scenario") or {}).get("scenario_id")
        if source != "canonical" and scenario not in SCENARIOS:
            raise ValueError("missing_intervention_scenario:" + did)
        if source == "canonical" and scenario is not None:
            raise ValueError("canonical_has_intervention_scenario:" + did)
        if source not in DECISION_SOURCES:
            raise ValueError("invalid_decision_source:" + str(source))
        row = {"partition": source, "state": s["state_type"], "scenario": scenario or "none",
               "action": action, "transition": base+"->"+action, "round": rnd, "scene": d["scene_id"],
               "prompt_chars": len(d["prompt"][0]["content"])}
        groups["published"].append(row)
        by_id[did] = row
        issue = supervision_issue(d, t, s)
        if issue is None:
            groups["supervision_ready"].append(row)
        else:
            rejected[issue] += 1
    report = {**{k: summarize(v) for k,v in groups.items()}, "rejected": dict(rejected),
              "supervision_readiness_by_source": supervision_readiness(decisions, thinking, supervision),
              "eligibility_note": "Reviewed action, constructed Thinking and deterministic checks; training also checks action/response validity, source selection and sampling."}
    if selected_splits is not None:
        seen_ids, scene_split = set(), {}
        selected = {}
        for split, items in selected_splits.items():
            records = []
            for item in items:
                did = item["decision_id"]
                if did not in by_id or did in seen_ids:
                    raise ValueError("invalid_selected_decision:" + did)
                original = ds[did]
                row = by_id[did]
                if (item["prompt"] != original["prompt"] or item["scene_id"] != original["scene_id"]
                        or item["source"] != original["source"] or item["action"]["action"] != row["action"]
                        or item["state_type"] != row["state"] or (item.get("scenario") or "none") != row["scenario"]):
                    raise ValueError("selected_decision_identity_mismatch:" + did)
                if scene_split.setdefault(row["scene"], split) != split:
                    raise ValueError("scene_split_leak:" + row["scene"])
                seen_ids.add(did)
                records.append(row)
            selected[split] = summarize(records)
        report["selected_sft_splits"] = selected
    return report


def summarize(rows):
    count = Counter()
    scenes = defaultdict(set)
    for r in rows:
        for fields in (("partition",), ("partition","state","action"), ("partition","scenario","action"),
                       ("partition","scenario","transition"), ("partition","round"), ("partition","transition")):
            key = "/".join(fields)
            values = "/".join(str(r[f]) for f in fields)
            count[(key, values)] += 1
        scenes[r["partition"]].add(r["scene"])
    tables = defaultdict(dict)
    for (key,value), n in sorted(count.items()):
        tables[key][value] = n
    by_scenario = {}
    for sc in SCENARIOS:
        per = {}
        for partition in ("goal_preserving","goal_disrupting"):
            selected = [r for r in rows if r["partition"] == partition and r["scenario"] == sc]
            per[partition] = {"count": len(selected), "transitions": dict(Counter(r["transition"] for r in selected)),
                              "scenes": len({r["scene"] for r in selected})}
        by_scenario[sc] = per
    warnings = []
    for sc, counts in by_scenario.items():
        if any(v["count"] == 0 for v in counts.values()):
            warnings.append("missing_goal_partition_scenario:" + sc)
    for p in ("goal_preserving","goal_disrupting"):
        selected = [r for r in rows if r["partition"] == p]
        if not any(r["transition"].startswith("complete->") for r in selected):
            warnings.append("missing_canonical_completion_anchor:" + p)
    if not any(r["partition"] == "canonical" and r["state"] == "initial_planning" for r in rows):
        warnings.append("missing_initial_planning")
    return {"count": len(rows), "distinct_scenes": {k: len(v) for k,v in scenes.items()},
            "tables": dict(tables), "goal_conditioned_scenarios": by_scenario, "warnings": warnings}


def run(root, *, sft_dir=None):
    from environment.data_export.audit import audit_output
    from environment.persistence import read_jsonl
    root = Path(root)
    audit_output(root, verify_manifest=True, require_production=True, progress=False)
    selected = None
    if sft_dir is not None:
        from train_maestro.evidence.data import verify_dataset
        from environment.persistence import file_digest
        sft_dir = Path(sft_dir)
        verify_dataset(sft_dir)
        summary = json.loads((sft_dir / "summary.json").read_text(encoding="utf-8"))
        if summary["manifest_sha256"] != file_digest(root / "manifest.json"):
            raise ValueError("sft_source_manifest_mismatch")
        selected = {s: read_jsonl(sft_dir / (s+".jsonl")) for s in ("train","val","test")}
    return distribution(*(read_jsonl(root / name) for name in ("decisions.jsonl","cases.jsonl",
                        "views/orchestration_supervision.jsonl","views/thinking.jsonl")),
                        configuration_contract(), selected_splits=selected)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--sft-dir", type=Path)
    add_report_output(p)
    args = p.parse_args(argv)
    emit_report("Lifecycle Audit", run(args.input_dir, sft_dir=args.sft_dir), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
