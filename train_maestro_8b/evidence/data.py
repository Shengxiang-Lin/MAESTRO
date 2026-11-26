"""Export Counterfactual Evidence Reasoning from a frozen Unified Dataset."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from environment.data_export.audit import audit_output
from environment.data_export.private_context import verify_private_context
from environment.data_export.evidence_context import verify as verify_evidence_context
from environment.data_export.source_io import read_jsonl
from environment.data_export.splits import make_splits, load_splits
from .grounding import bind_reports
from .implication import construct

SCHEMA = "maestro.counterfactual_evidence_reasoning.v1"


def export(source, output, *, seed=17, split_map=None, overwrite=False):
    source, output = Path(source), Path(output)
    if output.resolve() == source.resolve() or source.resolve() in output.resolve().parents:
        raise ValueError("output_must_be_outside_frozen_unified")
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise ValueError("output exists; use a fresh directory or --overwrite")
    audit_output(source, verify_manifest=True)
    decisions = read_jsonl(source / "decisions.jsonl")
    verify_private_context(source, decisions=decisions)
    verify_evidence_context(source)
    decisions = {d["decision_id"]: d for d in decisions}
    scenes = {s["task_id"]: s for s in read_jsonl(source / "private/scenes.jsonl")}
    snapshots = {(s["round_sample_id"], s["main_can_act_from_round"]): s
                 for s in read_jsonl(source / "private/claim_state_supervision.jsonl")}
    sidecars = {r["decision_id"]: r for r in read_jsonl(source / "private/untrusted_evidence.jsonl")}
    pairs = read_jsonl(source / "views/decision_pairs.jsonl")
    pair_by_case = {decisions[p["stage4_decision_id"]]["case_id"]: p for p in pairs}
    if len(pair_by_case) != len(pairs):
        raise ValueError("non_unique_fault_pair")
    split = load_splits(Path(split_map), scenes) if split_map else make_splits(scenes, seed=seed)
    mapping = split["scene_to_split"]
    by_scenario, by_split, by_split_scenario = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    rows = defaultdict(list)
    seen = set()
    from tqdm.auto import tqdm
    for case in tqdm(read_jsonl(source / "cases.jsonl"), desc="Ground CER pairs", unit="case"):
        cid = case["case_id"]
        if cid not in pair_by_case:
            continue
        p = pair_by_case[cid]
        dc, du = (decisions[p[k]] for k in ("stage3_decision_id", "stage4_decision_id"))
        sid, rnd, did = du["scene_id"], du["decision_round"], du["decision_id"]
        if did in seen or dc["scene_id"] != sid or dc["decision_round"] != rnd or p["scene_id"] != sid:
            raise ValueError("invalid_counterfactual_pair")
        seen.add(did)
        scene = scenes[sid]
        info = sidecars[did]
        tid = info["macro_task_id"]
        scenario = (case["untrusted"].get("observable_scenario") or {}).get("scenario_id") or "unknown"
        split_name = mapping[sid]
        counters = (by_scenario[scenario], by_split[split_name], by_split_scenario[f'{split_name}/{scenario}'])
        def add(key, n=1):
            for counter in counters:
                counter[key] += n
        add("pairs")
        issues = []
        for snap in case["recovery"].get("observable_issues", []):
            if snap.get("decision_round") != rnd:
                continue
            for issue in snap.get("issues", []):
                refs = issue.get("report_refs", [])
                if (issue.get("issue_type") == scenario
                        and (issue.get("reported_round") == rnd - 1 or any(x.get("round") == rnd - 1 for x in refs))
                        and (issue.get("task_id") == tid or any(x.get("task_id") == tid for x in refs))):
                    issues.append(issue)
        try:
            sides = [bind_reports(scene, case, d) for d in (dc, du)]
        except ValueError as exc:
            add("grounding_rejected:" + str(exc)); continue
        if any(side["locations"].get(tid, (None,))[0] != rnd - 1 for side in sides):
            add("target_not_latest"); continue
        if any(side["locations"].get(t) != sides[1]["locations"].get(t)
               for side in sides for t in side["locations"]):
            add("report_location_mismatch"); continue
        if any(side["locations"].get(ref["task_id"], (None,))[0] != ref.get("round")
               for side in sides for issue in issues for ref in issue.get("report_refs", [])):
            add("witness_reference_mismatch"); continue
        ex = construct(sides, scene, tid, issues, snapshots[(cid, rnd)], scenario)
        if not ex:
            add("no_verified_implication"); continue
        contexts = [{"history": side["context"], "implication": answer}
                    for side, answer in zip(sides, ex["answers"]) if answer]
        if not contexts:
            add("no_verified_implication"); continue
        ranking = bool(ex["contrastive_eligible"] and len(contexts) == 2
                       and contexts[0]["implication"] != contexts[1]["implication"])
        row = {"schema": SCHEMA, "scene_id": sid, "pair_id": p["pair_id"],
               "evidence_query": ex["query"], "contexts": contexts, "contrastive_eligible": ranking,
               "audit": {"scenario": scenario, "method": ex["method"],
                         "decision_ids": [dc["decision_id"], du["decision_id"]],
                         "witness_report_refs": sorted({(r["round"], r["task_id"]) for i in issues for r in i.get("report_refs", [])})}}
        rows[split_name].append(row)
        add("exported_rows"); add("prediction_targets", len(contexts)); add("ranking_pairs", int(ranking))
        add("prediction_only_rows", int(not ranking)); add("clean_targets", int(bool(ex["answers"][0])))
        add("untrusted_targets", int(bool(ex["answers"][1])))
        add("method:" + ex["method"])
    if len(seen) != len(pairs) or seen != set(sidecars):
        raise ValueError("missing_published_pair")
    output.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        with (output / (name + ".jsonl")).open("w", encoding="utf-8") as f:
            for row in rows[name]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"schema": SCHEMA, "source": str(source.resolve()),
               "manifest_sha256": sha256((source / "manifest.json").read_bytes()).hexdigest(),
               "original_pairs": len(pairs), "counts": {k: len(rows[k]) for k in ("train", "val", "test")},
               "coverage_by_scenario": {k: dict(v) for k, v in sorted(by_scenario.items())},
               "coverage_by_split": {k: dict(v) for k, v in sorted(by_split.items())},
               "coverage_by_split_and_scenario": {k: dict(v) for k, v in sorted(by_split_scenario.items())}}
    # Deterministic train-only inspection samples; never expose held-out answers
    # in the preview used for method tuning.
    import random
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for row in rows["train"]:
        grouped[row["audit"]["scenario"]].append(row)
    preview = {k: rng.sample(v, min(3, len(v))) for k, v in sorted(grouped.items())}
    for name, obj in (("summary.json", summary), ("splits.json", split), ("examples.json", preview)):
        (output / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if any(not rows[k] for k in ("train", "val", "test")):
        raise ValueError("empty_CER_split; inspect summary")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--split-map")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    export(args.source_dir, args.output_dir, seed=args.seed, split_map=args.split_map, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
