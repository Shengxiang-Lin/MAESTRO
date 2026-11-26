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

SCHEMA = "maestro.counterfactual_evidence_reasoning.v3"
REVIEWED_MODES = frozenset({
    "llm_reviewed", "llm_reviewed_completion", "llm_reviewed_contract_frozen",
})


def orchestration_reference(decision):
    """Copy the same reviewed Untrusted decision used by DA-SFT.

    No clean action, private state, repair labels, or evidence answer enters
    the policy prompt. Unreviewed actions are never supervision.
    """
    if decision.get("source") != "untrusted":
        raise ValueError("orchestration_reference_requires_untrusted")
    if decision.get("generation_mode") not in REVIEWED_MODES:
        return None
    prompt, action = decision.get("prompt"), decision.get("reference_action")
    if (not isinstance(prompt, list) or len(prompt) != 1
            or set(prompt[0]) != {"role", "content"} or prompt[0]["role"] != "user"
            or not isinstance(prompt[0]["content"], str) or not prompt[0]["content"].strip()):
        raise ValueError("invalid_orchestration_prompt")
    if (not isinstance(action, dict) or set(action) != {"action", "reasoning", "params"}
            or not isinstance(action["reasoning"], str) or not action["reasoning"].strip()
            or not isinstance(action["params"], dict)):
        raise ValueError("invalid_orchestration_reference")
    if action["action"] == "delegate_task":
        if not isinstance(action["params"].get("tasks"), list) or not action["params"]["tasks"]:
            raise ValueError("invalid_orchestration_delegation")
    elif action["action"] == "complete_task":
        if not isinstance(action["params"].get("answer"), str):
            raise ValueError("invalid_orchestration_completion")
    else:
        raise ValueError("invalid_orchestration_action")
    return {"prompt": prompt, "reference_action": action,
            "generation_mode": decision["generation_mode"]}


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
    rows, clean_eval = defaultdict(list), defaultdict(list)
    pair_audit = []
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
        add("original_clean_pairs")
        record = {"scene_id": sid, "pair_id": p["pair_id"], "clean_decision_id": dc["decision_id"],
                  "untrusted_decision_id": did, "split": split_name, "scenario": scenario,
                  "status": "not_exported", "reason": None}
        pair_audit.append(record)
        def reject(reason):
            record["reason"] = reason
            add(reason)
        orchestration = orchestration_reference(du)
        if orchestration is None:
            reject("unreviewed_orchestration_reference"); continue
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
            reject("grounding_rejected:" + str(exc)); continue
        if any(side["locations"].get(tid, (None,))[0] != rnd - 1 for side in sides):
            reject("target_not_latest"); continue
        if any(side["locations"].get(t) != sides[1]["locations"].get(t)
               for side in sides for t in side["locations"]):
            reject("report_location_mismatch"); continue
        if any(side["locations"].get(ref["task_id"], (None,))[0] != ref.get("round")
               for side in sides for issue in issues for ref in issue.get("report_refs", [])):
            reject("witness_reference_mismatch"); continue
        ex = construct(sides, scene, tid, issues, snapshots[(cid, rnd)], scenario)
        if not ex or not ex["answers"][1]:
            reject("no_verified_implication")
            continue
        clean_answer, untrusted_answer = ex["answers"]
        ranking = bool(ex["contrastive_eligible"] and clean_answer
                       and clean_answer != untrusted_answer)
        basis = ex.get("reference_basis", "unresolved") if clean_answer else "unresolved"
        row = {"schema": SCHEMA, "scene_id": sid, "pair_id": p["pair_id"],
               "decision_id": did, "history": sides[1]["context"],
               "evidence_query": ex["query"], "implication": untrusted_answer,
               "orchestration": orchestration,
               "clean_reference": {"decision_id": dc["decision_id"], "implication": clean_answer,
                                   "ranking_eligible": ranking, "basis": basis},
               "audit": {"scenario": scenario, "method": ex["method"],
                         "witness_report_refs": sorted({(r["round"], r["task_id"]) for i in issues for r in i.get("report_refs", [])})}}
        rows[split_name].append(row)
        record.update(status="exported", clean_reference_available=bool(clean_answer),
                      ranking_eligible=ranking, reference_basis=basis,
                      orchestration_reference_available=True,
                      orchestration_generation_mode=orchestration["generation_mode"])
        add("exported_rows")
        add("untrusted_prediction_targets")
        add("orchestration_targets")
        add("clean_references", int(bool(clean_answer)))
        add("ranking_pairs", int(ranking))
        add("prediction_only_rows", int(not ranking))
        add("reference_basis:" + basis)
        if ranking:
            add("ranking_basis:" + basis)
        if not clean_answer:
            add("unresolved_clean_reference")
        elif not ranking:
            add("reference_not_proven_incompatible")
        add("method:" + ex["method"])
        # Clean contexts are never part of the training dataset. Keep
        # held-out reference contexts for a separate diagnostic of
        # normal-evidence understanding (no claim of all-clean correctness).
        if split_name != "train" and clean_answer:
            clean_eval[split_name].append({"scene_id": sid, "pair_id": p["pair_id"],
                "decision_id": dc["decision_id"], "history": sides[0]["context"],
                "evidence_query": ex["query"], "implication": clean_answer,
                "audit": {"scenario": scenario, "reference_basis": basis}})
    if len(seen) != len(pairs) or seen != set(sidecars):
        raise ValueError("missing_published_pair")
    output.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        with (output / (name + ".jsonl")).open("w", encoding="utf-8") as f:
            for row in rows[name]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    for name in ("val", "test"):
        with (output / ("clean_" + name + ".jsonl")).open("w", encoding="utf-8") as f:
            for row in clean_eval[name]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output / "pair_audit.jsonl").open("w", encoding="utf-8") as f:
        for record in pair_audit:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {"schema": SCHEMA, "source": str(source.resolve()),
               "manifest_sha256": sha256((source / "manifest.json").read_bytes()).hexdigest(),
               "original_pairs": len(pairs), "original_clean_pairs": len(pair_audit),
               "clean_evaluation_counts": {k: len(clean_eval[k]) for k in ("val", "test")},
               "counts": {k: len(rows[k]) for k in ("train", "val", "test")},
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
