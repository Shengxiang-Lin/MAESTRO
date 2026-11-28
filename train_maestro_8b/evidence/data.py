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
from .teacher import ReasoningTeacher, reviewed_pair, original_prompt
from .grounding import bind_reports
from .implication import construct

SCHEMA = "maestro.counterfactual_evidence_reasoning.v6"



def reverse_ranking(example):
    """Only reverse a verified public incompatibility, never detector silence.

    Explicit unequal semantic values and distinct delivered projections
    contradict in both contexts. A provenance claim present on one side
    and explicitly absent on the other is also reversible. Other direct
    local-consistency text without structured symmetric proof stays
    prediction-only in the clean direction.
    """
    answers = example["answers"]
    if not example["contrastive_eligible"] or not all(answers) or answers[0] == answers[1]:
        return False
    basis = example.get("reference_basis")
    semantic = example.get("semantic", (None, None))
    if basis == "direct_relation":
        return all(value is not None for value in semantic) and semantic[0] != semantic[1]
    return basis in {"reported_projection", "reported_support_claim"}


def export(source, output, *, seed=17, split_map=None, teacher_model="qwen3.7-plus",
           workers=8, pilot_per_scenario=0, cache_dir=None):
    source, output = Path(source), Path(output)
    if output.resolve() == source.resolve() or source.resolve() in output.resolve().parents:
        raise ValueError("output_must_be_outside_frozen_unified")
    if output.exists() and any(output.iterdir()):
        raise ValueError("output exists; use a fresh directory (teacher cache is separate)")
    if workers < 1 or pilot_per_scenario < 0:
        raise ValueError("invalid teacher workers/pilot limit")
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
    pending = []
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
        if not clean_answer:
            reject("no_verified_clean_implication")
            continue
        ranking = bool(ex["contrastive_eligible"] and clean_answer != untrusted_answer)
        basis = ex.get("reference_basis", "unresolved")
        reverse = reverse_ranking(ex)
        refs = sorted({sides[0]["locations"][r["task_id"]] for i in issues for r in i.get("report_refs", [])})
        row = {"schema": SCHEMA, "scene_id": sid, "pair_id": p["pair_id"],
               "decision_round": rnd,
               "sides": {
                   "clean": {"decision_id": dc["decision_id"], "prompt": original_prompt(dc),
                             "ranking_eligible": reverse},
                   "untrusted": {"decision_id": did, "prompt": original_prompt(du),
                                 "ranking_eligible": ranking}},
               "audit": {"scenario": scenario, "method": ex["method"], "reference_basis": basis,
                         "witness_report_refs": refs}}
        # Only public report positions and verified statements go to the offline author.
        pending.append((split_name, row, (clean_answer, untrusted_answer), record))
        record["status"] = "grounded"
        add("grounded_pairs")
    if len(seen) != len(pairs) or seen != set(sidecars):
        raise ValueError("missing_published_pair")
    import random
    from concurrent.futures import ThreadPoolExecutor
    if pilot_per_scenario:
        rng = random.Random(seed)
        grouped = defaultdict(list)
        for item in pending:
            if item[0] == "train":
                grouped[item[1]["audit"]["scenario"]].append(item)
        expected = {"I1", "I2", "I3", "II1", "II2", "II3"}
        if not expected <= set(grouped) or any(len(grouped[k]) < pilot_per_scenario for k in expected):
            raise ValueError("insufficient grounded train pairs for stratified pilot")
        selected = [item for k in sorted(expected) for item in rng.sample(grouped[k], pilot_per_scenario)]
    else:
        selected = pending
    cache = Path(cache_dir) if cache_dir else output.with_name(output.name + "-teacher-cache")
    if any(cache.resolve() == root.resolve() or root.resolve() in cache.resolve().parents for root in (source, output)):
        raise ValueError("teacher_cache_must_be_outside_frozen_unified_and_output")
    teacher = ReasoningTeacher(model=teacher_model, cache_dir=cache)
    def generate(item):
        return reviewed_pair(teacher, item[1], item[2])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item, result in zip(selected, tqdm(pool.map(generate, selected), total=len(selected),
                                              desc="Author/review paired Thinking", unit="pair")):
            name, row, _, record = item
            counters = (by_scenario[row["audit"]["scenario"]], by_split[name],
                        by_split_scenario[f'{name}/{row["audit"]["scenario"]}'])
            if result is None:
                record.update(status="not_exported", reason="teacher_rejected")
                for counter in counters:
                    counter["teacher_rejected"] += 1
                continue
            rows[name].append(result)
            record.update(status="exported", reason=None,
                          ranking_eligible=result["sides"]["untrusted"]["ranking_eligible"],
                          reverse_ranking_eligible=result["sides"]["clean"]["ranking_eligible"],
                          reference_basis=row["audit"]["reference_basis"])
            for counter in counters:
                counter["exported_rows"] += 1
                counter["ranking_pairs"] += int(record["ranking_eligible"])
                counter["reverse_ranking_pairs"] += int(record["reverse_ranking_eligible"])
                counter["bidirectional_ranking_pairs"] += int(record["ranking_eligible"] and record["reverse_ranking_eligible"])
    output.mkdir(parents=True, exist_ok=True)
    datasets = {"pilot": rows["train"]} if pilot_per_scenario else {name: rows[name] for name in ("train", "val", "test")}
    for name, items in datasets.items():
        with (output / (name + ".jsonl")).open("w", encoding="utf-8") as f:
            for row in items:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output / "pair_audit.jsonl").open("w", encoding="utf-8") as f:
        for record in pair_audit:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {"schema": SCHEMA, "source": str(source.resolve()),
               "manifest_sha256": sha256((source / "manifest.json").read_bytes()).hexdigest(),
               "original_pairs": len(pairs), "original_clean_pairs": len(pair_audit),
               "counts": {k: len(v) for k, v in datasets.items()},
               "teacher_model": teacher_model, "pilot_per_scenario": pilot_per_scenario,
               "grounded_pairs": len(pending), "teacher_attempted_pairs": len(selected),
               "teacher_accepted_pairs": sum(len(v) for v in datasets.values()),
               "teacher_rejected_pairs": len(selected) - sum(len(v) for v in datasets.values()),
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
    preview = {k: (v if pilot_per_scenario else rng.sample(v, min(3, len(v))))
               for k, v in sorted(grouped.items())}
    for name, obj in (("summary.json", summary), ("splits.json", split), ("examples.json", preview)):
        (output / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if any(not items for items in datasets.values()):
        raise ValueError("empty_CER_split; inspect summary")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--split-map")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--teacher-model", default="qwen3.7-plus")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--pilot-per-scenario", type=int, default=0,
                   help="Train-split preview only; never produces train/val/test files")
    p.add_argument("--cache-dir")
    args = p.parse_args()
    export(args.source_dir, args.output_dir, seed=args.seed, split_map=args.split_map,
           teacher_model=args.teacher_model, workers=args.workers,
           pilot_per_scenario=args.pilot_per_scenario, cache_dir=args.cache_dir)


if __name__ == "__main__":
    main()
