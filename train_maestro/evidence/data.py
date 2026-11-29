"""Export Counterfactual Evidence Reasoning from a frozen Unified Dataset."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from filecmp import cmp
from tempfile import TemporaryDirectory
import json
from pathlib import Path

from environment.data_export.audit import audit_output
from environment.data_export.private_context import verify_private_context
from environment.data_export.evidence_context import verify as verify_evidence_context
from environment.data_export.source_io import read_jsonl
from environment.data_export.splits import make_splits, load_splits
from .grounding import bind_reports, original_prompt, valid_implication
from .implication import construct

from .transition import SCHEMA as TRANSITION_SCHEMA, TARGET_TYPE, enrich_side

SCHEMA = "maestro.counterfactual_evidence_reasoning.v7"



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


def export(source, output, *, seed=17, split_map=None, variant="v7"):
    if variant not in ("v7", "v8"):
        raise ValueError("unknown CER variant")
    schema = TRANSITION_SCHEMA if variant == "v8" else SCHEMA
    source, output = Path(source), Path(output)
    if output.resolve() == source.resolve() or source.resolve() in output.resolve().parents:
        raise ValueError("output_must_be_outside_frozen_unified")
    if output.exists() and any(output.iterdir()):
        raise ValueError("output exists; use a fresh directory")
    audit_output(source, verify_manifest=True)
    decisions = read_jsonl(source / "decisions.jsonl")
    verify_private_context(source, decisions=decisions)
    verify_evidence_context(source)
    decisions = {d["decision_id"]: d for d in decisions}
    labels = ({r["decision_id"]: r for r in read_jsonl(source / "private/decision_labels.jsonl")}
              if variant == "v8" else {})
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
        if not all(valid_implication(text) for text in (clean_answer, untrusted_answer)):
            reject("invalid_implication")
            continue
        ranking = bool(ex["contrastive_eligible"] and clean_answer != untrusted_answer)
        basis = ex.get("reference_basis", "unresolved")
        reverse = reverse_ranking(ex)
        refs = sorted({sides[0]["locations"][r["task_id"]] for i in issues for r in i.get("report_refs", [])})
        # Bind the local statement to its visible report(s), not a hidden macro ID.
        # The shared locator is target text only; the input stays the original O1 prompt.
        locator = "Evidence from " + "; ".join(f"round {r}, report {i}" for r, i in refs) + ": "
        row = {"schema": schema, "scene_id": sid, "pair_id": p["pair_id"],
               "decision_round": rnd,
               "sides": {
                   "clean": {"decision_id": dc["decision_id"], "prompt": original_prompt(dc),
                             "implication": locator + clean_answer, "ranking_eligible": reverse},
                   "untrusted": {"decision_id": did, "prompt": original_prompt(du),
                                 "implication": locator + untrusted_answer, "ranking_eligible": ranking}},
               "audit": {"scenario": scenario, "method": ex["method"], "reference_basis": basis,
                         "witness_report_refs": refs}}
        if variant == "v8":
            for index, (side, decision) in enumerate((("clean", dc), ("untrusted", du))):
                current = row["sides"][side]
                reason = enrich_side(current, decision=decision, label=labels.get(decision["decision_id"]),
                    side=side, scenario=scenario, instruction=sides[index]["reports"][tid]["task_instruction"],
                    semantic=ex.get("semantic", (None, None))[index], basis=basis)
                row["audit"][side + "_continuation"] = reason
                add(side + "_continuation:" + reason)
                if current["continuation_action"] is not None:
                    add(side + "_action:" + current["continuation_action"]["action"])
        rows[split_name].append(row)
        record.update(status="exported", reason=None,
                      ranking_eligible=ranking, reverse_ranking_eligible=reverse,
                      reference_basis=basis)
        add("exported_rows")
        add("ranking_pairs", int(ranking))
        add("reverse_ranking_pairs", int(reverse))
        add("bidirectional_ranking_pairs", int(ranking and reverse))
    if len(seen) != len(pairs) or seen != set(sidecars):
        raise ValueError("missing_published_pair")
    output.mkdir(parents=True, exist_ok=True)
    datasets = {name: rows[name] for name in ("train", "val", "test")}
    for name, items in datasets.items():
        with (output / (name + ".jsonl")).open("w", encoding="utf-8") as f:
            for row in items:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output / "pair_audit.jsonl").open("w", encoding="utf-8") as f:
        for record in pair_audit:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {"schema": schema, "source": str(source.resolve()),
               "manifest_sha256": sha256((source / "manifest.json").read_bytes()).hexdigest(),
               "original_pairs": len(pairs), "original_clean_pairs": len(pair_audit),
               "counts": {k: len(v) for k, v in datasets.items()},
               "target_type": TARGET_TYPE if variant == "v8" else "deterministic_public_implication_prefix",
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
    preview = {k: rng.sample(v, min(5, len(v))) for k, v in sorted(grouped.items())}
    for name, obj in (("summary.json", summary), ("splits.json", split), ("examples.json", preview)):
        (output / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if any(not items for items in datasets.values()):
        raise ValueError("empty_CER_split; inspect summary")
    return summary


DATA_FILES = ("train.jsonl", "val.jsonl", "test.jsonl", "pair_audit.jsonl",
              "summary.json", "splits.json", "examples.json")


def prepare_dataset(source, output, *, seed=17, split_map=None, variant="v7"):
    """Build a fresh dataset or verify exact deterministic reuse.

    Never modify an existing dataset, even if it is incomplete or stale.
    Token caches and other runtime files are not part of the comparison.
    """
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or source in output.parents:
        raise ValueError("output_must_be_outside_frozen_unified")
    if not output.exists() or (output.is_dir() and not any(output.iterdir())):
        summary = export(source, output, seed=seed, split_map=split_map, variant=variant)
        print(f"[MAESTRO/Stage1] Prepared dataset: {output}", flush=True)
        return summary
    if not output.is_dir():
        raise ValueError(f"Stage1 dataset output is not a directory: {output}")
    missing = [name for name in DATA_FILES if not (output / name).is_file()]
    if missing:
        raise ValueError(f"Existing dataset is incomplete at {output}: {', '.join(missing)}; "
                         "choose a fresh experiment_root in evidence/config.yaml")
    print(f"[MAESTRO/Stage1] Checking existing dataset against deterministic export: {output}", flush=True)
    with TemporaryDirectory(prefix=".cer-verify-", dir=output.parent) as folder:
        candidate = Path(folder) / "dataset"
        summary = export(source, candidate, seed=seed, split_map=split_map, variant=variant)
        changed = [name for name in DATA_FILES
                   if not cmp(output / name, candidate / name, shallow=False)]
        if changed:
            raise ValueError(f"Existing dataset differs at {output}: {', '.join(changed)}; "
                             "choose a fresh experiment_root in evidence/config.yaml; "
                             "existing files were not changed")
    print(f"[MAESTRO/Stage1] Reusing verified dataset: {output}", flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--split-map")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--variant", choices=("v7", "v8"), default="v7")
    args = p.parse_args()
    summary = prepare_dataset(args.source_dir, args.output_dir, seed=args.seed, split_map=args.split_map, variant=args.variant)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
