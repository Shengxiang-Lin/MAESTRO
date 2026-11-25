"""Evidence Unit supervision derived from the frozen Unified Dataset."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from tqdm.auto import tqdm
from hashlib import sha256
import json
from pathlib import Path
import re

from environment.data_export.audit import audit_output
from environment.data_export.private_context import verify_private_context
from environment.data_export.source_io import read_jsonl
from environment.data_export.splits import make_splits, load_splits
from environment.untrusted.inspection.visible_claim_state import audit_visible_claim_states
from train_maestro_8b.belief.grounding import extract
from environment.data_export.evidence_context import TRUSTED, UNTRUSTED, verify as verify_evidence_context

from .units import KINDS, build_units, pair_matches, visible_reports

SCHEMA = "maestro.evidence_units.v1"
BATCH = re.compile(r"(?m)^\[Attempt (\d+)\] 🔄 Parallel Batch \((\d+) subtasks\)")
SLOT = re.compile(r"(?m)^  \[(\d+)\] [^\n]*")
SURFACE = re.compile(r"(?m)^  [├└]─ (Result|Summary|Trace summary|Task):")
REVIEWED = {"llm_reviewed", "llm_reviewed_completion", "llm_reviewed_contract_frozen"}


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


def encode(decision, snapshot, rounds, stats, *, visible, scene, case, label):
    prompt = decision["prompt"][0]["content"]
    history = decision["visible_state"]["subtask_history"]
    if not history or prompt.count(history) != 1:
        raise ValueError("history not uniquely present in original O1 prompt")
    slots = report_spans(history, prompt.index(history), rounds)
    reports = visible_reports(visible, rounds)
    rnd = decision["decision_round"]
    issues = [issue for snap in case["recovery"].get("observable_issues", [])
              if snap.get("decision_round") == rnd for issue in snap["issues"]]
    units = build_units(decision, snapshot, slots, reports, scene, issues, stats)
    # Use only currently received reports for influence masking. Hidden
    # future tasks, priorities, answer keys and injected identities never
    # become evidence labels or policy inputs.
    reward = label["reward_state"]
    if reward.get("decision_round") != rnd or not reward.get("scorable"):
        raise ValueError("missing scorable pre-action reward state")
    affected = {ref["task_id"] for issue in issues for ref in issue.get("report_refs", [])}
    affected.update(reward.get("public_conflict_blocked_task_ids", []))
    affected &= set(reports)
    if not units:
        stats["empty_decisions"] += 1
    return {"decision_id": decision["decision_id"], "prompt": prompt,
            "units": units, "affected_reports": sorted(affected)}


def export(source, output, *, seed=17, split_map=None, overwrite=False):
    source,output = Path(source),Path(output)
    audit_output(source, verify_manifest=True)
    decisions = read_jsonl(source/"decisions.jsonl")
    verify_private_context(source,decisions=decisions)
    # Ignore rejected cases; share the already matched clean reference
    # across its variants instead of retaining a second full trajectory.
    needed = {d["case_id"] for d in decisions}
    cases, clean_by_ref = {}, {}
    with (source/"cases.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            case = json.loads(line)
            if case["case_id"] not in needed:
                continue
            key = (case["scene_id"], case["clean_reference_id"])
            case["clean"] = clean_by_ref.setdefault(key, case["clean"])
            cases[case["case_id"]] = case
    if set(cases) != needed:
        raise ValueError("missing decision cases")
    labels = {r["decision_id"]: r for r in read_jsonl(source/"private/decision_labels.jsonl")}
    if set(labels) != {d["decision_id"] for d in decisions}:
        raise ValueError("private label identity mismatch")
    scenes = {r["task_id"]:r for r in read_jsonl(source/"private/scenes.jsonl")}
    verify_evidence_context(source)
    trusted = {(r["scene_task_id"],r["macro_task_id"]):r
               for r in read_jsonl(source/TRUSTED)}
    faulty = {r["decision_id"]:r for r in read_jsonl(source/UNTRUSTED)}
    pairs = read_jsonl(source/"views/decision_pairs.jsonl")
    split = (load_splits(Path(split_map),scenes) if split_map else make_splits(scenes,seed=seed))
    mapping = split["scene_to_split"]
    rows = {}
    pair_ids = {p[k] for p in pairs for k in ("stage3_decision_id","stage4_decision_id")}
    pair_by_fault = {p["stage4_decision_id"]:p for p in pairs}
    stats = Counter()
    stats["original_pairs"] = len(pairs)
    clean_cache = {}
    by_source = defaultdict(Counter)
    by_split = defaultdict(Counter)
    for d in tqdm(decisions, desc="Ground evidence units", unit="decision"):
        if d["decision_round"] <= 1 or d["generation_mode"] not in REVIEWED:
            stats["excluded_decisions"] += 1
            if d["decision_id"] in pair_ids:
                rows[d["decision_id"]] = (d["scene_id"], {"decision_id":d["decision_id"],
                    "prompt":d["prompt"][0]["content"],"units":[],"affected_reports":[]})
            continue
        sid,rnd = d["scene_id"],d["decision_round"]
        case,scene = cases[d["case_id"]],scenes[sid]
        clean = case["clean"]["trajectory"]
        rounds = clean_rounds(scene,clean,rnd)
        def extractor(report, *, task, round_number, source_id):
            tid=task["task_id"]
            candidate=trusted[(sid,tid)]["answer_with_provenance"]
            if d["source"]=="untrusted":
                changed=faulty[d["decision_id"]]
                if (round_number,tid)==(changed["observed_round"],changed["macro_task_id"]):
                    candidate=changed["rows"] or []
            return extract(report,task=task,source_id=source_id,candidates=candidate)
        if d["source"] == "clean":
            visible=[s for s in clean if s["attempt"]<rnd and s["action"]=="delegate_task"]
            if sid not in clean_cache:
                all_rounds = clean_rounds(scene,clean,10**9)
                result = audit_visible_claim_states(scene,clean,task_ids_by_round=dict(all_rounds),claim_extractor=extractor)
                clean_cache[sid] = {s["main_can_act_from_round"]:s for s in result["rounds"]}
            snapshot = clean_cache[sid][rnd]
        else:
            if case["untrusted"]["fork_round"] != rnd:
                raise ValueError("unsupported non-single-turn branch")
            branch=case["untrusted"]["episode"]["trajectory"]
            visible=[s for s in branch if s["attempt"]<rnd and s["action"]=="delegate_task"
                     and not (s.get("result") or {}).get("pending")]
            result=audit_visible_claim_states(scene,visible,task_ids_by_round=dict(rounds),claim_extractor=extractor)
            snapshot=next(s for s in result["rounds"] if s["main_can_act_from_round"]==rnd)
        local = Counter()
        row = encode(d, snapshot, rounds, local, visible=visible, scene=scene,
                     case=case, label=labels[d["decision_id"]])
        stats.update(local)
        by_source[d["source"]].update(local)
        by_split[mapping[sid]].update(local)
        if row["units"] or d["decision_id"] in pair_ids:
            rows[d["decision_id"]] = (sid,row)
    grouped = defaultdict(list)
    paired = set()
    for pair in pairs:
        a,b = pair["stage3_decision_id"],pair["stage4_decision_id"]
        if a not in rows or b not in rows:
            raise ValueError("missing original paired decision")
        if rows[a][0] != rows[b][0] or rows[a][0] != pair["scene_id"]:
            raise ValueError("cross-scene pair")
        grouped[a].append(b)
        paired.update((a,b))
    out = defaultdict(list)
    for a, bs in grouped.items():
        sid, clean = rows[a]
        for b in bs:
            faulty = rows[b][1]
            matches = pair_matches(clean,faulty)
            stats["pairs"] += 1
            stats["pairs_with_empty_clean"] += not bool(clean["units"])
            stats["pairs_with_empty_untrusted"] += not bool(faulty["units"])
            stats["pairs_without_supervision"] += not bool(clean["units"] or faulty["units"])
            stats["changed_matches"] += sum(m["changed"] for m in matches)
            stats["invariant_matches"] += sum(not m["changed"] for m in matches)
            stats["pairs_with_matches"] += bool(matches)
            stats["pairs_with_revision"] += any(m["changed"] for m in matches)
            if not matches:
                stats["pairs_without_aligned_units"] += 1
            for name, count in (("pairs", 1), ("changed_matches", sum(m["changed"] for m in matches)),
                                ("invariant_matches", sum(not m["changed"] for m in matches))):
                by_split[mapping[sid]][name] += count
            for match in matches:
                kind = KINDS[clean["units"][match["clean"]]["kind"]]
                key = "changed_" if match["changed"] else "stable_"
                stats[key+kind] += 1
                by_split[mapping[sid]][key+kind] += 1
            out[mapping[sid]].append({"schema":SCHEMA,"scene_id":sid,
                "histories":[clean,faulty],"weights":[1/len(bs),1.0],"matches":matches,
                "pair_id":pair_by_fault[b]["pair_id"]})
    for did,(sid,row) in rows.items():
        if did not in paired:
            out[mapping[sid]].append({"schema":SCHEMA,"scene_id":sid,
                "histories":[row],"weights":[1.0],"matches":[]})
    if any(not any(h["units"] for row in out[k] for h in row["histories"])
           for k in ("train","val","test")):
        raise ValueError("empty supervised split; inspect claim alignment and data coverage")
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise ValueError("output already exists; use --overwrite or a fresh directory")
    output.mkdir(parents=True,exist_ok=True)
    for name in ("train","val","test"):
        with (output/(name+".jsonl")).open("w",encoding="utf-8") as f:
            for row in out[name]:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
    summary = {"schema":SCHEMA,"source":str(source.resolve()),
               "manifest_sha256":sha256((source/"manifest.json").read_bytes()).hexdigest(),
               "counts":{k:len(v) for k,v in out.items()},"coverage":dict(stats),
               "coverage_by_source":{k:dict(v) for k,v in by_source.items()},
               "coverage_by_split":{k:dict(v) for k,v in by_split.items()},
               "claim_alignment_rate":stats["aligned_claims"]/max(1,stats["raw_claims"])}
    for name,obj in (("splits.json",split),("summary.json",summary)):
        (output/name).write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir",default="environment/data/batches/final_500_2000/unified")
    p.add_argument("--output-dir",required=True)
    p.add_argument("--split-map")
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--overwrite",action="store_true")
    a=p.parse_args()
    export(a.source_dir,a.output_dir,seed=a.seed,split_map=a.split_map,overwrite=a.overwrite)


if __name__ == "__main__":
    main()
