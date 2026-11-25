"""Claim-level supervision derived from the frozen unified Environment export."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from environment.data_export.audit import audit_output
from environment.data_export.private_context import verify_private_context
from environment.data_export.source_io import read_jsonl
from environment.data_export.splits import make_splits, load_splits
from environment.untrusted.inspection.visible_claim_state import audit_visible_claim_states
from train_maestro_8b.belief.alignment import claim_span, alignment_failure
from train_maestro_8b.belief.grounding import extract, grounded_span
from environment.data_export.evidence_context import TRUSTED, UNTRUSTED, verify as verify_evidence_context

SCHEMA = "maestro.claim_evidence.v3"
STATES = ("unverified", "corroborated", "disputed", "partial")
RELATIONS = ("agreement", "contradiction", "dependency")
STATE_MAP = {s: i for i, s in enumerate(STATES)}
STATE_MAP["intra_report_conflict"] = STATE_MAP["disputed"]
BATCH = re.compile(r"(?m)^\[Attempt (\d+)\] 🔄 Parallel Batch \((\d+) subtasks\)")
SLOT = re.compile(r"(?m)^  \[(\d+)\] [^\n]*")
SURFACE = re.compile(r"(?m)^  [├└]─ (Result|Summary|Trace summary|Task):")
REL_MAP = {"corroborates": 0, "dependent_duplicate": 0,
           "same_report_observation": 0, "unverified_same_value": 0,
           "contradicts": 1, "same_report_conflict": 1, "visible_disagreement": 1}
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


def encode(decision, snapshot, rounds, stats, *, keep_empty=False):
    prompt = decision["prompt"][0]["content"]
    history = decision["visible_state"]["subtask_history"]
    if not history or prompt.count(history) != 1:
        raise ValueError("history not uniquely present in original O1 prompt")
    slots = report_spans(history, prompt.index(history), rounds)
    claims, index = [], {}
    state_by_id = {}
    for group, state in snapshot["claim_states"].items():
        for cid in state["supporting_claim_ids"]:
            state_by_id[cid] = (group, STATE_MAP.get(state["status"]))
    for node in snapshot["claim_nodes"]:
        cid = node["claim_id"]
        rnd = node["observed_in_round"]
        if rnd >= decision["decision_round"]:
            raise ValueError("future claim")
        slot = slots.get((rnd, node["report_task_id"]))
        if slot is None:
            raise ValueError("claim not aligned to visible dispatch")
        label = state_by_id.get(cid)
        raw_state = STATES[label[1]] if label and label[1] is not None else "unknown"
        stats["raw_state_"+raw_state] += 1
        stats["raw_claims"] += 1
        span = (grounded_span(prompt, slot, node) if "grounded_span" in node
                else claim_span(prompt, slot, node))
        if not span or not label or label[1] is None:
            stats["masked_claims"] += 1
            stats["masked_state_"+raw_state] += 1
            stats["masked_surface_"+node["surface"]] += 1
            reason = ("unknown_state" if not label or label[1] is None else
                      alignment_failure(prompt, slot, node))
            stats["masked_reason_"+reason] += 1
            stats["masked_"+node["surface"]+"_"+raw_state+"_"+reason] += 1
            continue
        stats["aligned_claims"] += 1
        index[cid] = len(claims)
        # Pair identity excludes state and value, but includes observation slot.
        # Exact unchanged text is required for invariance in pair_matches.
        identity = [rnd, node["report_task_id"], label[0], node["surface"]]
        claims.append({"span": span, "state": label[1], "key": identity,
                       "value": node["value"], "claim_id": cid,
                       "pair_key": [rnd,node["report_task_id"],node.get("slot_identity",label[0]),node["surface"]]})
        stats["state_"+STATES[label[1]]] += 1
    # Agreement is equality of a comparable assertion, not verified truth.
    # Semantic labels are symmetric; dependency remains directional.
    edges = {}
    for edge in snapshot.get("claim_relations", []):
        name = edge["relation"]
        stats["raw_relation_"+name] += 1
        a, b = index.get(edge["from"]), index.get(edge["to"])
        kind = REL_MAP.get(name)
        if kind is None:
            stats["unsupported_relation_"+name] += 1
            continue
        if a is None or b is None or a == b or claims[a]["value"] is None or claims[b]["value"] is None:
            stats["masked_relation_"+name] += 1
            continue
        if kind == 0 and (type(claims[a]["value"]) is not type(claims[b]["value"])
                          or claims[a]["value"] != claims[b]["value"]):
            kind = 1
        # Canonical semantic orientation avoids double-counting. Preserve
        # the original semantic group for density-aware loss weighting.
        key = tuple(sorted((a,b)))
        labels = edges.setdefault(key, [-1]*3)
        labels[:2] = [int(kind == 0),int(kind == 1)]
        stats["aligned_relation_"+name] += 1
    for edge in snapshot.get("claim_dependency_edges", []):
        stats["raw_dependency"] += 1
        a, b = index.get(edge["parent_claim_id"]), index.get(edge["child_claim_id"])
        if a is None or b is None or a == b or claims[a]["value"] is None or claims[b]["value"] is None:
            stats["masked_dependency"] += 1
            continue
        edges.setdefault((a,b), [-1]*3)[2] = 1
    # The reverse of a known directed DAG edge is a justified negative.
    for (a,b), labels in list(edges.items()):
        if labels[2] == 1 and edges.get((b,a), [-1]*3)[2] != 1:
            edges.setdefault((b,a), [-1]*3)[2] = 0
    density = Counter()
    for (a,b), labels in edges.items():
        if labels[0] >= 0:
            density[claims[a]["key"][2]] += 1
    relations = []
    for (a,b), labels in sorted(edges.items()):
        group = claims[a]["key"][2]
        weight = 1.0 / density[group] if labels[0] >= 0 else 1.0
        relations.append({"a":a,"b":b,"labels":labels,"semantic_weight":weight})
        for i,v in enumerate(labels):
            if v == 1:
                stats["relation_"+RELATIONS[i]] += 1
    # Missing/partial feedback without a parsed claim remains report-level.
    for event in snapshot.get("report_events", snapshot.get("returned_source_reports", [])):
        if event["status"] == "done" or event.get("visible_claim_count",0):
            continue
        slot = slots.get((decision["decision_round"]-1,event["macro_task_id"]))
        if slot is None:
            continue
        claims.append({"span":list(slot[:2]),"state":STATE_MAP["partial"],
                       "key":[decision["decision_round"]-1,event["macro_task_id"],"delivery"],
                       "value":None,"claim_id":None})
        stats["state_partial"] += 1
        stats["report_partial"] += 1
    if not claims:
        stats["empty_decisions"] += 1
        if not keep_empty:
            return None
    return {"decision_id":decision["decision_id"],"prompt":prompt,"claims":claims,
            "relations":relations}


def pair_matches(clean, faulty):
    """Match unique same-slot claim keys; compare state and exact visible text."""
    def index(row):
        out = defaultdict(list)
        for i, c in enumerate(row["claims"]):
            out[json.dumps(c.get("pair_key",c["key"]),ensure_ascii=False)].append(i)
        return out
    a,b = index(clean),index(faulty)
    out = []
    for key in sorted(a.keys() & b.keys()):
        if len(a[key]) != 1 or len(b[key]) != 1:
            continue
        i,j = a[key][0],b[key][0]
        x,y = clean["claims"][i],faulty["claims"][j]
        sx,sy = x["span"],y["span"]
        if x["state"] != y["state"]:
            out.append({"clean":i,"faulty":j,"changed":True})
        elif (x["value"] == y["value"] and
              clean["prompt"][sx[0]:sx[1]] == faulty["prompt"][sy[0]:sy[1]]):
            out.append({"clean":i,"faulty":j,"changed":False})
    return out


def report_metadata(decision, visible, rounds):
    prompt=decision["prompt"][0]["content"]
    history=decision["visible_state"]["subtask_history"]
    slots=report_spans(history,prompt.index(history),rounds)
    by_round=dict(rounds)
    out=[]
    for step in visible:
        rnd=step["attempt"]
        for tid,report in zip(by_round[rnd],step["result"]["subtask_results"]):
            finish=report.get("finish_result") or {}
            span=slots[(rnd,tid)]
            out.append({"round":rnd,"task_id":tid,"span":list(span[:2]),
                        "status":finish.get("status","missing"),
                        "content_sha256":sha256(json.dumps(finish,sort_keys=True,
                            ensure_ascii=False).encode("utf-8")).hexdigest()})
    return out


def report_changes(clean, faulty):
    def index(row):
        return {(r["round"],r["task_id"]):r for r in row.get("reports",[])}
    a,b=index(clean),index(faulty)
    out=[]
    for k in sorted(a.keys()|b.keys()):
        x,y=a.get(k),b.get(k)
        out.append({"round":k[0],"task_id":k[1],
                    "clean_status":x["status"] if x else None,
                    "untrusted_status":y["status"] if y else None,
                    "kind":"unmatched" if not x or not y else
                    "stable" if x["content_sha256"]==y["content_sha256"] else "modified"})
    return out


def slot_changes(clean, faulty):
    """Record content changes separately from state-supervised matches.
    Unmatched observations are not automatically missing/added facts.
    """
    def index(hist):
        out=defaultdict(list)
        for i,c in enumerate(hist["claims"]):
            out[json.dumps(c.get("pair_key",c["key"]),ensure_ascii=False)].append(i)
        return out
    a,b=index(clean),index(faulty)
    result=[]
    for key in sorted(a.keys()|b.keys()):
        x,y=a.get(key,[]),b.get(key,[])
        if len(x)>1 or len(y)>1:
            continue
        i,j=(x[0] if x else None),(y[0] if y else None)
        if i is None or j is None:
            kind="unmatched"
        else:
            v,w=clean["claims"][i]["value"],faulty["claims"][j]["value"]
            kind=("missing" if v is not None and w is None else
                  "added" if v is None and w is not None else
                  "stable" if type(v) is type(w) and v==w else "modified")
        result.append({"clean":i,"faulty":j,"kind":kind})
    return result


def export(source, output, *, seed=17, split_map=None, overwrite=False):
    source,output = Path(source),Path(output)
    audit_output(source, verify_manifest=True)
    decisions = read_jsonl(source/"decisions.jsonl")
    verify_private_context(source,decisions=decisions)
    cases = {r["case_id"]:r for r in read_jsonl(source/"cases.jsonl")}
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
    by_scenario = defaultdict(Counter)
    scenario_by_decision = {}
    for d in decisions:
        if d["source"] == "untrusted":
            scenario = cases[d["case_id"]]["untrusted"].get("observable_scenario") or {}
            key = scenario.get("scenario_id")
            scenario_by_decision[d["decision_id"]] = key if key in ("I1","I2","I3","II1","II2","II3") else "unknown"
    for d in decisions:
        if d["decision_round"] <= 1 or d["generation_mode"] not in REVIEWED:
            stats["excluded_decisions"] += 1
            if d["decision_id"] in pair_ids:
                rows[d["decision_id"]] = (d["scene_id"], {"decision_id":d["decision_id"],
                    "prompt":d["prompt"][0]["content"],"claims":[],"relations":[],"reports":[]})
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
        row = encode(d,snapshot,rounds,local,keep_empty=d["decision_id"] in pair_ids)
        stats.update(local)
        by_source[d["source"]].update(local)
        by_split[mapping[sid]].update(local)
        if d["source"] == "untrusted":
            by_scenario[scenario_by_decision[d["decision_id"]]].update(local)
        if row:
            row["reports"] = report_metadata(d,visible,rounds)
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
            changes = slot_changes(clean,faulty)
            reports = report_changes(clean,faulty)
            scenario = scenario_by_decision[b]
            sc = by_scenario[scenario]
            sc["pairs"] += 1
            sc["pairs_with_matches"] += bool(matches)
            sc["pairs_with_revision"] += any(m["changed"] for m in matches)
            sc["changed_matches"] += sum(m["changed"] for m in matches)
            sc["invariant_matches"] += sum(not m["changed"] for m in matches)
            sc["pairs_without_supervision"] += not bool(clean["claims"] or faulty["claims"])
            for item in changes:
                sc["slot_"+item["kind"]] += 1
            for item in changes:
                stats["slot_"+item["kind"]] += 1
            for item in reports:
                stats["report_"+item["kind"]] += 1
            stats["pairs"] += 1
            stats["pairs_with_empty_clean"] += not bool(clean["claims"])
            stats["pairs_with_empty_untrusted"] += not bool(faulty["claims"])
            stats["pairs_without_supervision"] += not bool(clean["claims"] or faulty["claims"])
            stats["changed_matches"] += sum(m["changed"] for m in matches)
            stats["invariant_matches"] += sum(not m["changed"] for m in matches)
            stats["pairs_with_matches"] += bool(matches)
            stats["pairs_with_revision"] += any(m["changed"] for m in matches)
            for name, count in (("pairs", 1), ("changed_matches", sum(m["changed"] for m in matches)),
                                ("invariant_matches", sum(not m["changed"] for m in matches))):
                by_split[mapping[sid]][name] += count
            out[mapping[sid]].append({"schema":SCHEMA,"scene_id":sid,
                "histories":[clean,faulty],"weights":[1/len(bs),1.0],"matches":matches,
                "pair_id":pair_by_fault[b]["pair_id"],"observable_scenario":scenario,
                "slot_changes":changes,"report_changes":reports})
    for did,(sid,row) in rows.items():
        if did not in paired:
            out[mapping[sid]].append({"schema":SCHEMA,"scene_id":sid,
                "histories":[row],"weights":[1.0],"matches":[]})
    if any(not out[k] for k in ("train","val","test")):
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
               "coverage_by_scenario":{k:dict(v) for k,v in sorted(by_scenario.items())},
               "state_alignment_rates":{s: (stats["raw_state_"+s]-stats["masked_state_"+s])/stats["raw_state_"+s]
                   if stats["raw_state_"+s] else None for s in STATES},
               "missing_state_support_by_split":{k:[s for s in STATES if not v["state_"+s]]
                   for k,v in by_split.items()},
               "claim_alignment_rate":stats["aligned_claims"]/max(1,stats["raw_claims"])}
    for name,obj in (("splits.json",split),("summary.json",summary)):
        (output/name).write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir",default="environment/data/unified")
    p.add_argument("--output-dir",required=True)
    p.add_argument("--split-map")
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--overwrite",action="store_true")
    a=p.parse_args()
    export(a.source_dir,a.output_dir,seed=a.seed,split_map=a.split_map,overwrite=a.overwrite)


if __name__ == "__main__":
    main()
