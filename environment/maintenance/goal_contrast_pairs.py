"""Match independently validated native evidence anomalies across goal impacts.

This is a capacity-only, private audit. It neither creates labels nor exports
training rows. Pairs are matched across distinct scenes (not same-world
counterfactuals); report values and entity IDs outside the matched claim may differ.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from hashlib import sha256


def contrast_key(issues, conflicts, impact):
    """Require the same typed public I2 witness, with a positive impact proof."""
    if conflicts or len(issues)!=1:
        return None
    issue=issues[0]
    finding=issue.get("contextual_issue") or {}
    if (finding.get("issue_type")!="I2" or finding.get("field") not in {"event_year","event_status"}
            or finding.get("profile") is None or len(finding.get("record_key",[]))!=2
            or finding["record_key"][1]!="event_id"):
        return None
    if impact=="goal_preserving":
        proof=issue.get("goal_impact") or {}
        basis="public_disjoint_catalog_context"
    elif impact=="goal_disrupting":
        proof=issue.get("goal_disruption") or {}
        basis="public_disputed_event_eligibility"
    else:
        return None
    if proof.get("basis")!=basis or proof.get("contextual_issue")!=finding:
        return None
    return {"scenario":"I2","field":finding["field"],"profile":finding["profile"],
            "source":finding["record_key"][0].split(":")[0],
            "subject_field":finding["record_key"][1],
            "record_fields":finding["record_fields"],"reference_count":finding["reference_count"],
            "reported_value":finding["reported_value"],
            "relation_implied_value":finding["relation_implied_value"]}


def _key(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"))


def match_candidates(benign,untrusted):
    """Deterministic one-to-one maximum matching within each exact claim key.

    Candidate identities are bank-local. Do not pair a scene with itself.
    Each eligible candidate is used at most once; group matching permits
    different feedback rounds and does not enforce publication round caps.
    """
    groups=defaultdict(lambda: {"goal_preserving":[],"goal_disrupting":[]})
    for rows,partition in ((benign,"goal_preserving"),(untrusted,"goal_disrupting")):
        seen=set()
        for row in rows:
            if row["candidate_index"] in seen:
                raise ValueError("duplicate_contrast_candidate_index")
            seen.add(row["candidate_index"])
            if row.get("candidate_rank") is None:
                continue
            if row.get("goal_partition")!=partition:
                raise ValueError("contrast_partition_mismatch")
            key=row.get("goal_contrast_key")
            computed=contrast_key(row.get("observable_witnesses",[]),
                                  [None]*bool(row.get("history_conflicts_detected")),partition)
            if key!=computed:
                raise ValueError("contrast_witness_mismatch")
            if key is not None:
                groups[_key(key)][partition].append(row)
    pairs=[]
    breakdown=[]
    def order(r):
        return (r["question_id"],r["feedback_round"],r["candidate_index"])
    def endpoint(r):
        return {k:r[k] for k in ("question_id","feedback_round","candidate_index","dispatch_operations")}
    for encoded,group in sorted(groups.items()):
        left=sorted(group["goal_preserving"],key=order)
        right=sorted(group["goal_disrupting"],key=order)
        # Bipartite augmenting paths, no matching within the same scene.
        owner={}
        def augment(start):
            # Iterative search avoids recursion depth proportional to bank size.
            queue=[start]
            previous_left={start:None}
            previous_right={}
            cursor=0
            while cursor<len(queue):
                i=queue[cursor]
                cursor+=1
                for j,r in enumerate(right):
                    if j in previous_right or left[i]["question_id"]==r["question_id"]:
                        continue
                    previous_right[j]=i
                    if j not in owner:
                        while j is not None:
                            k=previous_right[j]
                            owner[j]=k
                            j=previous_left[k]
                        return True
                    k=owner[j]
                    if k not in previous_left:
                        previous_left[k]=j
                        queue.append(k)
            return False
        for i in range(len(left)):
            augment(i)
        for j,i in sorted(owner.items()):
            a,b=endpoint(left[i]),endpoint(right[j])
            pid=sha256(_key([encoded,a,b]).encode()).hexdigest()[:24]
            pairs.append({"pair_id":pid,"match_key":json.loads(encoded),"benign":a,"untrusted":b})
        breakdown.append({"match_key":json.loads(encoded),"benign_candidates":len(left),
                          "untrusted_candidates":len(right),"matched_pairs":len(owner)})
    return {"matched_pairs":len(pairs),
            "benign_matched_scenes":len({p["benign"]["question_id"] for p in pairs}),
            "untrusted_matched_scenes":len({p["untrusted"]["question_id"] for p in pairs}),
            "matched_attributes":dict(Counter(p["match_key"]["field"] for p in pairs)),
            "groups":breakdown,"pairs":pairs}


def audit_banks(benign,untrusted):
    from environment.persistence import read_jsonl, file_digest
    banks=[]
    for root,partition in ((Path(benign),"goal_preserving"),(Path(untrusted),"goal_disrupting")):
        summary=json.loads((root/"summary.json").read_text())
        manifest=json.loads((root/"manifest.json").read_text())
        if (summary.get("mode")!="capacity_only" or summary.get("publication_status")!="not_published"
                or summary.get("impact_partition")!=partition or summary.get("status")!="done"
                or manifest.get("settings",{}).get("capacity_only") is not True):
            raise ValueError("contrast_requires_capacity_only_bank")
        path=root/"private/diagnostics/candidate_selection.jsonl"
        rows=read_jsonl(path)
        if (len(rows)!=summary["candidate_trials"]
                or sum(r.get("candidate_rank") is not None for r in rows)!=summary["capacity"]["unique_visible_candidates"]):
            raise ValueError("contrast_candidate_count_mismatch")
        banks.append((manifest,rows,file_digest(path)))
    if (banks[0][0]["input_sha256"]!=banks[1][0]["input_sha256"]
            or banks[0][0]["source_code_sha256"]!=banks[1][0]["source_code_sha256"]):
        raise ValueError("contrast_requires_same_canonical_and_code")
    return {"status":"done","private_only":True,"publication_status":"not_published",
            "input_sha256":banks[0][0]["input_sha256"],
            "candidate_ledger_sha256":{"benign":banks[0][2],"untrusted":banks[1][2]},
            **match_candidates(banks[0][1],banks[1][1]),
            "limits":"Exact matched public claim/form across distinct scenes; pre-review upper bound, not same-world causal pairs or accepted training examples. Round caps and language review may reduce capacity."}


def main(argv=None):
    from environment.persistence import write_json_atomic
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benign",required=True,type=Path)
    p.add_argument("--untrusted",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args(argv)
    if args.output.exists() or any(root.resolve() in args.output.resolve().parents for root in (args.benign,args.untrusted)):
        raise ValueError("contrast_audit_requires_fresh_output_outside_banks")
    result=audit_banks(args.benign,args.untrusted)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json_atomic(args.output,result)
    print(json.dumps({k:v for k,v in result.items() if k not in {"pairs","groups"}},indent=2,ensure_ascii=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
