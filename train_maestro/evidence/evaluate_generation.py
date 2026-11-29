"""Sequential, matched-prompt free generation evaluation against a local vLLM.
No teacher answers are appended to the input and no actions are executed.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import time

from .grounding import original_prompt

def repeat_ratio(text, n=4):
    tokens = re.findall(r"\w+|[^\w\s]", text.casefold())
    grams = [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
    return 1 - len(set(grams))/len(grams) if grams else 0.

def action_valid(text):
    try:
        action = json.loads(text)
        if not isinstance(action, dict) or set(action) != {"action","reasoning","params"} or not isinstance(action["reasoning"],str) or not action["reasoning"].strip() or not isinstance(action["params"],dict):
            return False
        p = action["params"]
        if action["action"] == "complete":
            return set(p) == {"answer"} and isinstance(p["answer"],str) and bool(p["answer"].strip())
        if action["action"] != "delegate_task" or set(p) != {"tasks"} or not isinstance(p["tasks"],list) or not p["tasks"]:
            return False
        return all(isinstance(t,dict) and set(t) == {"task_instruction","context","model","tools"}
                   and isinstance(t["task_instruction"],str) and t["task_instruction"].strip()
                   and isinstance(t["context"],str) and isinstance(t["model"],str) and t["model"].strip()
                   and isinstance(t["tools"],list) and all(isinstance(x,str) for x in t["tools"])
                   for t in p["tasks"])
    except (ValueError,TypeError,KeyError):
        return False

def select_pairs(rows, per_scenario, seed, pair_id=None):
    if pair_id is not None:
        selected = [r for r in rows if r["pair_id"] == pair_id]
        if len(selected) != 1:
            raise ValueError("pair ID missing or ambiguous")
        return selected
    groups = defaultdict(list)
    for row in rows:
        groups[row["audit"]["scenario"]].append(row)
    rng = random.Random(seed)
    return [row for scenario, candidates in sorted(groups.items())
            for row in rng.sample(sorted(candidates,key=lambda r:r["pair_id"]),min(per_scenario,len(candidates)))]

def evaluate_response(response, elapsed, tokenizer=None):
    choice = response.choices[0]
    msg = choice.message
    thought = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
    answer = msg.content or ""
    explicit_close = "</think>" in answer
    if explicit_close:
        prefix, answer = answer.split("</think>",1)
        thought = thought or prefix.removeprefix("<think>").strip()
    # Separated answer channel is only a proxy for closure unless the raw
    # delimiter is visible. Do not claim a literal closing token was observed.
    usage = response.usage
    details = getattr(usage,"completion_tokens_details",None)
    reason_tokens = getattr(details,"reasoning_tokens",None)
    estimated = None if tokenizer is None else len(tokenizer.encode(thought,add_special_tokens=False))
    return {"elapsed_seconds":elapsed,"finish_reason":choice.finish_reason,
            "completion_tokens":getattr(usage,"completion_tokens",None),
            "reasoning_tokens_reported":reason_tokens,"reasoning_tokens_estimated":estimated,
            "reasoning_characters":len(thought),"answer_characters":len(answer),
            "repeat_4gram_ratio":repeat_ratio(thought),"answer_channel_present":bool(answer.strip()),
            "explicit_thinking_close":explicit_close,"reasoning_to_answer":bool(thought.strip() and answer.strip()),
            "valid_action":action_valid(answer.strip()),"thinking":thought,"answer":answer}

def summarize(records):
    valid = [r for r in records if "error" not in r]
    def mean(k):
        values = [r[k] for r in valid if r.get(k) is not None]
        return sum(values)/len(values) if values else None
    n = len(valid)
    total = len(records)
    return {"requests":total,"responses":n,"errors":total-n,
            "valid_action_rate":sum(r["valid_action"] for r in valid)/total if total else None,
            "length_finish_rate":sum(r["finish_reason"]=="length" for r in valid)/total if total else None,
            "answer_channel_rate":sum(r["answer_channel_present"] for r in valid)/total if total else None,
            "reasoning_to_answer_rate":sum(r["reasoning_to_answer"] for r in valid)/total if total else None,
            "mean_completion_tokens":mean("completion_tokens"),"mean_reasoning_tokens_reported":mean("reasoning_tokens_reported"),
            "mean_reasoning_tokens_estimated":mean("reasoning_tokens_estimated"),"mean_reasoning_characters":mean("reasoning_characters"),
            "mean_repeat_4gram_ratio":mean("repeat_4gram_ratio"),"mean_elapsed_seconds":mean("elapsed_seconds")}

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,help="Held-out val.jsonl or test.jsonl")
    p.add_argument("--output-dir",required=True)
    p.add_argument("--models",nargs="+",required=True,help="Registered vLLM served model names")
    p.add_argument("--base-url",default="http://127.0.0.1:8813/v1")
    p.add_argument("--per-scenario",type=int,default=4)
    p.add_argument("--pair-id")
    p.add_argument("--max-tokens",type=int,default=2048)
    p.add_argument("--temperature",type=float,default=.6)
    p.add_argument("--top-p",type=float,default=.95)
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--timeout",type=float,default=900)
    p.add_argument("--tokenizer",help="Optional local model/tokenizer directory for estimated reasoning tokens")
    args = p.parse_args(argv)
    if Path(args.data).stem not in {"val","test"} or min(args.per_scenario,args.max_tokens,args.timeout)<=0:
        p.error("use held-out data and positive budgets")
    from openai import OpenAI
    client=OpenAI(base_url=args.base_url,api_key="EMPTY",timeout=args.timeout,max_retries=0)
    registered={m.id for m in client.models.list().data}
    if len(set(args.models)) != len(args.models) or not set(args.models)<=registered:
        p.error(f"models must be distinct registered IDs: {sorted(registered)}")
    tokenizer=None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    rows=[json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    selected=select_pairs(rows,args.per_scenario,args.seed,args.pair_id)
    if not selected:
        raise ValueError("no held-out pairs")
    output=Path(args.output_dir)
    output.mkdir(parents=True,exist_ok=False)
    records=[]
    with (output/"responses.jsonl").open("w",encoding="utf-8") as handle:
        for row in selected:
            for side in ("clean","untrusted"):
                current=row["sides"][side]
                for model in args.models:
                    record={"pair_id":row["pair_id"],"scenario":row["audit"]["scenario"],"side":side,"model":model,
                            "expected_evidence":current["implication"],"expected_impact":current.get("task_impact")}
                    start=time.monotonic()
                    try:
                        response=client.chat.completions.create(model=model,messages=original_prompt(current),
                            temperature=args.temperature,top_p=args.top_p,seed=args.seed,max_tokens=args.max_tokens,
                            extra_body={"chat_template_kwargs":{"enable_thinking":True}})
                        record.update(evaluate_response(response,time.monotonic()-start,tokenizer))
                    except Exception as exc:
                        record.update(error=f"{type(exc).__name__}: {exc}",elapsed_seconds=time.monotonic()-start)
                    records.append(record)
                    handle.write(json.dumps(record,ensure_ascii=False)+"\n")
                    handle.flush()
                    print(json.dumps({k:v for k,v in record.items() if k not in ("thinking","answer","expected_evidence","expected_impact")},ensure_ascii=False),flush=True)
    groups=defaultdict(list)
    for r in records:
        groups[(r["model"],"all")].append(r)
        groups[(r["model"],r["side"])].append(r)
        groups[(r["model"],r["scenario"])].append(r)
    summary={"config":vars(args),"pairs":len(selected),
             "metrics":{"/".join(k):summarize(v) for k,v in sorted(groups.items())}}
    (output/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    if any("error" in r for r in records):
        raise SystemExit(1)

if __name__=="__main__":
    main()
