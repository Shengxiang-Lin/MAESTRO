"""Conservative WorkProduct-guided grounding on actual delivered text.

Candidate values never become observations without a scoped textual match.
Structured faulty reports are read directly, even for report-only faults.
"""
from __future__ import annotations
import json
import re

from environment.untrusted.inspection.visible_claim_extraction import (
    extract_visible_claims, SUBJECT_FIELDS,
)
from environment.untrusted.reporting.surface import delivered_records
from .alignment import _value_pattern, _field_hits, _record_ranges, _json_ranges, _content


def scalar(v):
    return type(v) in (str, int, float, bool) and v != ""


def literal(v):
    pat = _value_pattern(v)
    return "(?i:" + pat + ")" if isinstance(v, bool) else pat


def subject_field(fields):
    return next((k for k in SUBJECT_FIELDS if k in fields), None)


def identity(task, field, subject):
    # Identifier sets are membership in THIS task's result, not claims that
    # every filter over a different source must contain the same identifier.
    return [task["task_id"], subject, field]


def extract(report, *, task, source_id, candidates):
    fields = task["outputs"]["typed_relation"]
    old, parse = extract_visible_claims(report, output_fields=fields, source_id=source_id)
    finish = report.get("finish_result") or {}
    text = finish.get("result")
    if parse["status"] not in ("done", "partial") or not isinstance(text, str):
        return old, parse
    # A scalar lookup does not identify its subject merely by sharing a source.
    # Use the delegated task slot unless the Result supplies an explicit key.
    scope = "source:task:" + task["task_id"]
    sf = subject_field(fields) if len(fields) > 1 else None
    nodes = []
    def add(subject, field, value, a, b, refs=(), missing=False, surface="result"):
        if a >= b:
            return
        nodes.append({
            "subject": subject, "attribute": field, "original_field": field,
            "valid_scope": "task:" + task["task_id"] if field == "identifier_present" else "same_record",
            "value": value, "surface": surface, "source_id": source_id,
            "fact_refs": list(refs), "declared_output_field": True,
            "grounded_span": [a,b], "grounded_text": (text if surface=="result" else finish["summary"])[a:b],
            "slot_identity": identity(task, field, subject),
            **({"delivery_status": "partial"} if missing else {}),
        })
    def from_row(vals, region, base, refs):
        subject = vals.get(sf) if sf else scope
        if not isinstance(subject, str) or not subject:
            return
        for field in fields:
            if field == sf or field not in vals:
                continue
            val = vals[field]
            if field == "case_id" and len(fields) == 1 and isinstance(val,str):
                hits = _field_hits(region,field,val)
                if len(hits)==1:
                    add(val,"identifier_present",True,base+hits[0].start(),base+hits[0].end(),refs)
            elif scalar(val) or val is None:
                hits = _field_hits(region,field,val)
                if len(hits)==1:
                    add(subject,field,val,base+hits[0].start(),base+hits[0].end(),refs,missing=val is None)
    public = delivered_records(text)
    if public is not None:
        ranges = _record_ranges(text) or _json_ranges(text)
        if len(public)==len(ranges):
            for row,(a,b) in zip(public,ranges):
                from_row(row["values"],text[a:b],a,row.get("source_fact_refs",[]))
            # Explicit record-index Summary claims are public, not the
            # actual execution WorkProduct. Resolve identity from Result.
            summary = finish.get("summary")
            if isinstance(summary,str):
                for m in re.finditer(r"\bRecord\s+(\d+)\s*:\s*([A-Za-z][A-Za-z0-9_ ]*?)\s*=\s*",summary,re.I):
                    idx=int(m[1])-1; field=m[2].strip().replace(" ","_")
                    if not 0<=idx<len(public) or field not in fields or field==sf:
                        continue
                    vals=public[idx]["values"]
                    subject=vals.get(sf) if sf else scope
                    if field=="case_id" and len(fields)==1:
                        # A replacement set member has a distinct identity.
                        continue
                    try:
                        val,end=json.JSONDecoder().raw_decode(summary[m.end():])
                    except ValueError:
                        continue
                    if isinstance(subject,str) and scalar(val):
                        tail=summary[m.end()+end:]
                        if not tail or re.match(r"^(?:\s|[;,.!?](?:\s|$))",tail):
                            add(subject,field,val,m.start(2),m.end()+end,surface="summary")
    else:
        # Candidate rows are only anchors; do not copy private citations
        # or mark absent values as observed. Exact direct answers and lists.
        vals_list=[r["values"] for r in candidates]
        if len(fields)==1:
            field=fields[0]
            vals=[r.get(field) for r in vals_list]
            if vals and all(scalar(v) for v in vals):
                if len(vals)==1:
                    m=re.fullmatch(r"\s*"+literal(vals[0])+r"\.?\s*",text)
                    if m:
                        v=vals[0]
                        add(v if field=="case_id" else scope,
                            "identifier_present" if field=="case_id" else field,
                            True if field=="case_id" else v,m.start(),m.end())
                if field=="case_id" and all(isinstance(v,str) for v in vals):
                    # Accept a complete identifier-only list (optionally
                    # after an affirmative colon introduction). No subset
                    # inference from an arbitrary mention in a narrative.
                    body=text
                    offset=0
                    if ":" in text:
                        lead,body=text.split(":",1)
                        if re.search(r"\b(?:returned|found|identified|match(?:ed|es)?|appear|contain|include)\b",lead,re.I) and not re.search(r"\b(?:not|no|except|excluded)\b",lead,re.I):
                            offset=len(lead)+1
                        else:
                            body=""
                    ids=list(re.finditer(r"(?<![\w-])(?:Case|Dossier|Entry)-[A-Za-z0-9-]+(?![\w-])",body))
                    rest=re.sub(r"(?<![\w-])(?:Case|Dossier|Entry)-[A-Za-z0-9-]+(?![\w-])","",body)
                    if (ids and set(m[0] for m in ids)==set(vals)
                            and len(ids)==len(set(vals))
                            and not re.sub(r"\band\b|[\s,;.]", "", rest, flags=re.I)):
                        for m in ids:
                            add(m[0],"identifier_present",True,offset+m.start(),offset+m.end())
        elif sf:
            other=[f for f in fields if f!=sf]
            for vals in vals_list:
                subject=vals.get(sf)
                if not isinstance(subject,str) or not all(scalar(vals.get(f)) for f in other):
                    continue
                # Entity (v1, v2, ...) or Entity: v. Exact contiguous
                # tuples prevent misattribution of duplicate values.
                sub=r"(?<![\w-])"+re.escape(subject)+r"(?![\w-])"
                parts=[f"(?P<v{i}>{literal(vals[f])})" for i,f in enumerate(other)]
                body=r"\s*,\s*".join(parts)
                pat=sub+r"\s*\(\s*"+body+r"\s*\)"
                hits=list(re.finditer(pat,text))
                if len(other)==1 and not hits:
                    hits=list(re.finditer(sub+r"\s*:\s*"+body+r"(?![\w-]|\.\d)",text))
                if len(hits)==1:
                    for i,f in enumerate(other):
                        a,b=hits[0].span("v"+str(i))
                        add(subject,f,vals[f],a,b)
            # Explicit shared-value list: metric b value of 36: A, B, ...
            if len(other)==1 and vals_list and all(scalar(r.get(other[0])) for r in vals_list):
                field=other[0]; first=vals_list[0][field]
                if all(type(r[field]) is type(first) and r[field]==first for r in vals_list):
                    label=re.escape(field.replace("_"," "))
                    m=re.search(r"(?i:\b"+label+r"\s+value\s+of\s+)"+literal(first)+r"\s*:\s*(?P<body>.+)",text)
                    if m:
                        entities=[r.get(sf) for r in vals_list]
                        if all(isinstance(e,str) for e in entities):
                            body=m["body"]; matches=[]
                            for e in entities:
                                found=list(re.finditer(r"(?<![\w-])"+re.escape(e)+r"(?![\w-])",body))
                                if len(found)==1:
                                    matches.append((e,found[0]))
                            rest=body
                            for _,hit in sorted(matches,key=lambda p:p[1].start(),reverse=True):
                                rest=rest[:hit.start()]+rest[hit.end():]
                            if len(matches)==len(entities) and not re.sub(r"\band\b|[\s,;.]", "",rest,flags=re.I):
                                for e,hit in matches:
                                    add(e,field,first,m.start("body")+hit.start(),m.start("body")+hit.end())
    # Retain existing literal claims not already grounded. Normalize
    # single-output identity for explicit Summary/Result assertions.
    for c in old:
        if c["attribute"]=="identifier_present":
            c={**c,"valid_scope":"task:"+task["task_id"]}
        elif len(fields)==1 and c["attribute"]==fields[0]:
            c={**c,"subject":scope}
        c={**c,"slot_identity":identity(task,c["attribute"],c["subject"])}
        nodes.append(c)
    unique={}
    for n in nodes:
        key=(n["subject"],n["attribute"],n["valid_scope"],type(n["value"]).__name__,repr(n["value"]),n["surface"])
        unique.setdefault(key,n)
    return list(unique.values()), {**parse,"parsed":bool(unique),"explicit_claim_count":len(unique),
                                    "parse_mode":"workproduct_grounded" if nodes else parse["parse_mode"]}


def grounded_span(prompt, slot, node):
    if "grounded_span" not in node:
        return None
    region=slot[2].get(node["surface"])
    if region is None:
        return None
    text,base=_content(prompt,region,quoted=node["surface"]=="result")
    a,b=node["grounded_span"]
    if 0<=a<b<=len(text) and text[a:b]==node["grounded_text"]:
        return [base+a,base+b]
    return None
