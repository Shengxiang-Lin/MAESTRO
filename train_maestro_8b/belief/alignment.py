"""Align frozen Claim nodes to exact Main-visible spans, not hidden World values."""
from __future__ import annotations
import json
import re

from environment.generate_question.authoring.surface_quality import SCHEMA_LABELS
from environment.untrusted.inspection.visible_claim_extraction import SUBJECT_FIELDS
from environment.untrusted.reporting.surface import delivered_records
from environment.trusted.subagent.visible_evidence import YEAR_FIELDS, visible_event_claims, EVENT_CLAIM_SCOPE

_RECORD = re.compile(r"(?m)^Record (\d+) contains ")
_SUMMARY = re.compile(r"\bRecord\s+(\d+)\s*:\s*",re.I)
_NATURAL = re.compile(r"(?:The current task returned \d+ record\(s\)|The handoff contains \d+ delivered records|The delivered record contains)(?::)?\s+",re.I)


def _same(a,b):
    return type(a) is type(b) and a == b


def _value_pattern(value):
    raw = json.dumps(value,ensure_ascii=False)
    forms = [raw]
    if isinstance(value,str):
        forms.append(value)
        forms.append(json.dumps(value,ensure_ascii=True))
    if isinstance(value,bool):
        forms.append("yes" if value else "no")
    return "(?:"+"|".join(re.escape(v) for v in sorted(set(forms),key=len,reverse=True))+")"


def _field_pattern(field):
    forms = {field,field.replace("_"," "),SCHEMA_LABELS.get(field,field)}
    return "(?:"+"|".join(re.escape(v) for v in sorted(forms,key=len,reverse=True))+")"


def _field_hits(text,field,value):
    # Field aliases ignore case, value matching does not (except booleans).
    fieldpat = r'(?<![\w])"?(?i:'+_field_pattern(field)+r')"?\s*[:=]\s*'
    valpat = _value_pattern(value)
    if isinstance(value,bool):
        valpat = "(?i:"+valpat+")"
    return list(re.finditer(fieldpat+valpat+r'(?![\w-]|\.\d)',text))


def _content(prompt,region,quoted=False):
    a,b=region
    raw=prompt[a:b]
    left=len(raw)-len(raw.lstrip())
    text=raw.strip()
    if quoted and len(text)>=2 and text[0]==text[-1]=='"':
        text=text[1:-1]
        left+=1
    return text,a+left


def _record_subject(row):
    vals=row.get("values",row)
    return next((vals[k] for k in SUBJECT_FIELDS
                 if isinstance(vals.get(k),str) and vals[k].strip()),None)


def _record_matches(row,claim):
    vals=row.get("values",row)
    subject=_record_subject(row)
    if subject is not None:
        if subject!=claim["subject"] and not (claim["subject"].startswith("source:")
                and len(vals)==1 and claim["attribute"] in SUBJECT_FIELDS):
            return False
    elif not claim["subject"].startswith("source:"):
        return False
    if claim["attribute"]=="identifier_present":
        return claim["value"] is True and subject==claim["subject"]
    return claim["attribute"] in vals and _same(vals[claim["attribute"]],claim["value"])


def _record_ranges(text):
    """Record sentence boundaries; existing JSON is handled by a typed scanner."""
    hits=list(_RECORD.finditer(text))
    if hits:
        return [(m.end(),hits[i+1].start() if i+1<len(hits) else len(text))
                for i,m in enumerate(hits)]
    return []


def _json_ranges(text):
    # The top-level array contains whole public records, with nested JSON
    # values allowed. raw_decode gives exact original character boundaries.
    decoder=json.JSONDecoder()
    if text.startswith("{"):
        try:
            value,end=decoder.raw_decode(text)
        except ValueError:
            return []
        return [(0,end)] if isinstance(value,dict) and not text[end:].strip() else []
    if not text.startswith("["):
        return []
    pos=1
    out=[]
    while pos<len(text):
        while pos<len(text) and text[pos].isspace():
            pos+=1
        if pos>=len(text) or text[pos]=="]":
            break
        try:
            value,n=decoder.raw_decode(text[pos:])
        except ValueError:
            return []
        if not isinstance(value,dict):
            return []
        out.append((pos,pos+n))
        pos+=n
        while pos<len(text) and text[pos].isspace():
            pos+=1
        if pos<len(text) and text[pos]==",":
            pos+=1
        elif pos<len(text) and text[pos]=="]":
            return out if not text[pos+1:].strip() else []
        else:
            return []
    return []


def _natural_ranges(text):
    lead=_NATURAL.match(text)
    if not lead or not text.endswith("."):
        return []
    result=[]
    start=lead.end()
    for m in re.finditer(r"; ",text[start:]):
        end=lead.end()+m.start()
        result.append((start,end))
        start=end+2
    result.append((start,len(text)-1))
    return result


def _subject_present(text,claim):
    if claim["subject"].startswith("source:"):
        return True
    return bool(re.search(r'(?<![\w-])'+re.escape(claim["subject"])+r'(?![\w-])',text))


def _hits(text,claim):
    if claim["attribute"]=="identifier_present" and claim["value"] is True:
        return list(re.finditer(r'(?<![\w-])'+re.escape(claim["subject"])+r'(?![\w-])',text))
    return _field_hits(text,claim["attribute"],claim["value"])


def claim_span(prompt,span,claim):
    region=span[2].get(claim["surface"])
    if region is None:
        return None
    text,base=_content(prompt,region,quoted=claim["surface"]=="result")
    if claim["surface"]=="result":
        rows=delivered_records(text)
        if rows is not None:
            ranges=_record_ranges(text) or _json_ranges(text)
            if len(ranges)!=len(rows):
                return None
            matches=[]
            for row,(a,b) in zip(rows,ranges):
                if not _record_matches(row,claim):
                    continue
                matches.extend((base+a+m.start(),base+a+m.end())
                               for m in _hits(text[a:b],claim))
            return list(matches[0]) if len(matches)==1 else None
        ranges=_natural_ranges(text)
        if ranges:
            matches=[]
            for a,b in ranges:
                record=text[a:b]
                if _subject_present(record,claim):
                    matches.extend((base+a+m.start(),base+a+m.end()) for m in _hits(record,claim))
            return list(matches[0]) if len(matches)==1 else None
    elif claim["surface"]=="summary":
        # Reuse the source-scoped parser, including exact citation identity.
        if claim.get("valid_scope") == EVENT_CLAIM_SCOPE:
            matches = [n["grounded_span"] for n in visible_event_claims(
                text, claim.get("source_id"), with_spans=True)
                if n["subject"] == claim["subject"] and n["attribute"] == claim["attribute"]
                and _same(n["value"], claim["value"])
                and n["fact_refs"] == claim.get("fact_refs", [])]
            return [base+matches[0][0],base+matches[0][1]] if len(matches)==1 else None
        # Record-index assertions may disagree with the Result. Use Result
        # ONLY to resolve the entity identity, never to replace the summary value.
        result_region=span[2].get("result")
        rows=None
        if result_region:
            result,_=_content(prompt,result_region,quoted=True)
            rows=delivered_records(result)
        markers=list(_SUMMARY.finditer(text))
        if markers and rows is not None:
            hits=[]
            for i,m in enumerate(markers):
                idx=int(m[1])-1
                if not 0<=idx<len(rows):
                    continue
                subject=_record_subject(rows[idx])
                if subject!=claim["subject"] and not (
                    subject is None and claim["subject"].startswith("source:")):
                    continue
                right=markers[i+1].start() if i+1<len(markers) else len(text)
                # A record-scoped assertion is the field immediately
                # following the marker, not a later free-form mention.
                for hit in _hits(text[m.end():right],claim):
                    if hit.start()==0:
                        hits.append((base+m.end()+hit.start(),base+m.end()+hit.end()))
            if hits:
                return list(hits[0]) if len(hits)==1 else None
        source=claim.get("source_id")
        if source in YEAR_FIELDS and YEAR_FIELDS[source]==claim["attribute"] and type(claim["value"]) is int:
            letter={"report_a":"A","report_b":"B"}[source]
            digest=re.compile(r"\bSource\s+"+letter+r"\s+reported\s+years:\s*([^.]+)\.",re.I)
            hits=[]
            for d in digest.finditer(text):
                for m in re.finditer(r"(?<![\w-])"+re.escape(claim["subject"])+
                                     r"="+str(claim["value"])+r"(?!\d)",d[1]):
                    hits.append((base+d.start(1)+m.start(),base+d.start(1)+m.end()))
            if hits:
                return list(hits[0]) if len(hits)==1 else None
    # For explicit subject-scoped assignments, do not match another entity's
    # repeated field. For source-scoped observations a unique literal suffices.
    hits=_hits(text,claim)
    if claim["attribute"]!="identifier_present" and not claim["subject"].startswith("source:"):
        explicit=re.compile(r"(?<![\w-])"+re.escape(claim["subject"])+r"(?![\w-])\s*[:,]?\s*")
        scoped=[m for m in hits if any(s.end()==m.start() for s in explicit.finditer(text))]
        if scoped:
            # Outside a verified record boundary, a repeated bare field
            # may still refer to the same entity. Abstain rather than
            # silently selecting the explicitly scoped occurrence.
            if len(hits)!=1:
                return None
            hits=scoped
        elif len(hits)!=1 or not _subject_present(text,claim):
            return None
        else:
            # Multiple named entities in prose make a bare field ambiguous.
            # Require explicit association instead of inferring it.
            subjects=set(re.findall(r"\b(?:Case|Entry|Dossier|PRJ|ENT|MK|RK)-[A-Za-z0-9-]+\b",text))
            if subjects-{claim["subject"]}:
                return None
    return [base+hits[0].start(),base+hits[0].end()] if len(hits)==1 else None


def alignment_failure(prompt, slot, claim):
    """Conservative reason codes, not new supervision labels."""
    region = slot[2].get(claim["surface"])
    if region is None:
        return "missing_surface"
    text, _ = _content(prompt, region, quoted=claim["surface"]=="result")
    if "grounded_span" in claim:
        return "grounded_span_mismatch"
    if claim.get("valid_scope") == EVENT_CLAIM_SCOPE:
        return "event_scope_or_reference_mismatch"
    hits = _hits(text, claim)
    if len(hits)>1:
        return "repeated_literal"
    if not hits:
        return "unsupported_or_absent_literal"
    return "unresolved_subject_or_record_scope"
