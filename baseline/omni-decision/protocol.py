"""Lossless wire-format normalization and conservative per-item rejection."""
import json
import logging
from copy import deepcopy
from ledger import norm
from evidence_reports import source_spans


def normalize_review(result, state, reports):
    from critic import ledger_from_state
    if not isinstance(result.get("updates"), list):
        raise ValueError("updates must be a list")
    if not isinstance(result.get("new_needs", []), list):
        raise ValueError("new_needs must be a list")
    staged = ledger_from_state(state)
    out = {"new_needs": [], "need_revisions": [], "updates": [], "diagnostics": []}
    for need in result.get("new_needs", []):
        try:
            staged.add_needs([need])
            out["new_needs"].append(need)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            logging.getLogger(__name__).warning("Rejected need: %s; raw=%r", exc, need)
            out["diagnostics"].append(f"interface: rejected need: {str(exc)[:240]}")
    revisions = result.get("need_revisions", [])
    try:
        staged.revise_needs(revisions)
        out["need_revisions"] = revisions
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        out["diagnostics"].append(f"interface: rejected need revisions: {str(exc)[:240]}")
    by_report = {r["id"]: r for r in reports}
    sources = {o["id"]: (r, o) for r in reports for o in r.get("observations", [])}
    order = {key: i for i, key in enumerate(staged.needs)}
    originals = sorted(result["updates"], key=lambda item:
                       order.get(str(item.get("need_id")), len(order))
                       if isinstance(item, dict) else len(order))
    preexisting_conflicts = set(staged.conflicts)
    for original in originals:
        item = deepcopy(original)
        try:
            if not isinstance(item, dict):
                raise ValueError("update must be an object")
            rid, sid = item.get("report_id"), item.get("source_id")
            # Exact existing source IDs unambiguously identify their parent report.
            if not sid and isinstance(rid, str) and rid in sources:
                sid = item["source_id"] = rid
            if isinstance(sid, str) and sid in sources:
                item["report_id"] = sources[sid][0]["id"]
            elif not sid:
                quote = item.get("quote")
                candidates = [s for s, (r, o) in sources.items()
                              if r["id"] == rid and o.get("success")
                              and isinstance(quote, str) and quote.strip()
                              and norm(quote) in norm(o["text"])]
                if len(candidates) == 1:
                    item["source_id"] = candidates[0]
            rid, sid = item.get("report_id"), item.get("source_id")
            if rid not in by_report:
                raise ValueError("unknown report_id")
            report = by_report[rid]
            if report.get("observations"):
                if sid not in sources or sources[sid][0]["id"] != rid:
                    raise ValueError("unknown or ambiguous source_id")
                source = sources[sid][1]
                text = source["text"]
                if not source.get("success") and item.get("verdict") != "partial":
                    raise ValueError("failed observation cannot establish a fact")
            else:
                text = " ".join(str(report.get(k, "")) for k in ("result", "summary"))
            if "span_ids" in item:
                ids = item.pop("span_ids")
                spans = source_spans(text)
                if (not isinstance(ids, list) or not ids
                        or any(not isinstance(i, str) or i not in spans for i in ids)
                        or len(set(ids)) != len(ids)):
                    raise ValueError("unknown or duplicate span_id")
                positions = [int(i[1:]) for i in ids]
                if positions != list(range(positions[0], positions[0] + len(positions))):
                    raise ValueError("span_ids must be contiguous and ordered")
                item["quote"] = "".join(spans[i] for i in ids)
            # Resolve is an evidence-sufficient judgment plus a legal conflict
            # transition. Without a pre-existing conflict, treat it as sufficient;
            # a different value still opens a conflict in the reducer.
            if item.get("verdict") == "resolve" and item.get("need_id") not in preexisting_conflicts:
                if not isinstance(item.get("reason"), str) or not item["reason"].strip():
                    raise ValueError("resolution requires an evidence rationale")
                item["verdict"] = "sufficient"
            value = item.get("value", "")
            if value is not None and not isinstance(value, str):
                item["value"] = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
            # No fabricated quote, fuzzy match, invented ID or changed verdict.
            if not isinstance(item.get("quote"), str) or not item["quote"].strip():
                raise ValueError("missing exact source quote or span_ids")
            if norm(item["quote"]) not in norm(text):
                raise ValueError("unsupported source quote")
            if item.get("verdict") != "partial" and not str(item.get("value") or "").strip():
                raise ValueError("missing non-partial value")
            before = len(staged.evidence)
            staged.apply({"updates": [item]}, reports)
            if len(staged.evidence) == before:
                raise ValueError("reducer rejected source reference")
            out["updates"].append(item)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            logging.getLogger(__name__).warning("Rejected update: %s; raw=%r", exc, original)
            out["diagnostics"].append(f"interface: rejected update: {str(exc)[:240]}")
    result.clear()
    result.update(out)


def normalize_rechecks(result, ledger, candidates):
    if not isinstance(result.get("rechecks"), list):
        raise ValueError("rechecks must be a list")
    allowed = {e["id"] for e in candidates}
    by_id, rejected, diagnostics = {}, set(), []
    for item in result["rechecks"]:
        if (not isinstance(item, dict) or not isinstance(item.get("evidence_id"), str)
                or item["evidence_id"] not in allowed):
            diagnostics.append("interface: ignored unknown/ineligible pending evidence ID")
            continue
        eid = item["evidence_id"]
        if eid in by_id:
            if by_id[eid].get("verdict") != item.get("verdict"):
                rejected.add(eid)
                diagnostics.append(f"interface: contradictory duplicate recheck for {eid}")
            continue
        by_id[eid] = item
    from copy import deepcopy
    staged = deepcopy(ledger)
    valid = []
    for eid, item in by_id.items():
        if eid in rejected:
            continue
        try:
            staged.recheck({"rechecks": [item]})
            valid.append(item)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            diagnostics.append(f"interface: rejected recheck {eid}: {exc}")
    missing = allowed - {x["evidence_id"] for x in valid}
    if missing:
        diagnostics.append(f"interface: pending atoms left unverified: {sorted(missing)}")
    result.clear()
    result.update(rechecks=valid, diagnostics=diagnostics)
