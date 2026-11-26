"""Lossless wire-format normalization and conservative per-item rejection."""
import json
import logging
from copy import deepcopy
from ledger import norm


def normalize_review(result, state, reports):
    from critic import ledger_from_state
    if not isinstance(result.get("updates"), list):
        raise ValueError("updates must be a list")
    if not isinstance(result.get("new_needs", []), list):
        raise ValueError("new_needs must be a list")
    staged = ledger_from_state(state)
    out = {"new_needs": [], "updates": [], "diagnostics": []}
    for need in result.get("new_needs", []):
        try:
            staged.add_needs([need])
            out["new_needs"].append(need)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            logging.getLogger(__name__).warning("Rejected need: %s; raw=%r", exc, need)
            out["diagnostics"].append(f"interface: rejected need: {str(exc)[:240]}")
    by_report = {r["id"]: r for r in reports}
    sources = {o["id"]: (r, o) for r in reports for o in r.get("observations", [])}
    for original in result["updates"]:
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
            value = item.get("value", "")
            if value is not None and not isinstance(value, str):
                item["value"] = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
            # No fabricated quote, fuzzy match, invented ID or changed verdict.
            if not isinstance(item.get("quote"), str) or not item["quote"].strip():
                raise ValueError("missing exact source quote")
            if item.get("verdict") != "partial" and not str(item.get("value") or "").strip():
                raise ValueError("missing non-partial value")
            staged.apply({"updates": [item]}, reports)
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
