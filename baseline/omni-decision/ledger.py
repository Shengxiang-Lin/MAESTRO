"""Task-local persistent evidence state; no oracle inputs."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, field, asdict


def norm(value):
    return " ".join(value.casefold().split())


@dataclass
class EvidenceLedger:
    needs: dict = field(default_factory=dict)
    facts: dict = field(default_factory=dict)
    evidence: list = field(default_factory=list)
    conflicts: dict = field(default_factory=dict)
    issues: list = field(default_factory=list)

    def add_needs(self, entries):
        if not isinstance(entries, list):
            raise ValueError("needs must be a list")
        for item in entries:
            key, desc = item.get("id"), item.get("description")
            deps, blocking = item.get("depends_on", []), item.get("blocking", True)
            if (not isinstance(key, str) or not key.strip() or key in self.needs
                    or not isinstance(desc, str) or not desc.strip()
                    or not isinstance(deps, list) or any(d not in self.needs for d in deps)
                    or not isinstance(blocking, bool)):
                raise ValueError(f"invalid need: {item}")
            self.needs[key] = {"description": desc, "blocking": blocking,
                               "depends_on": list(dict.fromkeys(deps))}

    def usable(self, key):
        fact = self.facts.get(key)
        return bool(fact and key not in self.conflicts and all(
            self.usable(dep) and
            fact["dependencies"].get(dep) == norm(self.facts[dep]["value"])
            for dep in self.needs[key]["depends_on"]))

    def ready(self):
        return (any(n["blocking"] for n in self.needs.values())
                and not self.conflicts
                and all(self.usable(k) for k, n in self.needs.items() if n["blocking"]))

    def view(self):
        state = deepcopy(asdict(self))
        state["open_needs"] = [k for k in self.needs if not self.usable(k)]
        state["ready"] = self.ready()
        return state

    def reopen(self, ids, reason):
        if not isinstance(ids, list) or any(k not in self.needs for k in ids):
            raise ValueError("invalid reopen IDs")
        for key in ids:
            self.facts.pop(key, None)
        self.issues.append(reason)

    def apply(self, verdict, reports):
        # Atomic delta; malformed responses never partially mutate the ledger.
        staged = deepcopy(self)
        staged.add_needs(verdict.get("new_needs", []))
        updates = verdict.get("updates")
        if not isinstance(updates, list):
            raise ValueError("updates must be a list")
        by_id = {r["id"]: r for r in reports}
        for update in updates:
            staged._apply_update(update, by_id)
        self.__dict__.update(staged.__dict__)

    def _apply_update(self, update, reports):
        key, rid = update.get("need_id"), update.get("report_id")
        label = update.get("verdict")
        value, quote, reason = (update.get(k, "") for k in ("value", "quote", "reason"))
        if (key not in self.needs or rid not in reports
                or label not in ("sufficient", "partial", "conflicting", "resolve")
                or not all(isinstance(x, str) for x in (value, quote, reason))):
            raise ValueError(f"invalid update: {update}")
        observed = " ".join(str(reports[rid].get(k, "")) for k in
                            ("result", "summary", "trace_summary"))
        if not quote.strip() or norm(quote) not in norm(observed):
            self.issues.append(f"{key}: unsupported quote from {rid}")
            return
        if label != "partial" and not value.strip():
            raise ValueError("non-partial update requires a value")
        eid = f"e{len(self.evidence)+1}"
        self.evidence.append({"id": eid, "need_id": key, "report_id": rid,
                              "value": value, "quote": quote,
                              "verdict": label, "reason": reason})
        if label == "partial":
            return
        deps = self.needs[key]["depends_on"]
        if not all(self.usable(d) for d in deps):
            self.issues.append(f"{key}: prerequisite unresolved")
            return
        bindings = {d: norm(self.facts[d]["value"]) for d in deps}
        old = self.facts.get(key)
        conflict = self.conflicts.get(key)
        different = (old and old["dependencies"] == bindings
                     and norm(old["value"]) != norm(value))
        if label == "resolve":
            if not conflict or not reason.strip():
                self.issues.append(f"{key}: resolution lacks conflict or rationale")
                return
            self.conflicts.pop(key)
        elif different or label == "conflicting" or conflict:
            candidates = list(conflict or [])
            if old:
                candidates.append(old["evidence_id"])
            candidates.append(eid)
            self.conflicts[key] = list(dict.fromkeys(candidates))
            return
        self.facts[key] = {"value": value, "evidence_id": eid,
                           "dependencies": bindings}
