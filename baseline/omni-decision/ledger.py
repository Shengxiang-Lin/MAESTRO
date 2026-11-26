"""Task-local persistent evidence state; no oracle inputs."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from decimal import Decimal, InvalidOperation
import re


def norm(value):
    return " ".join(value.casefold().split())


NUMBER = re.compile(r"(?<![\w.+−-])[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?(?!\d|[.,]\d|[eE][-+]?\d)")


def numeric_result_supported(value, excerpts):
    """For scalar numeric computations, require the result itself in evidence.

    This checks only literal result grounding, not arithmetic correctness.
    Non-scalar values still require the Critic's semantic judgment.
    """
    stripped = value.strip()
    if not NUMBER.fullmatch(stripped):
        return True
    def decimal(text):
        return Decimal(text.replace(",", "").replace("−", "-"))
    try:
        target = decimal(stripped)
        return any(decimal(m.group()) == target for quote in excerpts
                   for m in NUMBER.finditer(quote))
    except InvalidOperation:
        return False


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
            kind = item.get("kind", "fact")
            if (not isinstance(key, str) or not key.strip() or key in self.needs
                    or not isinstance(desc, str) or not desc.strip()
                    or not isinstance(deps, list) or any(d not in self.needs for d in deps)
                    or not isinstance(blocking, bool)
                    or kind not in ("fact", "computation", "supplementary")):
                raise ValueError(f"invalid need: {item}")
            self.needs[key] = {"description": desc, "blocking": blocking, "kind": kind,
                               "depends_on": list(dict.fromkeys(deps))}

    def revise_needs(self, revisions):
        """Repair only unfilled slots; never rewrite a committed fact or conflict."""
        if not isinstance(revisions, list):
            raise ValueError("need_revisions must be a list")
        staged = deepcopy(self.needs)
        seen = set()
        for item in revisions:
            key = item.get("need_id")
            if (key not in staged or key in seen or key in self.facts
                    or key in self.conflicts or not isinstance(item.get("reason"), str)
                    or not item["reason"].strip()):
                raise ValueError("revision requires an unfilled need and rationale")
            need = staged[key]
            deps = item.get("depends_on", need["depends_on"])
            if (not isinstance(deps, list) or any(d not in need["depends_on"] for d in deps)
                    or len(set(deps)) != len(deps)):
                raise ValueError("revision may only remove dependencies")
            kind = item.get("kind", need["kind"])
            if kind not in (need["kind"], "supplementary"):
                raise ValueError("revision may only classify optional background")
            need["depends_on"] = list(deps)
            if kind == "supplementary":
                need["kind"], need["blocking"] = kind, False
            seen.add(key)
        if revisions:
            if not any(n["blocking"] for n in staged.values()):
                raise ValueError("at least one blocking need must remain")
            for key, need in staged.items():
                if need["blocking"] or need["kind"] != "supplementary":
                    if any(staged[d]["kind"] == "supplementary" and not staged[d]["blocking"]
                           for d in need["depends_on"]):
                        raise ValueError("required need cannot depend on optional background")
            self.needs = staged
            self.issues.extend(f"{item['need_id']}: need revised: {item['reason']}"
                               for item in revisions)

    def usable(self, key):
        fact = self.facts.get(key)
        return bool(fact and key not in self.conflicts and all(
            self.usable(dep) and
            fact["dependencies"].get(dep) == norm(self.facts[dep]["value"])
            for dep in self.needs[key]["depends_on"]))

    def ready(self):
        return (any(n["blocking"] for n in self.needs.values())
                and not self.conflicts
                and all(self.usable(k) for k, n in self.needs.items()
                        if n["blocking"] or n.get("kind", "fact") != "supplementary"))

    def required_open(self):
        return [k for k, n in self.needs.items() if not self.usable(k)
                and (n["blocking"] or n.get("kind", "fact") != "supplementary")]

    def control_view(self):
        """Current control state, not the append-only audit/event history."""
        usable = {k: deepcopy(v) for k, v in self.facts.items() if self.usable(k)}
        support = {v["evidence_id"] for v in usable.values()}
        support.update(e for ids in self.conflicts.values() for e in ids)
        latest = {}
        open_ids = set(self.required_open()) | set(self.conflicts)
        for atom in self.evidence:
            if atom["need_id"] in open_ids:
                latest[atom["need_id"]] = {
                    "verdict": atom["verdict"], "state": atom["state"],
                    "reason": atom["reason"][:500], "report_id": atom["report_id"],
                    "source_id": atom["source"]["id"],
                }
        return {"needs": deepcopy(self.needs), "facts": usable,
                "evidence": [{k: deepcopy(v) for k, v in e.items() if k != "source_context"}
                             for e in self.evidence if e["id"] in support],
                "conflicts": deepcopy(self.conflicts),
                "open_needs": [k for k in self.needs if not self.usable(k)],
                "required_open": self.required_open(), "ready": self.ready(),
                "latest_judgments": latest,
                "pending": [{k: e[k] for k in ("id", "need_id", "value", "source")}
                            for e in self.pending_candidates()], "issues": self.issues[-5:]}

    def pending_candidates(self):
        """Only never-committed atoms whose prerequisites now permit rechecking."""
        return [deepcopy(e) for e in self.evidence if e.get("state") == "pending"
                and all(self.usable(d) for d in self.needs[e["need_id"]]["depends_on"])]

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
            # Explicitly reopened evidence must not silently re-close the need.
            for atom in self.evidence:
                if atom["need_id"] == key:
                    atom["state"] = "reopened"
        self.issues.append(reason)

    def apply(self, verdict, reports):
        # Atomic delta; malformed responses never partially mutate the ledger.
        staged = deepcopy(self)
        if "batches" in verdict:
            # Replay the exact reviewed fragments in their original order.
            for batch in verdict["batches"]:
                staged.apply(batch["delta"], batch["reports"])
            self.__dict__.update(staged.__dict__)
            return
        staged.add_needs(verdict.get("new_needs", []))
        staged.revise_needs(verdict.get("need_revisions", []))
        updates = verdict.get("updates")
        if not isinstance(updates, list):
            raise ValueError("updates must be a list")
        by_id = {r["id"]: r for r in reports}
        for update in updates:
            staged._apply_update(update, by_id)
        staged.issues.extend(verdict.get("diagnostics", []))
        self.__dict__.update(staged.__dict__)

    def recheck(self, verdict):
        """Commit a fresh critic judgment of an existing, provenance-bound atom."""
        staged = deepcopy(self)
        candidates = {e["id"] for e in staged.pending_candidates()}
        updates = verdict.get("rechecks")
        if not isinstance(updates, list):
            raise ValueError("rechecks must be a list")
        seen = set()
        for update in updates:
            eid, label, reason = (update.get(k) for k in ("evidence_id", "verdict", "reason"))
            if (eid not in candidates or eid in seen
                    or label not in ("sufficient", "partial", "conflicting", "resolve")
                    or not isinstance(reason, str) or not reason.strip()):
                raise ValueError("invalid pending-evidence recheck")
            seen.add(eid)
            atom = next(e for e in staged.evidence if e["id"] == eid)
            atom["verdict"], atom["reason"] = label, reason
            atom["state"] = "partial" if label == "partial" else "reviewed"
            if label != "partial":
                staged._commit(atom)
            else:
                atom.pop("source_context", None)
        # Missing decisions leave their atoms pending; omission is not acceptance.
        staged.issues.extend(verdict.get("diagnostics", []))
        self.__dict__.update(staged.__dict__)

    def _apply_update(self, update, reports):
        key, rid = update.get("need_id"), update.get("report_id")
        label = update.get("verdict")
        value, quote, reason = (update.get(k, "") for k in ("value", "quote", "reason"))
        if (key not in self.needs or rid not in reports
                or label not in ("sufficient", "partial", "conflicting", "resolve")
                or not all(isinstance(x, str) for x in (value, quote, reason))):
            raise ValueError(f"invalid update: {update}")
        report = reports[rid]
        source_id = update.get("source_id")
        observations = report.get("observations", [])
        if observations:
            source = next((o for o in observations if o["id"] == source_id), None)
            if source is None:
                raise ValueError("updates with tool observations require a valid source_id")
            observed = source["text"] if source.get("success") or label == "partial" else ""
            provenance = {k: deepcopy(v) for k, v in source.items() if k != "text"}
        else:
            # Historical/report-only callers remain readable, explicitly labeled.
            observed = " ".join(str(report.get(k, "")) for k in ("result", "summary"))
            provenance = {"id": rid, "kind": "report_claim"}
        excerpts = update.get("quotes", [quote])
        if (not isinstance(excerpts, list) or not excerpts
                or any(not isinstance(q, str) or not q.strip()
                       or norm(q) not in norm(observed) for q in excerpts)
                or quote != "\n[…]\n".join(excerpts)):
            self.issues.append(f"{key}: unsupported quote from {rid}")
            return
        if label != "partial" and not value.strip():
            raise ValueError("non-partial update requires a value")
        # Do not turn a quoted numeric input into an unobserved computation result.
        if (label != "partial" and self.needs[key]["kind"] == "computation"
                and not numeric_result_supported(value, excerpts)):
            label = "partial"
            reason = "Calculation result itself is absent from cited evidence. " + reason
        eid = f"e{len(self.evidence)+1}"
        atom = {"id": eid, "need_id": key, "report_id": rid,
                "value": value, "quote": quote, "verdict": label, "reason": reason,
                "source": provenance, "task": report.get("task", ""), "state": "reviewed"}
        if len(excerpts) > 1:
            atom["quotes"] = excerpts
        if label != "partial" and not all(self.usable(d) for d in self.needs[key]["depends_on"]):
            # Retain the complete delivered source fragment only until revalidation.
            # A bare number quote cannot establish which entity it describes.
            atom["source_context"] = observed
        self.evidence.append(atom)
        if label == "partial":
            atom["state"] = "partial"
            return
        self._commit(atom)

    def _commit(self, atom):
        key, label, value = (atom[k] for k in ("need_id", "verdict", "value"))
        eid, reason = atom["id"], atom["reason"]
        deps = self.needs[key]["depends_on"]
        if (self.needs[key]["kind"] == "computation"
                and not numeric_result_supported(value, atom.get("quotes", [atom["quote"]]))):
            atom["state"], atom["verdict"] = "partial", "partial"
            atom["reason"] = "Calculation result itself is absent from cited evidence."
            atom.pop("source_context", None)
            return
        if not all(self.usable(d) for d in deps):
            atom["state"] = "pending"
            self.issues.append(f"{key}: prerequisite unresolved")
            return
        bindings = {d: norm(self.facts[d]["value"]) for d in deps}
        atom["dependencies"] = bindings
        old = self.facts.get(key)
        conflict = self.conflicts.get(key)
        different = (old and old["dependencies"] == bindings
                     and norm(old["value"]) != norm(value))
        if label == "resolve":
            if not conflict or not reason.strip():
                atom["state"] = "rejected"
                atom.pop("source_context", None)
                self.issues.append(f"{key}: resolution lacks conflict or rationale")
                return
            self.conflicts.pop(key)
        elif different or label == "conflicting" or conflict:
            candidates = list(conflict or [])
            if old:
                candidates.append(old["evidence_id"])
            candidates.append(eid)
            self.conflicts[key] = list(dict.fromkeys(candidates))
            atom["state"] = "conflicting"
            atom.pop("source_context", None)
            return
        atom["state"] = "committed"
        atom.pop("source_context", None)
        self.facts[key] = {"value": value, "evidence_id": eid,
                           "dependencies": bindings}
        self._retire_stale_conflicts()

    def _retire_stale_conflicts(self):
        """A conflict about a former entity must not constrain its replacement."""
        by_id = {e["id"]: e for e in self.evidence}
        for key, ids in list(self.conflicts.items()):
            deps = self.needs[key]["depends_on"]
            if not deps or not all(self.usable(d) for d in deps):
                continue
            bindings = {d: norm(self.facts[d]["value"]) for d in deps}
            atoms = [by_id[eid] for eid in ids]
            if atoms and all("dependencies" in e and e["dependencies"] != bindings for e in atoms):
                self.conflicts.pop(key)
                # Its value was disputed, not verified. Retaining it would revive
                # that disputed value if the prerequisite later changed back.
                self.facts.pop(key, None)
                for atom in atoms:
                    atom["state"] = "superseded"
