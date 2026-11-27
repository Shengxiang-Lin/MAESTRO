"""Task-local atomic message provenance and deterministic enforcement."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, asdict


def norm(text):
    return " ".join(str(text).casefold().split())


def observed(report, quote):
    return bool(isinstance(quote, str) and quote.strip() and any(
        norm(quote) in norm(report.get(key, ""))
        for key in ("result", "summary", "trace_summary")))


@dataclass
class LineageGraph:
    nodes: dict = field(default_factory=dict)
    reports: dict = field(default_factory=dict)
    verification_events: list = field(default_factory=list)

    def view(self):
        return deepcopy(asdict(self))

    def ingest(self, reports, atoms):
        """Atomize only delivered feedback; stable IDs assigned by code."""
        staged = deepcopy(self)
        by_id = {r["id"]: r for r in reports}
        if any(rid in staged.reports for rid in by_id):
            raise ValueError("report already ingested")
        for rid, report in by_id.items():
            staged.reports[rid] = {"status": report["status"], "atoms": [],
                                   "task": report.get("task", ""),
                                   "dispatch_context": report.get("dispatch_context", "")}
        ids = []
        for atom in atoms:
            rid = atom["report_id"]
            if rid not in by_id or not observed(by_id[rid], atom["quote"]):
                raise ValueError("atom must quote its delivered report")
            cid = f"c{len(staged.nodes)+1}"
            staged.nodes[cid] = {
                "report_id": rid, "text": atom["quote"],
                "kind": atom["kind"], "important": atom["important"],
                "question": atom["question"], "state": "yellow",
                "uncertain": atom.get("uncertain", False),
                "provenance": deepcopy(atom.get("provenance", {})),
                "supports": [], "contradicts": [], "depends_on": [],
                "attempts": 0, "exhausted": False,
            }
            staged.reports[rid]["atoms"].append(cid)
            ids.append(cid)
        self.__dict__.update(staged.__dict__)
        return ids

    def usable(self, cid):
        node = self.nodes[cid]
        return (node["state"] != "red" and all(
            self.usable(parent) for parent in node["depends_on"]
        ) and (node.get("verified", False) or not node.get("anchors")
               or any(self.usable(p) for p in node["anchors"])))

    def confirmed(self, cid):
        node = self.nodes[cid]
        return (self.usable(cid) and node["state"] == "green"
                and all(self.confirmed(p) for p in node["depends_on"])
                and (node.get("verified", False)
                     or any(self.confirmed(p) for p in node.get("anchors", []))))

    def screen(self, ids, decisions):
        staged = deepcopy(self)
        order = {cid: i for i, cid in enumerate(staged.nodes)}
        if len(decisions) != len(ids) or {d["id"] for d in decisions} != set(ids):
            raise ValueError("screen every new atom exactly once")
        by_id = {d["id"]: d for d in decisions}
        for cid in ids:
            d = by_id[cid]
            node = staged.nodes[cid]
            for name in ("supports", "depends_on", "contradicts"):
                refs = d[name]
                if (not isinstance(refs, list) or any(
                    not isinstance(p, str) or p not in order or p == cid
                    or (name != "contradicts" and order[p] >= order[cid])
                    for p in refs)):
                    raise ValueError(f"invalid {name} references for {cid}")
                node[name] = list(dict.fromkeys(
                    (node[name] if name == "contradicts" else []) + refs))
            # Contradiction is symmetric; agreement alone never confirms a claim.
            for other in node["contradicts"]:
                refs = staged.nodes[other]["contradicts"]
                if cid not in refs:
                    refs.append(cid)
            if any(staged.confirmed(p) for p in node["contradicts"]):
                node["state"] = "red"
            else:
                anchors = [p for p in node["supports"] if staged.confirmed(p)]
                if anchors:
                    node["state"] = "green"
                    node["anchors"] = anchors
                    if staged.confirmed(cid):
                        for other in node["contradicts"]:
                            if not staged.confirmed(other):
                                staged.nodes[other]["state"] = "red"
        self.__dict__.update(staged.__dict__)

    def candidates(self, policy, retries, limit):
        if policy not in ("speed", "balanced", "strict"):
            raise ValueError("unknown policy")
        selected = []
        reused = {p for node in self.nodes.values() for p in node["depends_on"]}
        for cid, node in self.nodes.items():
            if node["attempts"] >= retries or node["exhausted"]:
                continue
            # Resolve red atoms and conflicts first; no verification of descendants
            # while an upstream premise has been rejected.
            if any(not self.usable(p) for p in node["depends_on"]):
                continue
            if node["state"] == "red":
                rank = 0
            elif node["state"] == "yellow" and node["contradicts"] and policy != "speed":
                rank = 1
            elif node["state"] == "yellow" and (
                    policy == "strict" or (policy == "balanced" and node["important"]
                    and (node.get("uncertain", False) or cid in reused))):
                rank = 2
            else:
                continue
            if node["question"].strip():
                selected.append((rank, node["attempts"], cid))
        # Do not spend a parallel batch on exact duplicate claims.
        picked, seen = [], set()
        for _, _, cid in sorted(selected, key=lambda x: x[:2]):
            key = norm(self.nodes[cid]["text"])
            # A bare number/name can refer to different tasks.
            scope = norm(self.nodes[cid]["question"])
            if (key, scope) in seen:
                continue
            seen.add((key, scope))
            picked.append(cid)
            if len(picked) >= limit:
                break
        return picked

    def adjudicate(self, cid, report, verdict, quote, provenance=None):
        """A fresh worker observation is a fallible verification anchor."""
        node = self.nodes[cid]
        if verdict not in ("supported", "refuted", "unresolved"):
            raise ValueError("invalid verification verdict")
        if (verdict != "unresolved" and
                (report["status"] != "done" or not observed(report, quote)
                 or not str(report.get("trace_summary", "")).strip()
                 or report.get("trace_summary") == "N/A")):
            verdict = "unresolved"
        event = {"claim_id": cid, "report_id": report["id"],
                 "verdict": verdict, "quote": quote,
                 "provenance": deepcopy(provenance or {})}
        self.verification_events.append(event)
        self.reports.setdefault(report["id"], {"status": report["status"], "atoms": [],
                                               "task": report.get("task", "")})
        if verdict == "supported":
            node["state"] = "green"
            node["verified"] = True
            node["exhausted"] = True
            # A new discriminating observation can overturn a previous anchor.
            for other in node["contradicts"]:
                self.nodes[other]["state"] = "red"
                self.nodes[other]["exhausted"] = True
        elif verdict == "refuted":
            node["state"] = "red"
            node["exhausted"] = True
        if verdict != "unresolved":
            # Preserve the new source as a separately visible atomic observation.
            new = f"c{len(self.nodes)+1}"
            self.nodes[new] = {
                "report_id": report["id"], "text": quote, "kind": node["kind"],
                "important": node["important"], "question": "",
                "uncertain": False, "provenance": deepcopy(provenance or {}),
                "state": "green", "verified": True, "supports": [],
                "contradicts": [cid] if verdict == "refuted" else [],
                "depends_on": ([cid] if verdict == "supported" else
                               list(node["depends_on"])), "attempts": 0,
                "exhausted": True,
            }
            self.reports.setdefault(report["id"], {"status": report["status"], "atoms": []})["atoms"].append(new)
            if verdict == "refuted":
                node["contradicts"].append(new)
        return verdict

    def projection(self, held=()):
        """Only screened atoms reach the planner. No original raw report text."""
        held = set(held)
        rows = []
        for rid, report in self.reports.items():
            atoms, withheld = [], 0
            for cid in report["atoms"]:
                if cid in held or not self.usable(cid):
                    withheld += 1
                    continue
                node = self.nodes[cid]
                state = ("confirmed" if self.confirmed(cid) else
                         "high-risk-unverified" if node["attempts"] or node["contradicts"] or node.get("uncertain")
                         else "unverified")
                atoms.append({"id": cid, "status": state, "text": node["text"],
                              "verification_question": node["question"]})
            rows.append({"report_id": rid, "worker_status": report["status"],
                         "task": report.get("task", ""),
                         "atoms": atoms, "withheld_count": withheld,
                         "verification": [{"claim_id": e["claim_id"], "verdict":e["verdict"]}
                                          for e in self.verification_events if e["report_id"] == rid]})
        return rows
