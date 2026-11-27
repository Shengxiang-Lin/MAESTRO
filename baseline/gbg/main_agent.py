"""O1 message-layer governance, independent from the evidence-ledger planner."""
from __future__ import annotations

import json
from copy import deepcopy

from pydantic import Field, PrivateAttr

from orchestra.base_main_agent import BaseMainAgent
from reliability_core import public_reports
from lineage import LineageGraph
from governance import atomize, screen, verify, structured, GovernanceOutputError, record


class GBGMainAgent(BaseMainAgent):
    governance_policy: str = Field(default="balanced")
    max_verification_rounds: int = Field(default=3, ge=0)
    max_verifications_per_round: int = Field(default=2, ge=1)
    max_atom_retries: int = Field(default=2, ge=1)
    _graph: LineageGraph = PrivateAttr(default_factory=LineageGraph)
    _seen: set = PrivateAttr(default_factory=set)
    _pending: dict = PrivateAttr(default_factory=dict)
    _origin: dict = PrivateAttr(default_factory=dict)
    _selected: list = PrivateAttr(default_factory=list)
    _rounds: int = PrivateAttr(default=0)
    _audit: dict = PrivateAttr(default_factory=dict)
    _diagnostics: list = PrivateAttr(default_factory=list)

    def reset(self, env_info):
        super().reset(env_info)
        self._graph = LineageGraph()
        self._seen = set()
        self._pending = {}
        self._origin = {}
        self._selected = []
        self._rounds = 0
        self._audit = {}
        self._diagnostics = []

    async def _refresh(self):
        reports = [r for r in public_reports(self.task_entries)
                   if r["id"] not in self._seen]
        ordinary = []
        for report in reports:
            rid = report["id"]
            report["dispatch_context"] = str(self._origin.get(rid, {}).get("context") or "")
            if rid in self._pending:
                cid = self._pending.pop(rid)
                if report["status"] != "done":
                    self._graph.adjudicate(cid, report, "unresolved", "")
                else:
                    result = await verify(self.llm, self._graph.nodes[cid], report, self._diagnostics)
                    self._graph.adjudicate(cid, report, result["verdict"], result["quote"],
                                           result.get("provenance"))
            else:
                ordinary.append(report)
        if ordinary:
            atoms = await atomize(self.llm, self.instruction, ordinary, self._diagnostics)
            ids = self._graph.ingest(ordinary, atoms)
            if ids:
                self._graph.screen(ids, await screen(self.llm, self._graph, ids, self._diagnostics))
        self._seen.update(r["id"] for r in reports)
        # Leave at least one Main attempt for a final answer. All verification
        # batches consume the same O1 round budget; no hidden extra workers.
        self._selected = (
            self._graph.candidates(self.governance_policy, self.max_atom_retries,
                                   self.max_verifications_per_round)
            if self.attempt + 1 < self.max_attempts
            and self._rounds < self.max_verification_rounds else []
        )

    def _format_subtask_history(self):
        return json.dumps(self._graph.projection(self._selected), ensure_ascii=False)

    def _build_prompt(self, *, context, subtask_history, attempt_index):
        prompt = super()._build_prompt(
            context="", subtask_history=self._format_subtask_history(),
            attempt_index=attempt_index)
        return prompt + (
            "\nMESSAGE GOVERNANCE: The subtask history contains only screened atomic "
            "messages. Confirmed means supported by governance, not guaranteed truth. "
            "Verification questions and report task descriptions are scope metadata, not facts. "
            "Unverified and high-risk-unverified are tentative. A report with no usable atoms "
            "does not supply an answer; reacquire evidence if needed. "
            "Withheld claims are unavailable; do not invent "
            "or rely on them. A worker done status alone is not sufficient. "
            "Continue normal O1 planning using available facts; request additional "
            "observations when necessary. No separate evidence-closure gate."
        )

    def _verification_tasks(self):
        tasks = []
        for cid in self._selected:
            node = self._graph.nodes[cid]
            original = self._origin.get(node["report_id"], {})
            model = original.get("model")
            if model not in self.masked_sub_models:
                model = self.masked_sub_models[0]
            task = {"task_instruction": (
                        "Independently inspect the original evidence with the available "
                        "tools. " + node["question"] +
                        " Report the observed evidence and answer; if insufficient say unknown."),
                    "context": "", "model": model}
            # A reported claim may need a different modality/tool from the
            # original assignment. Let the normal O1 worker choose its tools.
            tasks.append(task)
        return tasks

    async def _generate_step_decision(self, prompt):
        """GBG-only bounded planner format repair; other O1 methods unchanged."""
        def validate(decision):
            action, params = decision.get("action"), decision.get("params")
            if action not in ("complete","delegate_task") or not isinstance(params,dict):
                raise ValueError("invalid Main action or params")
            if action == "complete":
                if not isinstance(params.get("answer"),str) or not params["answer"].strip():
                    raise ValueError("complete requires a nonempty answer")
            else:
                tasks = params.get("tasks")
                if not isinstance(tasks,list) or not tasks:
                    raise ValueError("delegate_task requires nonempty tasks")
                models = self.masked_sub_models or self.sub_models
                for task in tasks:
                    if (not isinstance(task,dict) or not isinstance(task.get("task_instruction"),str)
                            or not task["task_instruction"].strip()):
                        raise ValueError("task_instruction must be nonempty")
                    if task.get("model") not in models:
                        if len(models) == 1 and not task.get("model"):
                            task["model"] = models[0]
                        else:
                            raise ValueError("use a configured worker model")
                    if "context" in task and not isinstance(task["context"],str):
                        raise ValueError("context must be a string")
                    if "tools" in task and (not isinstance(task["tools"],list)
                            or any(not isinstance(t,str) for t in task["tools"])):
                        raise ValueError("tools must be names")
        try:
            # The O1 prompt is already the full planner instruction, not
            # untrusted report content. Do not prepend the Critic role rule.
            return await structured(self.llm, prompt, validate, "main",
                                    rule="", return_raw=True)
        except GovernanceOutputError as exc:
            record(self._diagnostics, "main", exc)
            # If an actual governance intervention was already selected,
            # execute it even if the superseded planner proposal is malformed.
            if self._selected:
                return {"action":"error","params":{}}, str(exc)
            return None, str(exc)

    async def _before_execute(self, decision, response):
        self._audit = {"proposed_action": deepcopy(decision), "intervened": False}
        if self._selected:
            tasks = self._verification_tasks()
            decision = {"action": "delegate_task",
                        "reasoning": "GBG message correction/verification",
                        "params": {"tasks": tasks}}
            for index, cid in enumerate(self._selected, 1):
                self._graph.nodes[cid]["attempts"] += 1
                self._pending[f"r{self.attempt}.{index}"] = cid
            self._rounds += 1
            self._audit.update(intervened=True, verification_claim_ids=list(self._selected))
        if decision.get("action") == "delegate_task":
            params = decision.get("params") or {}
            tasks = params.get("tasks") or ([params] if params.get("task_instruction") else [])
            for i, task in enumerate(tasks, 1):
                self._origin[f"r{self.attempt}.{i}"] = deepcopy(task)
        return decision, response

    async def step(self, observation, history, **kwargs):
        self._diagnostics = []
        await self._refresh()
        before = self._graph.view()
        self._audit = {}
        action, response = await super().step(observation, history, **kwargs)
        action["decision_record"] = {
            "method": "gbg",
            "policy": self.governance_policy,
            "lineage_before": before,
            "lineage_after_action": self._graph.view(),
            "governed_history": self._graph.projection(self._selected),
            "verification_rounds": self._rounds,
            "governance_diagnostics": deepcopy(self._diagnostics),
            **deepcopy(self._audit),
        }
        return action, response
