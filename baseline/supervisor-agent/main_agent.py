"""Training-free SupervisorAgent adapter at the Main-visible O1 boundary."""
from __future__ import annotations

import json
from copy import deepcopy

from pydantic import Field, PrivateAttr

from orchestra.base_main_agent import BaseMainAgent
from orchestra.common.utils import parse_json_response
from reliability_core import public_reports
from supervision import trigger, decide, project


class SupervisorMainAgent(BaseMainAgent):
    step_interval: int = Field(default=8, ge=1)
    loop_window: int = Field(default=5, ge=2)
    length_threshold: int = Field(default=3000, ge=1)
    max_verification_rounds: int = Field(default=3, ge=0)
    _seen: set = PrivateAttr(default_factory=set)
    _origin: dict = PrivateAttr(default_factory=dict)
    _corrections: dict = PrivateAttr(default_factory=dict)
    _links: dict = PrivateAttr(default_factory=dict)
    _pending: dict = PrivateAttr(default_factory=dict)
    _events: list = PrivateAttr(default_factory=list)
    _current: dict = PrivateAttr(default_factory=dict)
    _guidance: str = PrivateAttr(default="")
    _verify: dict = PrivateAttr(default_factory=dict)
    _verification_rounds: int = PrivateAttr(default=0)
    _audit: dict = PrivateAttr(default_factory=dict)

    def reset(self, env_info):
        super().reset(env_info)
        self._seen = set()
        self._origin = {}
        self._corrections = {}
        self._links = {}
        self._pending = {}
        self._events = []
        self._current = {}
        self._guidance = ""
        self._verify = {}
        self._verification_rounds = 0
        self._audit = {}

    def _reports(self):
        reports = public_reports(self.task_entries)
        if self.mask_model_names:
            for r in reports:
                r["agent"] = self.model_to_alias.get(r["agent"], r["agent"])
        return reports

    async def _refresh(self):
        self._current = {}
        self._guidance = ""
        self._verify = {}
        reports = self._reports()
        latest = [r for r in reports if r["id"] not in self._seen]
        completed = []
        for r in latest:
            rid = r["id"]
            if rid in self._pending:
                target = self._pending.pop(rid)
                self._links[rid] = target
                completed.append({"report_id": rid, "target": target, "status": r["status"]})
        # Verification reports are delivered as ordinary observations, not oracle
        # verdicts. Do not recursively trigger verification on a verification report.
        ordinary = [r for r in latest if r["id"] not in self._links]
        event = trigger(reports, ordinary, step_interval=self.step_interval,
                        loop_window=self.loop_window, length_threshold=self.length_threshold)
        self._current = {"trigger": event, "verification_returns": completed,
                         "decision": {"action": "approve", "analysis": "No trigger", "params": {}}}
        if event:
            can_verify = (self.attempt + 1 < self.max_attempts
                          and self._verification_rounds < self.max_verification_rounds
                          and bool(self.masked_sub_models))
            decision = await decide(
                self.llm, parse_json_response, question=self.instruction,
                reports=reports, latest=ordinary, event=event, can_verify=can_verify,
                dispatch_context=self._origin, prior_events=self._events)
            self._current["decision"] = decision
            action, params = decision["action"], decision["params"]
            if action == "provide_guidance":
                self._guidance = params["guidance"]
            elif action == "correct_observation":
                self._corrections[params["report_id"]] = "\n".join(params["spans"])
            elif action == "run_verification":
                self._verify = deepcopy(params)
            self._events.append(deepcopy(self._current))
        self._seen.update(r["id"] for r in latest)

    def _format_subtask_history(self):
        if not self._corrections and not self._links:
            return super()._format_subtask_history()
        return json.dumps(project(self._reports(), self._corrections, self._links),
                          ensure_ascii=False)

    def _build_prompt(self, *, context, subtask_history, attempt_index):
        # Avoid bypassing a corrected view through the raw context summary.
        prompt = super()._build_prompt(
            context="" if self._corrections or self._links else context,
            subtask_history=subtask_history, attempt_index=attempt_index)
        if self._corrections or self._links:
            prompt += (
                "\nSUPERVISOR VIEW: supervisor_observation is an extractive view, "
                "not new evidence. verification_of links a fresh worker report to "
                "the earlier report it checks; do not equate done with truth.")
        if self._guidance:
            prompt += ("\nSUPERVISOR GUIDANCE (advisory, not evidence): "
                       + self._guidance)
        return prompt

    async def _before_execute(self, decision, response):
        self._audit = {"proposed_action": deepcopy(decision), "intervened": False}
        if self._verify:
            rid = self._verify["report_id"]
            origin = self._origin.get(rid, {})
            model = origin.get("model")
            if model not in self.masked_sub_models:
                model = self.masked_sub_models[0]
            task = {"task_instruction": (
                "Independently investigate using available original evidence. "
                + self._verify["task"] +
                " Report observations and limitations; if insufficient, say unknown."),
                "context": "", "model": model}
            if origin.get("tools"):
                task["tools"] = deepcopy(origin["tools"])
            decision = {"action": "delegate_task",
                        "reasoning": "SupervisorAgent requested verification",
                        "params": {"tasks": [task]}}
            self._pending[f"r{self.attempt}.1"] = rid
            self._verification_rounds += 1
            self._audit.update(intervened=True, verification_target=rid)
        if decision.get("action") == "delegate_task":
            params = decision.get("params") or {}
            tasks = params.get("tasks") or ([params] if params.get("task_instruction") else [])
            for i, task in enumerate(tasks, 1):
                self._origin[f"r{self.attempt}.{i}"] = deepcopy(task)
        return decision, response

    async def step(self, observation, history, **kwargs):
        await self._refresh()
        self._audit = {}
        visible = self._format_subtask_history()
        action, response = await super().step(observation, history, **kwargs)
        action["decision_record"] = {
            "method": "supervisor_agent", **deepcopy(self._current),
            "verification_rounds": self._verification_rounds,
            "visible_history": visible,
            **deepcopy(self._audit),
        }
        return action, response
