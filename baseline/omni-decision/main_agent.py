"""Training-free ledger planner on the shared O1 orchestration shell."""
from __future__ import annotations
import json
from copy import deepcopy
from pydantic import PrivateAttr
from orchestra.base_main_agent import BaseMainAgent
from orchestra.common.utils import parse_json_response
from reliability_core import public_reports
from critic import initialize, review, check_answer
from ledger import EvidenceLedger


class OmniDecisionMainAgent(BaseMainAgent):
    _ledger: EvidenceLedger = PrivateAttr(default_factory=EvidenceLedger)
    _initialized: bool = PrivateAttr(default=False)
    _seen: set = PrivateAttr(default_factory=set)
    _latest: list = PrivateAttr(default_factory=list)
    _gate: dict = PrivateAttr(default_factory=dict)
    _feedback: str = PrivateAttr(default="")

    def reset(self, env_info):
        super().reset(env_info)
        self._ledger = EvidenceLedger()
        self._initialized = False
        self._seen = set()
        self._latest = []
        self._gate = {}
        self._feedback = ""

    async def _refresh(self):
        if not self._initialized:
            output = await initialize(self.llm, self.instruction,
                                      self.meta.get("modal_inputs", []))
            self._ledger.add_needs(output["needs"])
            if not any(n["blocking"] for n in self._ledger.needs.values()):
                raise ValueError("initializer returned no blocking needs")
            self._initialized = True
        self._latest = [r for r in public_reports(self.task_entries)
                        if r["id"] not in self._seen]
        for report in self._latest:
            if self.mask_model_names:
                report["agent"] = self.model_to_alias.get(report["agent"], report["agent"])
        if self._latest:
            verdict = await review(self.llm, self.instruction,
                                   self._ledger.view(), self._latest)
            self._ledger.apply(verdict, self._latest)
            self._seen.update(r["id"] for r in self._latest)

    def _build_prompt(self, *, context, subtask_history, attempt_index):
        state = {"ledger": self._ledger.view(), "latest_reports": self._latest,
                 "delivered_report_count": len(self._seen),
                 "finish_feedback": self._feedback}
        prompt = super()._build_prompt(
            context="", subtask_history=json.dumps(state, ensure_ascii=False),
            attempt_index=attempt_index)
        start, separator, rest = prompt.partition("DECISION PROCESS:")
        if separator and "BUDGET AWARENESS:" in rest:
            prompt = start + (
                "DECISION PROCESS:\nUse the persistent Evidence Ledger and latest "
                "reports. Only currently usable facts may be treated as established "
                "premises. A done status alone does not establish truth. Resolve "
                "conflicts or open blocking needs with targeted delegation. Never "
                "reuse facts whose prerequisites changed or are unresolved. Complete "
                "only when the ledger is ready and supports the answer. On the last "
                "attempt give the best supported answer if further delegation is "
                "not useful; incomplete closure will be logged.\n\n"
            ) + "BUDGET AWARENESS:" + rest.split("BUDGET AWARENESS:", 1)[1]
        return prompt

    async def _check_completion(self, decision):
        answer = (decision.get("params") or {}).get("answer")
        if not isinstance(answer, str) or not answer.strip():
            return False, "Missing nonempty answer"
        if not self._ledger.ready():
            return False, "Evidence closure incomplete"
        verdict = await check_answer(self.llm, self.instruction,
                                     self._ledger.view(), answer)
        if verdict.get("verdict") == "PASS":
            return True, str(verdict.get("reason", ""))
        if verdict.get("verdict") != "BLOCK":
            raise ValueError("Invalid Answer Critic verdict")
        reason = str(verdict.get("reason", "Unsupported answer"))
        staged = deepcopy(self._ledger)
        staged.add_needs(verdict.get("new_needs", []))
        staged.reopen(verdict.get("reopen", []), reason)
        self._ledger = staged
        return False, reason

    async def _before_execute(self, decision, response):
        if decision.get("action") != "complete":
            return decision, response
        passed, reason = await self._check_completion(decision)
        self._gate = {"passed": passed, "reason": reason, "forced_answer": False}
        if passed:
            self._feedback = ""
            return decision, response
        self._feedback = reason
        if self.attempt == self.max_attempts:
            answer = (decision.get("params") or {}).get("answer")
            if isinstance(answer, str) and answer.strip():
                self._gate["forced_answer"] = True
                return decision, response
            return {"action": "error", "params": {}}, response
        self._gate["blocked_proposal"] = deepcopy(decision)
        self._gate["blocked_response"] = response
        prompt = self._build_prompt(context="", subtask_history="",
                                    attempt_index=self.attempt)
        response = await self.llm(prompt + "\nCompletion blocked. "
                                  "Return a targeted delegate_task action now.")
        revised = parse_json_response(response)
        if isinstance(revised, dict) and revised.get("action") == "delegate_task":
            return revised, response
        self._gate["replan_failed"] = True
        return {"action": "error", "params": {}}, response

    async def step(self, observation, history, **kwargs):
        await self._refresh()
        self._gate = {}
        before = self._ledger.view()
        action, response = await super().step(observation, history, **kwargs)
        action["decision_record"] = {
            "method": "omni-decision-tf", "ledger_before": before,
            "ledger_after_gate": self._ledger.view(),
            "new_report_ids": [r["id"] for r in self._latest],
            "finish_gate": deepcopy(self._gate),
        }
        return action, response
