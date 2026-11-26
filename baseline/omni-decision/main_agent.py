"""Training-free ledger planner on the shared O1 orchestration shell."""
from __future__ import annotations
import json
from copy import deepcopy
from pydantic import PrivateAttr
from orchestra.base_main_agent import BaseMainAgent
from reliability_core import public_reports
from critic import (initialize, review, check_answer, recheck_pending,
                    ask_json, CriticOutputError)
from ledger import EvidenceLedger
from evidence_reports import tool_observations, review_batches, planner_report_metadata
from context_budget import BudgetedLLM, ContextBudgetError


class OmniDecisionMainAgent(BaseMainAgent):
    _ledger: EvidenceLedger = PrivateAttr(default_factory=EvidenceLedger)
    _initialized: bool = PrivateAttr(default=False)
    _seen: set = PrivateAttr(default_factory=set)
    _latest: list = PrivateAttr(default_factory=list)
    _gate: dict = PrivateAttr(default_factory=dict)
    _feedback: str = PrivateAttr(default="")
    _observations: dict = PrivateAttr(default_factory=dict)
    _last_answer: str = PrivateAttr(default="")

    def reset(self, env_info):
        super().reset(env_info)
        self._ledger = EvidenceLedger()
        self._initialized = False
        self._seen = set()
        self._latest = []
        self._gate = {}
        self._feedback = ""
        self._observations = {}
        self._last_answer = ""

    def _update_context(self, action, params, result):
        super()._update_context(action, params, result)
        if action == "delegate_task":
            members = result.get("subtask_results") or [result]
            for index, member in enumerate(members, 1):
                rid = f"r{self.attempt}.{index}"
                self._observations[rid] = tool_observations(member, rid)

    async def _refresh_ledger(self):
        if not isinstance(self.llm, BudgetedLLM):
            self.llm = BudgetedLLM(self.llm)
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
            report["observations"] = self._observations.pop(report["id"], [])
            if self.mask_model_names:
                report["agent"] = self.model_to_alias.get(report["agent"], report["agent"])
        if self._latest:
            for reports in review_batches(self._latest):
                verdict = await review(self.llm, self.instruction,
                                       self._ledger.view(), reports)
                self._ledger.apply(verdict, reports)
            self._seen.update(r["id"] for r in self._latest)
        # Dependencies can close in another report/window/round. Revalidate retained
        # atoms against the now-known entities; never blindly promote stale evidence.
        attempted = set()
        while True:
            fresh = {e["id"] for e in self._ledger.pending_candidates()} - attempted
            if not fresh:
                break
            verdict = await recheck_pending(self.llm, self.instruction, self._ledger, fresh)
            self._ledger.recheck(verdict)
            attempted.update(fresh)
        self._latest = [planner_report_metadata(r) for r in self._latest]

    def _build_prompt(self, *, context, subtask_history, attempt_index):
        state = {"ledger": self._ledger.control_view(), "latest_reports": self._latest,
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
                "conflicts or required_open needs with targeted delegation. Every "
                "required fact and computation slot must be filled, including slots "
                "mistakenly marked blocking=false. Supplementary background alone "
                "may remain open. Use latest_judgments to understand why a need remains open; "
                "partial evidence is not an established fact. If a previous answer was rejected "
                "and the ledger is ready, revise the answer using the facts. "
                "Do not repeatedly request a modality that cannot "
                "contain the fact; use the source required by the question. Never "
                "reuse facts whose prerequisites changed or are unresolved. Complete "
                "only when the ledger is ready and supports the answer. On the last "
                "attempt return complete using the best supported answer; a final delegation "
                "cannot be consumed by another planner decision. Incomplete closure will be logged.\n\n"
            ) + "BUDGET AWARENESS:" + rest.split("BUDGET AWARENESS:", 1)[1]
        return prompt

    async def _check_completion(self, decision):
        answer = (decision.get("params") or {}).get("answer")
        if not isinstance(answer, str) or not answer.strip():
            return False, "Missing nonempty answer"
        if not self._ledger.ready():
            diagnosis = {"required_open": self._ledger.required_open(),
                         "conflicts": self._ledger.control_view()["conflicts"],
                         "gaps": {k: self._ledger.needs[k]
                                  for k in self._ledger.required_open()},
                         "recent_issues": self._ledger.issues[-5:]}
            return False, "Evidence closure incomplete: " + json.dumps(diagnosis, ensure_ascii=False)
        try:
            verdict = await check_answer(self.llm, self.instruction,
                                         self._ledger.control_view(), answer)
        except (CriticOutputError, ContextBudgetError) as exc:
            # An unavailable verification result can never be a PASS.
            self._ledger.apply({"updates": [], "diagnostics": [
                f"interface: answer verification unavailable: {str(exc)[:240]}"]}, [])
            return False, "Answer verification unavailable; evidence has not been approved"
        self._gate["answer_checks"] = {key: verdict[key] for key in (
            "requirement_coverage", "evidence_support", "computation_consistency")}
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
        if self.attempt == self.max_attempts and decision.get("action") == "delegate_task":
            def validate_final(candidate):
                answer = (candidate.get("params") or {}).get("answer")
                if candidate.get("action") != "complete" or not isinstance(answer, str) or not answer.strip():
                    raise ValueError("last attempt requires complete with a nonempty answer")
            try:
                decision = await ask_json(self.llm, self._build_prompt(
                    context="", subtask_history="", attempt_index=self.attempt) +
                    "\nFinal attempt. Return complete, not delegate_task.",
                    phase="finalize", validate=validate_final)
                response = json.dumps(decision, ensure_ascii=False)
            except (CriticOutputError, ContextBudgetError) as exc:
                decision = {"action": "complete", "params": {
                    "answer": self._last_answer or "Insufficient evidence."}}
                response = json.dumps(decision, ensure_ascii=False)
                self._gate = {"passed": False, "forced_answer": True,
                              "stop_reason": "final_action_format_exhausted", "reason": str(exc)}
                return decision, response
        if decision.get("action") != "complete":
            return decision, response
        candidate = (decision.get("params") or {}).get("answer")
        if isinstance(candidate, str) and candidate.strip():
            self._last_answer = candidate
        passed, reason = await self._check_completion(decision)
        self._gate.update(passed=passed, reason=reason, forced_answer=False)
        if passed:
            self._feedback = ""
            return decision, response
        self._feedback = reason
        if self.attempt == self.max_attempts:
            answer = (decision.get("params") or {}).get("answer")
            if isinstance(answer, str) and answer.strip():
                self._gate["forced_answer"] = True
                return decision, response
            decision = {"action": "complete", "params": {
                "answer": self._last_answer or "Insufficient evidence."}}
            self._gate["forced_answer"] = True
            return decision, json.dumps(decision, ensure_ascii=False)
        self._gate["blocked_proposal"] = deepcopy(decision)
        self._gate["blocked_response"] = response
        return await self._replan_after_block(decision)

    def _repair_context(self):
        """Compact existing state; no new evidence or model role."""
        return self._ledger.control_view()

    def _repair_prompt(self, candidate, allow_complete):
        models = self.masked_sub_models or self.sub_models
        mode = ("Revise the answer if the ledger already supports it, or delegate "
                "to obtain better evidence." if allow_complete else
                "Evidence is missing or conflicting. Return delegate_task only.")
        return (
            "You are the Main planner. The previous completion was rejected. " + mode +
            " Use existing confirmed facts; do not invent evidence. "
            "Choose a runnable missing prerequisite or conflict first. "
            "Only use an available model; tools may be omitted to use the normal worker tools. "
            "Return one JSON object. "
            'Delegate format: {"action":"delegate_task","params":{"tasks":['
            '{"task_instruction":"specific evidence task","context":"relevant confirmed facts",'
            '"model":"available model"}]}}. ' +
            ('Answer revision format: {"action":"complete","params":{"answer":"revised answer"}}. '
             if allow_complete else "") +
            "\n" + json.dumps({
                "question": self.instruction, "assets": self.meta.get("modal_inputs", []),
                "ledger": self._repair_context(), "rejected_answer": candidate,
                "block_reason": self._feedback,
                "remaining_rounds": self.max_attempts - self.attempt,
                "available_models": models,
                "available_tools": [t.name for t in self.subagent_tools],
            }, ensure_ascii=False))

    def _gap_delegation(self):
        """Last-resort formatting repair within the existing delegation budget.

        Select one actionable open need (prerequisites first). If the state is
        closed but the answer was rejected, independently check the answer
        requirements using a normal worker. No fact is changed by this fallback.
        """
        models = self.masked_sub_models or self.sub_models
        if not models:
            raise ValueError("no configured Sub-Agent model for repair")
        state = self._repair_context()
        targets = list(dict.fromkeys([*state["required_open"], *state["conflicts"]]))
        key = next((k for k in targets if all(
            self._ledger.usable(d) for d in self._ledger.needs[k]["depends_on"])), None)
        if key is not None:
            task = ("Obtain or independently verify the required value: " +
                    self._ledger.needs[key]["description"] +
                    ". Address the evidence gap; report the source, exact value, and limitations. "
                    "If a previous approach failed, use another appropriate source or tool.")
        else:
            task = ("Independently answer the original question from evidence, checking "
                    "all required fields, units and calculations. Address the reason the "
                    "previous answer was rejected; report supporting observations.")
        context = json.dumps({"question": self.instruction,
                              "usable_facts": {k: v["value"] for k, v in state["facts"].items()},
                              "block_reason": self._feedback,
                              "target_need": key,
                              "latest_judgment": state["latest_judgments"].get(key)},
                             ensure_ascii=False)
        self._gate.update(repair_delegation=True, repair_target=key, forced_answer=False)
        decision = {"action": "delegate_task", "params": {"tasks": [{
            "task_instruction": task, "context": context, "model": models[0]}]}}
        return decision, json.dumps(decision, ensure_ascii=False)

    async def _replan_after_block(self, decision):
        candidate = (decision.get("params") or {}).get("answer", "")
        allow_complete = self._ledger.ready()
        models = self.masked_sub_models or self.sub_models

        def validate_replan(revised):
            params = revised.get("params")
            if not isinstance(params, dict):
                raise ValueError("params must be an object")
            if revised.get("action") == "complete":
                answer = params.get("answer")
                if not allow_complete:
                    raise ValueError("open needs or conflicts require delegate_task")
                if (not isinstance(answer, str) or not answer.strip()
                        or answer.strip() == str(candidate).strip()):
                    raise ValueError("return a changed nonempty answer or delegate_task")
                return
            if revised.get("action") != "delegate_task":
                raise ValueError("return delegate_task or a permitted complete")
            tasks = params.get("tasks")
            if (not isinstance(tasks, list) or not tasks
                    or any(not isinstance(t, dict)
                           or not isinstance(t.get("task_instruction"), str)
                           or not t["task_instruction"].strip() for t in tasks)):
                raise ValueError("delegate_task requires nonempty tasks")
            for task in tasks:
                if models and task.get("model") not in models:
                    if len(models) == 1 and not task.get("model"):
                        task["model"] = models[0]
                    else:
                        raise ValueError("use a configured Sub-Agent model")
                if "context" in task and not isinstance(task["context"], str):
                    raise ValueError("task context must be a string")
                if "tools" in task and (not isinstance(task["tools"], list)
                        or any(not isinstance(t, str) for t in task["tools"])):
                    raise ValueError("tools must be a list of names")

        try:
            revised = await ask_json(self.llm, self._repair_prompt(candidate, allow_complete),
                                     phase="replan", validate=validate_replan)
        except (CriticOutputError, ContextBudgetError) as exc:
            self._gate.update(replan_failed=True, revision_error=str(exc))
            return self._gap_delegation()
        if revised["action"] == "delegate_task":
            return revised, json.dumps(revised, ensure_ascii=False)
        # One semantic answer revision per Main round, using the SAME Finish Gate.
        self._gate["revised_proposal"] = deepcopy(revised)
        self._gate["initial_block_reason"] = self._feedback
        passed, reason = await self._check_completion(revised)
        self._gate.update(passed=passed, reason=reason, forced_answer=False)
        self._last_answer = revised["params"]["answer"]
        self._feedback = "" if passed else reason
        if passed:
            return revised, json.dumps(revised, ensure_ascii=False)
        return self._gap_delegation()

    async def step(self, observation, history, **kwargs):
        self._gate = {}
        before = self._ledger.view()
        try:
            await self._refresh_ledger()
            before = self._ledger.view()
            action, response = await super().step(observation, history, **kwargs)
        except ContextBudgetError as exc:
            # Immutable task/state itself does not fit. Report the limitation rather
            # than silently deleting requirements/evidence or calling an oversized API.
            self._gate = {"passed": False, "forced_answer": True,
                          "stop_reason": "context_budget_exhausted", "reason": str(exc)}
            action = {"action": "complete", "params": {
                "answer": self._last_answer or "Insufficient evidence."}}
            response = json.dumps(action)
        action["decision_record"] = {
            "method": "omni-decision", "ledger_before": before,
            "ledger_after_gate": self._ledger.view(),
            "new_report_ids": [r["id"] for r in self._latest],
            "finish_gate": deepcopy(self._gate),
        }
        return action, response
