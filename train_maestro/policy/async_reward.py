"""Spawn-safe bridge to the existing Global Judge (no new reward semantics)."""
from __future__ import annotations

import json
from threading import Lock

from train_maestro.policy.trl_reward_adapter import make_stage2_reward_function
from environment.data_export.identity import training_data_source


def policy_rows(rows):
    """Only public messages and opaque join identity travel to the rollout worker."""
    return [
        {"prompt": row["prompt"], "sample_id": json.loads(row["extra_info_json"])["sample_id"]}
        for row in rows
    ]


class AsyncGlobalReward:
    """One complete group per TRL scoring call; initialize HTTP transport in the child.

    Serialize groups in this scorer to bound API concurrency to Judge.workers
    and protect the cache and diagnostic ordering. Generation remains asynchronous.
    """

    __name__ = "maestro_stage2_reward"

    def __init__(self, *, prompts, contexts, sources, judge_kwargs, num_generations, diagnostics_path,
                 skip_failed_groups=True):
        if set(prompts) != set(contexts) or set(prompts) != set(sources):
            raise ValueError("Async reward context identity mismatch")
        self.prompts = prompts
        self.contexts = contexts
        from environment.data_export.identity import INTERVENTION_SOURCES
        if any(source not in INTERVENTION_SOURCES for source in sources.values()):
            raise ValueError("Invalid async intervention source")
        self.sources = dict(sources)
        self.judge_kwargs = judge_kwargs
        self.num_generations = num_generations
        self.diagnostics_path = str(diagnostics_path)
        self.skip_failed_groups = skip_failed_groups
        self._lock = Lock()
        self._reward = None

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k not in {"_lock", "_reward"}}

    def __setstate__(self, state):
        vars(self).update(state)
        self._lock = Lock()
        self._reward = None

    def __call__(self, prompts, completions, sample_id, **kwargs):
        n = len(completions)
        if n != self.num_generations or len(prompts) != n or len(sample_id) != n:
            raise ValueError("Async GRPO must score one complete candidate group")
        sid = sample_id[0]
        if sid not in self.prompts or any(s != sid for s in sample_id):
            raise ValueError("Mixed or unknown async candidate identity")
        expected = [{"role": "user", "content": self.prompts[sid]}]
        if any(prompt != expected for prompt in prompts):
            raise ValueError("Async candidate prompt does not match frozen public context")
        with self._lock:
            if self._reward is None:
                from train_maestro.policy.global_judge import make_global_judge
                self._reward = make_stage2_reward_function(
                    private_states={s: {"scorable": True} for s in self.prompts},
                    prompts=self.prompts, global_contexts=self.contexts,
                    judge=make_global_judge(**self.judge_kwargs),
                    num_generations=self.num_generations,
                    diagnostics_path=self.diagnostics_path,
                    skip_failed_groups=self.skip_failed_groups,
                )
            return self._reward(
                completions=completions, data_source=[training_data_source(self.sources[sid])] * n,
                ground_truth=[""] * n,
                extra_info_json=[json.dumps({"sample_id": sid})] * n,
            )
