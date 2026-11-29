"""verl V1 RewardManager extension, loaded by its public importlib interface."""
from concurrent.futures import ThreadPoolExecutor
import os

from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase
from train_maestro.policy.verl_backend.reward import build_scorer, decode_action


class MaestroRewardManager(RewardManagerBase):
    def __init__(self, config, tokenizer, compute_score, **kwargs):
        super().__init__(config, tokenizer, compute_score)
        self.scorer = build_scorer(os.environ["MAESTRO_VERL_JUDGE_CONTEXT"],
                                   os.environ["MAESTRO_VERL_OUTPUT"])
        self.executor = ThreadPoolExecutor(max_workers=int(os.environ["MAESTRO_VERL_JUDGE_WORKERS"]))

    async def run_single(self, data):
        item = data[-1:][0]
        info = item.non_tensor_batch
        prompt = item.batch["prompts"][:int(info["prompt_len"])].tolist()
        response = item.batch["responses"][:int(info["response_len"])].tolist()
        if info["data_source"] != "maestro_stage4":
            raise ValueError("Unexpected MAESTRO data source")
        text = decode_action(self.tokenizer, prompt, response)
        # V1 puts uid/session_id in non_tensor_batch. An exception here causes
        # upstream AgentLoopTQ to publish a terminal failure for the whole group.
        score = await self.loop.run_in_executor(
            self.executor,
            lambda: self.scorer.score(sample_id=info["extra_info"]["sample_id"],
                                      uid=info["uid"], session_id=info["session_id"], text=text),
        )
        return {"reward_score": score, "reward_extra_info": {"score": score}}

def unused_reward_fn(*args, **kwargs):
    raise RuntimeError("MAESTRO uses its native reward manager, not a scalar fallback")
