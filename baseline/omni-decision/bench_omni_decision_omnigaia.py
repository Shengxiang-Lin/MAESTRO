"""Run training-free Omni-Decision on either O1-supported final dataset."""
from __future__ import annotations
import asyncio
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent
ROOT = BASELINE.parent
for path in (ROOT, BASELINE, BASELINE / "orchestra-o1", HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from bench_orchestra_o1_omnigaia import main as run_o1
from main_agent import OmniDecisionMainAgent


async def main(argv=None):
    return await run_o1(
        argv, main_agent_cls=OmniDecisionMainAgent,
        default_config_path=HERE / "config/omnigaia/final/omni_decision_omnigaia.yaml",
        method_name="omni_decision", log_prefix="Omni-Decision-TF")


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
