"""Run SupervisorAgent with the shared O1 OmniGAIA/MM-BrowseComp runner."""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent
ROOT = BASELINE.parent
for path in (ROOT, BASELINE, BASELINE / "orchestra-o1", HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from bench_orchestra_o1_omnigaia import main as run_o1
from main_agent import SupervisorMainAgent

DEFAULT = HERE / "config/omnigaia/final/supervisor_omnigaia_qwen3_8b_qwen37_flash.yaml"


async def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default=str(DEFAULT))
    args, _ = parser.parse_known_args(argv)
    if argv is None:
        argv = sys.argv[1:]
    options = {}
    if "--help" not in argv and "-h" not in argv:
        with Path(args.config).open(encoding="utf-8") as fh:
            options = (yaml.safe_load(fh) or {}).get("supervisor_agent", {})
        allowed = {"step_interval", "loop_window", "length_threshold", "max_verification_rounds"}
        if not isinstance(options, dict) or set(options) - allowed:
            raise ValueError("invalid supervisor_agent options")
    return await run_o1(argv, main_agent_cls=SupervisorMainAgent,
                        default_config_path=DEFAULT, method_name="supervisor_agent",
                        log_prefix="SupervisorAgent", main_agent_kwargs=options)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
