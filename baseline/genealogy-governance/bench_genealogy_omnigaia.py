"""Run the genealogy message governance baseline with the shared O1 runner."""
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
from main_agent import GenealogyMainAgent

DEFAULT = HERE / "config/omnigaia/final/genealogy_omnigaia_qwen3_8b_qwen37_flash.yaml"


async def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default=str(DEFAULT))
    args, _ = parser.parse_known_args(argv)
    if argv is None:
        argv = sys.argv[1:]
    if "--help" in argv or "-h" in argv:
        options = {}
    else:
        with Path(args.config).open(encoding="utf-8") as fh:
            options = (yaml.safe_load(fh) or {}).get("genealogy", {})
        if not isinstance(options, dict):
            raise ValueError("genealogy must be a mapping")
        allowed = {"governance_policy", "max_verification_rounds",
                   "max_verifications_per_round", "max_atom_retries"}
        if set(options) - allowed:
            raise ValueError("unknown genealogy options")
        if options.get("governance_policy", "balanced") not in ("speed", "balanced", "strict"):
            raise ValueError("unknown governance policy")
    return await run_o1(
        argv, main_agent_cls=GenealogyMainAgent, default_config_path=DEFAULT,
        method_name="genealogy_governance", log_prefix="Genealogy-Governance",
        main_agent_kwargs=options)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
