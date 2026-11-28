"""Main Stage2 GRPO entrypoint (native Unsloth/TRL)."""
import sys

def main(argv=None):
    from train_maestro_8b.policy.da_backend import main as run
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "da":
        args = args[1:]
    if args and args[0] == "riskkv":
        raise SystemExit("RiskKV was retired. Use Stage1 evidence learning and Stage2 GRPO.")
    return run(args)

if __name__ == "__main__":
    main()
