"""Input preflight for the three maintained Environment stages."""
from pathlib import Path


def require_input_files(stage: str, **inputs) -> None:
    """Name every missing input and its resolved path, before any generation."""
    missing = [f"{name}={Path(path).expanduser().resolve()}" if path is not None
               else f"{name}=<not supplied>"
               for name, path in inputs.items()
               if path is None or not Path(path).expanduser().is_file()]
    if missing:
        raise FileNotFoundError(stage + "_missing_inputs: " + "; ".join(missing))
