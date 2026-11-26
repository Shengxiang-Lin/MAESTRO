"""Shared import setup for the Omni-Decision unittest package."""
import sys
from pathlib import Path

METHOD = Path(__file__).resolve().parent.parent
BASELINE = METHOD.parent
ROOT = BASELINE.parent
for path in (ROOT, BASELINE, METHOD):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
