"""Discover all Environment regression modules exactly once."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from time import perf_counter
import unittest


def _iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _iter_tests(item)
        else:
            yield item


class TimedTestResult(unittest.TextTestResult):
    """Report the actual slowest test methods, without a second test run."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.durations = []

    def startTest(self, test):
        super().startTest(test)
        self._started = perf_counter()

    def stopTest(self, test):
        self.durations.append((perf_counter() - self._started, test.id()))
        super().stopTest(test)


def main() -> int:
    root = Path(__file__).resolve().parent
    repository = root.parents[1]
    expected = {
        ".".join(path.relative_to(repository).with_suffix("").parts)
        for path in root.rglob("test_*.py")
    }
    loader = unittest.TestLoader()
    suite = loader.discover(str(root), pattern="test_*.py",
                            top_level_dir=str(repository))
    if loader.errors:
        print("\n".join(loader.errors), file=sys.stderr)
        return 1
    tests = list(_iter_tests(suite))
    found = {type(test).__module__ for test in tests}
    missing = expected - found
    unexpected = found - expected
    duplicates = sorted(key for key, count in
                        Counter(test.id() for test in tests).items() if count > 1)
    if not expected or missing or unexpected or duplicates:
        print(f"Invalid Environment test discovery: missing={sorted(missing)}, "
              f"unexpected={sorted(unexpected)}, duplicate_ids={duplicates}",
              file=sys.stderr)
        return 1
    print(f"Discovered {len(tests)} tests in {len(expected)} modules.",
          flush=True)
    result = unittest.TextTestRunner(
        verbosity=2, resultclass=TimedTestResult,
    ).run(suite)
    print("Slowest Environment test methods (excluding class/module setup):",
          flush=True)
    for seconds, test_id in sorted(result.durations, reverse=True)[:10]:
        print(f"  {seconds:7.3f}s  {test_id}", flush=True)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
