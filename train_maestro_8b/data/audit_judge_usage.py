"""Summarize provider-reported Judge usage, including retries."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(cache: str | Path) -> dict:
    cache = Path(cache)
    paths = sorted(set([cache.with_suffix(".usage.jsonl")] +
                       list(cache.parent.glob(cache.stem + ".rank*.usage.jsonl"))))
    paths = [p for p in paths if p.is_file()]
    records = [json.loads(line) for p in paths for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = Counter(row["status"] for row in records)
    result = {"files": [str(p) for p in paths], "http_attempts": len(records),
              "status_counts": dict(counts), "models": sorted({row["model"] for row in records}),
              "rubric_versions": sorted({row["rubric_version"] for row in records})}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_prompt_tokens"):
        values = sorted(row[key] for row in records if type(row.get(key)) is int)
        n = len(values)
        result[key] = {"reported_attempts": n, "missing_attempts": len(records) - n,
                       "sum": sum(values) if n else None,
                       "mean": round(sum(values) / n, 2) if n else None,
                       "p50": values[(n - 1) // 2] if n else None,
                       "p95": values[(95 * n + 99) // 100 - 1] if n else None,
                       "max": max(values) if n else None}
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, help="Judge cache path before rank suffix")
    args = p.parse_args(argv)
    print(json.dumps(summarize(args.cache), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
