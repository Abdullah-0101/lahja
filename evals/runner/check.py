"""Regression gate: exit non-zero if the latest text-mode success rate is below a threshold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evals.runner.report import REPORT_DIR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=REPORT_DIR / "results.json")
    parser.add_argument("--min-success", type=float, default=0.85)
    args = parser.parse_args(argv)
    if not args.results.exists():
        print(f"No results at {args.results}; run `make eval` first.", file=sys.stderr)
        return 2
    report = json.loads(args.results.read_text(encoding="utf-8"))
    rate = report["text"]["success_rate"]
    verdict = "OK" if rate >= args.min_success else "REGRESSION"
    print(f"{verdict}: text-mode success {rate:.1%} (threshold {args.min_success:.0%})")
    return 0 if rate >= args.min_success else 1


if __name__ == "__main__":
    sys.exit(main())
