from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dml_vs_ps_sim.advanced_simulation import summarize_advanced_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize advanced causal simulation results.")
    parser.add_argument("--input", type=Path, default=Path("outputs/advanced_raw_estimates.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/advanced_summary.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = pd.read_csv(args.input)
    summary = summarize_advanced_results(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    print(f"Wrote {len(summary):,} rows to {args.output}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

